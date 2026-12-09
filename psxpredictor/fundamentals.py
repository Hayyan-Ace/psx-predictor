"""Fundamentals (Phase 9b): a weekly screener snapshot and each company's financials page from PSX.

screener_snapshot  one row per symbol per snapshot date: P/E, dividend yield, index membership, ...
company_stats      the company page's profile figures (trailing P/E, market cap, shares, free float)
financials         the company page's tables, long format: annual and quarterly figures (sales or income,
                   profit after tax, EPS) and yearly ratios (net margin, EPS growth, PEG)

PSX only shows the last 4 years, so history builds up from the weekly snapshots. These figures are used as
checks and scores for today's long-term list only; the backtest stays price-only (it would otherwise see
numbers that weren't published yet).
    python main.py fundamentals
"""
from __future__ import annotations

import logging
import re
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd
import psxdata
import requests
from bs4 import BeautifulSoup

from . import config, db

log = logging.getLogger(__name__)

COMPANY_PAGE = "https://dps.psx.com.pk/company/{}"
REQUEST_PAUSE_S = 0.5          # be gentle with the PSX site
REFRESH_DAYS = 6               # refetch a company page at most once a week
PROFILE_ITEMS = {"P/E Ratio (TTM)", "1-Year Change", "YTD Change", "Market Cap (000s)", "Shares", "Face Value",
                 "Free Float", "Free Float %"}
MIN_PROFIT_YEARS = 2           # a stock needs at least this many years of figures to pass the profit check

SCHEMA = """
CREATE TABLE IF NOT EXISTS screener_snapshot (
    date DATE, symbol VARCHAR, listed_in VARCHAR, price DOUBLE, pe_ratio DOUBLE, dividend_yield DOUBLE,
    change_1y_pct DOUBLE, market_cap DOUBLE, free_float DOUBLE, volume_avg_30d DOUBLE,
    PRIMARY KEY (date, symbol));
CREATE TABLE IF NOT EXISTS company_stats (
    symbol VARCHAR, item VARCHAR, value DOUBLE, text VARCHAR, fetched_on DATE,
    PRIMARY KEY (symbol, item));
CREATE TABLE IF NOT EXISTS financial_periods (
    symbol VARCHAR, period_type VARCHAR, period VARCHAR, first_seen DATE, baseline BOOLEAN,
    PRIMARY KEY (symbol, period_type, period));
CREATE TABLE IF NOT EXISTS financials (
    symbol VARCHAR, period_type VARCHAR, period VARCHAR, item VARCHAR, value DOUBLE, fetched_on DATE,
    PRIMARY KEY (symbol, period_type, period, item));
"""


def ensure_schema(con) -> None:
    con.execute(SCHEMA)
    # periods already stored before results tracking existed are the baseline, not "new results"
    con.execute("""INSERT OR IGNORE INTO financial_periods
                   SELECT DISTINCT symbol, period_type, period, min(fetched_on), true FROM financials
                   WHERE period_type IN ('annual', 'quarterly') GROUP BY ALL""")


def _record_periods(con, sym: str, fn: pd.DataFrame, today: date) -> list[str]:
    """Remember when each annual/quarterly period first appeared. Returns the periods new this time
    (none on a company's first fetch: everything then is the baseline)."""
    known = {(r[0], r[1]) for r in con.execute(
        "SELECT period_type, period FROM financial_periods WHERE symbol = ?", [sym]).fetchall()}
    first_fetch = not known
    rows = fn[fn["period_type"].isin(["annual", "quarterly"])][["period_type", "period"]].drop_duplicates()
    new = [(pt, pr) for pt, pr in rows.itertuples(index=False) if (pt, pr) not in known]
    if new:
        df = pd.DataFrame(new, columns=["period_type", "period"]).assign(
            symbol=sym, first_seen=today, baseline=first_fetch)
        db.upsert(con, "financial_periods", df[["symbol", "period_type", "period", "first_seen", "baseline"]],
                  ["symbol", "period_type", "period"])
    return [] if first_fetch else [pr for _, pr in new]


def new_results(con, symbols: list[str], days: int = 14) -> pd.DataFrame:
    """Periods (latest per symbol) that first appeared in the last `days` and aren't the baseline."""
    ensure_schema(con)
    if not symbols:
        return pd.DataFrame(columns=["symbol", "period_type", "period", "first_seen"])
    df = con.execute("""
        SELECT symbol, period_type, period, first_seen FROM financial_periods
        WHERE NOT baseline AND first_seen >= current_date - ?::INTEGER AND symbol IN (SELECT unnest(?))""",
                     [days, symbols]).df()
    if df.empty:
        return df
    df["key"] = [(fs, _period_key(p)) for fs, p in zip(df["first_seen"], df["period"])]
    df = df.sort_values("key").groupby("symbol").tail(1)
    return df.drop(columns="key").sort_values("symbol").reset_index(drop=True)


def number(text: str | None) -> float:
    """'1,234.5' -> 1234.5; '(12.50)' -> -12.5; '24.79%' -> 24.79; '-' or '' -> NaN."""
    if text is None:
        return np.nan
    s = text.strip().replace(",", "")
    neg = s.startswith("(") and s.endswith(")")
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return np.nan
    v = float(m.group())
    return -abs(v) if neg else v


# ---------------- screener ----------------
def snapshot_screener(con) -> int:
    ensure_schema(con)
    s = psxdata.screener(cache=False)
    if s.empty:
        log.warning("Screener returned no rows")
        return 0
    cols = ["symbol", "listed_in", "price", "pe_ratio", "dividend_yield", "change_1y_pct", "market_cap",
            "free_float", "volume_avg_30d"]
    out = s.reindex(columns=cols).copy()
    out["symbol"] = out["symbol"].str.strip().str.upper()
    out.insert(0, "date", date.today())
    out = out.drop_duplicates("symbol")
    n = db.upsert(con, "screener_snapshot", out, ["date", "symbol"])
    log.info("Screener snapshot: %d symbols", n)
    return n


# ---------------- company pages ----------------
def parse_company(html: str) -> tuple[list[tuple], list[tuple]]:
    """Return (stats rows [(item, value, text)], financial rows [(period_type, period, item, value)])."""
    soup = BeautifulSoup(html, "html.parser")
    stats = []
    seen: dict[str, int] = {}
    for it in soup.select(".stats_item"):
        lab, val = it.select_one(".stats_label"), it.select_one(".stats_value")
        if not lab or not val:
            continue
        name = re.sub(r"[\s*^]+$", "", lab.get_text(" ", strip=True)).strip()
        text = val.get_text(" ", strip=True)
        if not name:
            continue
        if "%" in text and name == "Free Float":
            name = "Free Float %"
        name = name.replace("(000' s )", "(000s)")
        if name not in PROFILE_ITEMS:      # skip the intraday trading fields
            continue
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            continue
        stats.append((name, number(text), text))

    rows = []
    fin = soup.select_one("#financials")
    if fin:
        for panel in fin.select(".tabs__panel"):
            ptype = panel.get("data-name", "").lower()     # annual / quarterly
            rows += _table_rows(panel.select_one("table"), ptype)
    rat = soup.select_one("#ratios")
    if rat:
        rows += _table_rows(rat.select_one("table"), "ratio")
    return stats, rows


def _table_rows(table, ptype: str) -> list[tuple]:
    if table is None:
        return []
    heads = [th.get_text(strip=True) for th in table.select("th")][1:]
    out = []
    for tr in table.select("tbody tr"):
        cells = tr.select("td")
        if len(cells) < 2:
            continue
        item = cells[0].get_text(strip=True)
        for period, td in zip(heads, cells[1:]):
            out.append((ptype, period, item, number(td.get_text(strip=True))))
    return out


def fetch_company(symbol: str, session: requests.Session) -> tuple[list[tuple], list[tuple]] | None:
    try:
        r = session.get(COMPANY_PAGE.format(symbol), timeout=30)
        r.raise_for_status()
    except requests.RequestException as e:
        log.warning("%s: company page unavailable (%s)", symbol, e)
        return None
    return parse_company(r.text)


def update_companies(con, symbols: list[str], force: bool = False) -> int:
    ensure_schema(con)
    today = date.today()
    fresh = set()
    if not force:
        fresh = {r[0] for r in con.execute(
            "SELECT DISTINCT symbol FROM company_stats WHERE fetched_on >= ?",
            [today - timedelta(days=REFRESH_DAYS)]).fetchall()}
    todo = [s for s in dict.fromkeys(symbols) if s not in fresh]
    session = requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0"
    done = 0
    for i, sym in enumerate(todo, 1):
        res = fetch_company(sym, session)
        time.sleep(REQUEST_PAUSE_S)
        if res is None:
            continue
        stats, rows = res
        if stats:
            st = pd.DataFrame(stats, columns=["item", "value", "text"]).assign(symbol=sym, fetched_on=today)
            con.execute("DELETE FROM company_stats WHERE symbol = ?", [sym])
            db.upsert(con, "company_stats", st[["symbol", "item", "value", "text", "fetched_on"]], ["symbol", "item"])
        if rows:
            fn = pd.DataFrame(rows, columns=["period_type", "period", "item", "value"]).assign(
                symbol=sym, fetched_on=today).drop_duplicates(["period_type", "period", "item"])
            new = _record_periods(con, sym, fn, today)
            if new:
                log.info("%s: new results on PSX (%s)", sym, ", ".join(new))
            db.upsert(con, "financials", fn[["symbol", "period_type", "period", "item", "value", "fetched_on"]],
                      ["symbol", "period_type", "period", "item"])
        done += 1
        if i % 20 == 0 or i == len(todo):
            log.info("Company pages: %d/%d", i, len(todo))
    log.info("Company pages: %d fetched, %d still fresh from this week", done, len(fresh & set(symbols)))
    return done


def symbols_to_track(con) -> list[str]:
    """The tradable pool (100 most traded), plus anything you hold or pinned."""
    from . import buyplan, portfolio
    pool = [r[0] for r in con.execute("SELECT symbol FROM universe WHERE tradable ORDER BY symbol").fetchall()]
    held = portfolio.load_trades()["symbol"].unique().tolist()
    pinned = [x.upper() for x in buyplan.load_settings().get("pinned", [])]
    uni = {r[0] for r in con.execute("SELECT symbol FROM universe").fetchall()}
    return [s for s in dict.fromkeys(pool + held + pinned) if s in uni]


def update_all(force: bool = False) -> None:
    con = db.connect()
    try:
        snapshot_screener(con)
        update_companies(con, symbols_to_track(con), force=force)
    finally:
        con.close()


# ---------------- summary used by the long-term list ----------------
def latest(con) -> pd.DataFrame:
    """One row per symbol: P/E, earnings yield, dividend yield, years of profit figures, and the profit check."""
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    if not {"screener_snapshot", "financials", "company_stats"} <= tables:
        return pd.DataFrame()
    scr = con.execute("""SELECT symbol, pe_ratio, dividend_yield, listed_in FROM screener_snapshot
                         WHERE date = (SELECT max(date) FROM screener_snapshot)""").df().set_index("symbol")
    pe_ttm = con.execute("""SELECT symbol, value FROM company_stats WHERE item LIKE 'P/E Ratio%'""").df()
    pe_ttm = pe_ttm.set_index("symbol")["value"]
    fin = con.execute("""SELECT symbol, period, value FROM financials
                         WHERE period_type = 'annual' AND item = 'Profit after Taxation'""").df()
    out = pd.DataFrame(index=sorted(set(scr.index) | set(pe_ttm.index) | set(fin["symbol"])))
    out.index.name = "symbol"
    # prefer the company page's trailing P/E; the screener's 0 means "not available"
    pe = pe_ttm.reindex(out.index)
    pe = pe.fillna(scr["pe_ratio"].replace(0, np.nan).reindex(out.index))
    out["pe"] = pe
    out["earnings_yield"] = np.where(pe > 0, 1 / pe, np.nan)
    out["dividend_yield"] = scr["dividend_yield"].reindex(out.index) / 100
    out["listed_in"] = scr["listed_in"].reindex(out.index)
    if not fin.empty:
        fin = fin.dropna(subset=["value"])
        fin["year"] = pd.to_numeric(fin["period"].str.extract(r"(\d{4})")[0], errors="coerce")
        fin = fin.dropna(subset=["year"]).sort_values("year").groupby("symbol").tail(4)
        g = fin.groupby("symbol")
        out["profit_years"] = g.size().reindex(out.index)
        out["loss_years"] = g["value"].apply(lambda v: int((v <= 0).sum())).reindex(out.index)
        out["first_loss_year"] = fin[fin["value"] <= 0].groupby("symbol")["year"].max().reindex(out.index)
    else:
        out["profit_years"] = np.nan
        out["loss_years"] = np.nan
        out["first_loss_year"] = np.nan
    out["check"] = [_check(r) for _, r in out.iterrows()]
    return out.reset_index()


def _check(r) -> str:
    if pd.isna(r.get("profit_years")) or r["profit_years"] < MIN_PROFIT_YEARS:
        return "no data"
    if r["loss_years"] > 0:
        return f"loss in {int(r['first_loss_year'])}"
    if not (r["pe"] > 0):
        return "no P/E"
    return "pass"


def company_tables(con, symbol: str) -> dict:
    """Annual / quarterly / ratio tables and profile stats for one company (for the dashboard)."""
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    if "financials" not in tables:
        return {}
    fin = con.execute("SELECT * FROM financials WHERE symbol = ?", [symbol]).df()
    stats = con.execute("SELECT item, text, fetched_on FROM company_stats WHERE symbol = ?", [symbol]).df()
    out = {"stats": stats}
    for ptype in ["annual", "quarterly", "ratio"]:
        f = fin[fin["period_type"] == ptype]
        if f.empty:
            continue
        t = f.pivot(index="item", columns="period", values="value")
        out[ptype] = t[sorted(t.columns, key=_period_key, reverse=True)]
    return out


def _period_key(p: str):
    m = re.match(r"Q(\d) (\d{4})", p)
    return (int(m.group(2)), int(m.group(1))) if m else (int(re.sub(r"\D", "", p) or 0), 9)
