"""Download prices, universe and macro data into DuckDB (incremental)."""
import logging
import re
from datetime import date, timedelta

import pandas as pd
import psxdata
import requests

from . import config, db

log = logging.getLogger(__name__)

PRICE_COLS = ["symbol", "date", "open", "high", "low", "close", "volume", "is_anomaly"]
MIN_UNIVERSE = 100       # KMI All Share has about 297 names; far fewer means a broken page, not a real change
FX_URL = "https://api.frankfurter.dev/v2/providers/sbp/rates"


def normalize_symbol(sym: str, listed: set[str]) -> str:
    """Index lists append XD/XB/XR (ex-dividend/bonus/rights) to symbols, e.g. SNGPXD."""
    sym = sym.strip().upper()
    base = re.sub(r"(XD|XB|XR)+$", "", sym)
    return base if sym not in listed and base in listed else sym


def ca_flag(sym: str, listed: set[str]) -> str | None:
    """'XD', 'XB', 'XR' (or a combination such as 'XBXD') when the index list marks a corporate action."""
    raw = sym.strip().upper()
    base = normalize_symbol(raw, listed)
    return raw[len(base):] or None if raw != base else None


def update_universe(con) -> list[str]:
    """Store current constituents of the wide Sharia index (flagging KMI-30 members); return all symbols."""
    syms = psxdata.symbols()
    listed = set(syms["symbol"].str.upper())
    sector_of = dict(zip(syms["symbol"].str.upper(), syms["sector_name"].str.strip().str.title()))
    wide = psxdata.indices(config.UNIVERSE_INDEX, cache=False)
    core = {normalize_symbol(s, listed) for s in psxdata.indices(config.CORE_INDEX, cache=False)["symbol"]}
    stored = universe_symbols(con)
    if stored and (len(wide) < MIN_UNIVERSE or not core):
        # replacing the list with this would raise false "left the Sharia list" alerts for your holdings
        log.error("PSX returned an incomplete index list (%d names, %d in %s): keeping the stored list",
                  len(wide), len(core), config.CORE_INDEX)
        return stored
    out = pd.DataFrame({
        "symbol": [normalize_symbol(s, listed) for s in wide["symbol"]],
        "name": wide["name"],
        "index_name": config.UNIVERSE_INDEX,
        "idx_weight": pd.to_numeric(wide.get("idx_weight"), errors="coerce"),
        "market_cap_m": pd.to_numeric(wide.get("market_cap_m"), errors="coerce"),
        "as_of": date.today(),
    })
    out["ca_flag"] = [ca_flag(s, listed) for s in wide["symbol"]]
    out["sector"] = out["symbol"].map(sector_of)
    out["in_kmi30"] = out["symbol"].isin(core)
    # until the daily run sets it from the day's tradable list, tradable = KMI-30 membership
    prev = dict(con.execute("SELECT symbol, tradable FROM universe").fetchall())
    out["tradable"] = [prev.get(s) if prev.get(s) is not None else c for s, c in zip(out["symbol"], out["in_kmi30"])]
    out = out.drop_duplicates("symbol")
    con.begin()      # all or nothing: a failure part-way must not leave an empty Sharia list
    try:
        con.execute("DELETE FROM universe WHERE NOT list_contains(?, symbol)", [out["symbol"].tolist()])
        db.upsert(con, "universe", out, ["symbol"])
        con.commit()
    except Exception:
        con.rollback()
        raise
    # dated membership, so a stock leaving the Sharia list (or going ex-dividend) can be noticed later
    hist = out[["symbol", "in_kmi30", "ca_flag"]].assign(date=date.today())
    db.upsert(con, "universe_history", hist[["date", "symbol", "in_kmi30", "ca_flag"]], ["date", "symbol"])
    log.info("Universe %s: %d symbols (%d in %s)", config.UNIVERSE_INDEX, len(out), out["in_kmi30"].sum(),
             config.CORE_INDEX)
    return out["symbol"].tolist()


def set_tradable(con, symbols: list[str]) -> None:
    """Mark today's tradable list (used by news tagging and the dashboard)."""
    con.execute("UPDATE universe SET tradable = list_contains(?, symbol)", [list(symbols)])


def universe_symbols(con) -> list[str]:
    return [r[0] for r in con.execute("SELECT symbol FROM universe ORDER BY symbol").fetchall()]


def _clean_prices(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    df = df.copy()
    df["symbol"] = symbol
    df["date"] = pd.to_datetime(df["date"]).dt.date
    if "is_anomaly" not in df:
        df["is_anomaly"] = False
    df = df.dropna(subset=["close"])
    df = df[df["close"] > 0]
    # psxdata returns newest first and occasionally duplicate dates.
    df = df.sort_values("date").drop_duplicates("date", keep="last")
    df["volume"] = df["volume"].fillna(0).astype("int64")
    return df[PRICE_COLS]


def last_complete_day() -> date:
    """Today once PSX has closed (after the post-close session), otherwise yesterday."""
    from datetime import datetime, time
    now = datetime.now()  # machine clock is PKT
    closes = time(16, 50) if now.weekday() == 4 else time(15, 50)
    return now.date() if now.time() >= closes else now.date() - timedelta(days=1)


def update_prices(con, symbols: list[str]) -> None:
    last = dict(con.execute("SELECT symbol, max(date) FROM prices GROUP BY symbol").fetchall())
    end = last_complete_day()
    # drop any partial bar stored by an earlier run during trading hours
    con.execute("DELETE FROM prices WHERE date > ?", [end])
    for i, sym in enumerate(symbols, 1):
        start = last.get(sym)
        start = (start - timedelta(days=config.REFETCH_OVERLAP_DAYS)) if start else config.HISTORY_START
        try:
            raw = psxdata.stocks(sym, start=start, end=end, cache=False)
        except Exception as e:  # one bad symbol must not stop the run
            log.warning("[%d/%d] %s: fetch failed (%s)", i, len(symbols), sym, e)
            continue
        clean = _clean_prices(raw, sym)
        n = db.upsert(con, "prices", clean[clean["date"] <= end], ["symbol", "date"])
        log.info("[%d/%d] %s: %d rows from %s", i, len(symbols), sym, n, start)


def update_fx(con) -> None:
    last = con.execute("SELECT max(date) FROM fx").fetchall()[0][0]
    start = (last - timedelta(days=config.REFETCH_OVERLAP_DAYS)) if last else config.HISTORY_START
    r = requests.get(FX_URL, params={"base": "USD", "quotes": "PKR", "from": start.isoformat()}, timeout=30)
    r.raise_for_status()
    df = pd.DataFrame(r.json())
    if df.empty:
        return
    df = pd.DataFrame({"date": pd.to_datetime(df["date"]).dt.date, "usd_pkr": df["rate"].astype(float)})
    n = db.upsert(con, "fx", df.drop_duplicates("date"), ["date"])
    log.info("USD/PKR: %d rows from %s", n, start)


def load_policy_rate() -> pd.DataFrame:
    df = pd.read_csv(config.POLICY_RATE_CSV, parse_dates=["effective_date"])
    return df.sort_values("effective_date")[["effective_date", "policy_rate"]]


ETF_PAGE = "https://dps.psx.com.pk/etf/{}"


def etf_quote(symbol: str) -> dict:
    """Last price and PSX's indicative NAV (iNAV) from the public ETF page. Empty dict if unavailable."""
    from bs4 import BeautifulSoup
    try:
        r = requests.get(ETF_PAGE.format(symbol), timeout=20, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
    except requests.RequestException as e:
        log.warning("%s: ETF page unavailable (%s)", symbol, e)
        return {}
    soup = BeautifulSoup(r.text, "html.parser")
    out = {}
    close = soup.select_one(".quote__close")
    if close:
        out["price"] = _num(close.get_text())
    for item in soup.select(".stats_item"):
        label = item.select_one(".stats_label")
        if label and label.get_text(strip=True) == "iNAV":
            out["inav"] = _num(item.select_one(".stats_value").get_text())
            note = item.select_one(".stats_note")
            out["inav_time"] = note.get_text(strip=True).replace("Last Updated:", "").strip() if note else None
    if out.get("price") and out.get("inav"):
        out["premium"] = out["price"] / out["inav"] - 1
    return out


def _num(s: str) -> float | None:
    m = re.search(r"-?\d[\d,]*(?:\.\d+)?", s or "")
    return float(m.group().replace(",", "")) if m else None


def update_all() -> None:
    con = db.connect()
    try:
        symbols = update_universe(con)
        update_prices(con, symbols + config.MARKET_INDICES + config.CHART_INDICES + config.SHARIA_ETFS)
        update_fx(con)
        summary = con.execute(
            "SELECT count(DISTINCT symbol), count(*), min(date), max(date) FROM prices").fetchall()[0]
        log.info("Prices: %d symbols, %d rows, %s to %s", *summary)
    finally:
        con.close()
