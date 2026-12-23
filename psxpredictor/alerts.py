"""Alerts about your holdings and target list (Phase 9c).

    action  something to do or decide: a holding left the Sharia list, a bonus to record, a red flag ...
    info    worth knowing: a dividend to log, new results reviewed, an ETF index changed ...

Used by the buy plan, the weekly run (outputs/alerts_<date>.txt) and the dashboard's Portfolio tab.
    python main.py alerts
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from . import config, features, portfolio

CA_TEXT = {
    "XD": "is trading ex-dividend: log the dividend in your dividends file when it's paid",
    "XB": "is trading ex-bonus: when the bonus shares reach your account, record them as a trade with price 0",
    "XR": "is trading ex-rights: a rights issue needs a decision (subscribe, sell the rights, or let them lapse)",
}
ETF_INDEX = {"MIIETF": "MII30", "MZNPETF": "MZNPI"}


@dataclass
class Alert:
    level: str      # "action" or "info"
    kind: str
    symbol: str
    message: str


def _tables(con) -> set[str]:
    return {r[0] for r in con.execute("SHOW TABLES").fetchall()}


def check(con, settings: dict | None = None, target: pd.Series | None = None,
          pos: pd.DataFrame | None = None) -> list[Alert]:
    from . import buyplan
    s = settings or buyplan.load_settings()
    pos = portfolio.positions(con) if pos is None else pos
    tables = _tables(con)
    uni = con.execute("SELECT symbol, ca_flag FROM universe").df().set_index("symbol")
    sharia = set(uni.index)
    held = pos["symbol"].tolist() if not pos.empty else []
    stocks_held = [x for x in held if x not in config.SHARIA_ETFS]
    watch = list(dict.fromkeys(stocks_held + [p.upper() for p in s["pinned"]]
                               + ([] if target is None else [x for x in target.index if x not in config.SHARIA_ETFS])))
    out: list[Alert] = []

    # 1. Sharia status
    for sym in dict.fromkeys(stocks_held + [p.upper() for p in s["pinned"]]):
        if sym not in sharia:
            since = ""
            if "universe_history" in tables:
                last = con.execute("SELECT max(date) FROM universe_history WHERE symbol = ?", [sym]).fetchone()[0]
                since = f" (last listed {last:%d %b %Y})" if last else ""
            out.append(Alert("action", "sharia", sym, f"{sym} is no longer in the KMI All Share index, the Sharia "
                             f"list{since}. The buy plan has stopped buying it; decide whether to keep it."))

    # 2. Corporate actions flagged on the index list (XD / XB / XR)
    for sym in watch:
        flag = uni["ca_flag"].get(sym) if sym in uni.index else None
        if isinstance(flag, str) and flag:
            for code in ("XB", "XR", "XD"):
                if code in flag and (sym in held or code != "XD"):
                    out.append(Alert("action" if code != "XD" else "info", "corporate_action", sym,
                                     f"{sym} {CA_TEXT[code]}."))

    # 3. Price gaps beyond the daily limit since you bought (bonus / split) with nothing recorded
    out += _unrecorded_actions(con, pos)

    # 4. Concentration
    if not pos.empty:
        st = pos[~pos["is_etf"]]
        for _, r in st.iterrows():
            if r["weight"] > s["max_stock_weight"] * 1.2:
                out.append(Alert("info", "concentration", r["symbol"],
                                 f"{r['symbol']} is {r['weight']:.0%} of your holdings (limit "
                                 f"{s['max_stock_weight']:.0%}). New money goes elsewhere until it's back in range."))
        for name, wt in st.groupby("sector")["weight"].sum().items():
            if wt > s["max_sector_weight"] * 1.2:
                out.append(Alert("info", "concentration", name, f"{name} is {wt:.0%} of your holdings "
                                 f"(sector limit {s['max_sector_weight']:.0%})."))

    # 5. Held stocks that fell off the long-term list
    if target is not None and stocks_held:
        off = [x for x in stocks_held if x not in target.index and x in sharia]
        if off:
            out.append(Alert("info", "list", ",".join(off), f"Not on the current long-term list, so no new money: "
                             f"{', '.join(off)}. Kept, not sold."))

    # 6. ETF index changes (the ETFs you hold or target follow these indices)
    etfs = [e for e in config.SHARIA_ETFS if e in held or s["core_etfs"].get(e, 0) > 0]
    out += _etf_index_changes(con, etfs, tables)

    # 7. Company reviews: red flags and new results
    if "company_reviews" in tables and watch:
        rv = con.execute("""SELECT * FROM company_reviews WHERE created_at >= current_date - 14
                            AND symbol IN (SELECT unnest(?)) ORDER BY created_at DESC""", [watch]).df()
        for r in rv.itertuples():
            flags = list(r.red_flags) if r.red_flags is not None else []
            if r.decision_needed or flags:
                out.append(Alert("action" if r.decision_needed else "info", "review", r.symbol,
                                 f"{r.symbol} {r.period} results: {r.note}"
                                 + (f" Red flags: {'; '.join(flags)}." if flags else "")))
            else:
                out.append(Alert("info", "review", r.symbol, f"{r.symbol} {r.period} results reviewed: {r.note}"))
    order = {"action": 0, "info": 1}
    return sorted(out, key=lambda a: order[a.level])


def _unrecorded_actions(con, pos: pd.DataFrame) -> list[Alert]:
    trades = portfolio.load_trades()
    if pos.empty or trades.empty:
        return []
    out = []
    k = con.execute("SELECT date, close FROM prices WHERE symbol = 'KMI30' ORDER BY date").df()
    k["date"] = pd.to_datetime(k["date"])
    kmi_move = k.set_index("date")["close"].pct_change()
    for sym in pos.loc[~pos["is_etf"], "symbol"]:
        t = trades[trades["symbol"] == sym]
        bonus = sorted(t.loc[t["price"] == 0, "date"])      # each recorded bonus answers one price gap
        first = t["date"].min()
        p = con.execute("SELECT date, open, high, low, close, volume FROM prices WHERE symbol = ? AND date >= ? "
                        "ORDER BY date", [sym, (first - timedelta(days=10)).date()]).df()
        if len(p) < 2:
            continue
        p["date"] = pd.to_datetime(p["date"])
        adj = features.adjust_for_corporate_actions(p)
        ratio = p["close"] / p["close"].shift(1)
        for d, rt in zip(adj.loc[adj["corp_action"], "date"], ratio[adj["corp_action"].values]):
            if d <= first or kmi_move.get(d, 0) < -0.07:   # market-wide crash day, not a corporate action
                continue
            if rt >= 1 or t.loc[t["date"] < d, "quantity"].sum() <= 0:   # a rise, or you held none that day
                continue
            match = next((b for b in bonus if b >= d - pd.Timedelta(days=7)), None)
            if match is not None:
                bonus.remove(match)
            else:
                out.append(Alert("action", "unrecorded_action", sym,
                                 f"{sym}'s price fell {1 - rt:.0%} on {d:%d %b %Y}, beyond the daily limit: most "
                                 f"likely a bonus issue or split. If you received shares, record them as a trade "
                                 f"with price 0; until then the holdings value is understated."))
    return out


def _etf_index_changes(con, etfs: list[str], tables: set[str]) -> list[Alert]:
    if not etfs or "screener_snapshot" not in tables:
        return []
    dates = [r[0] for r in con.execute(
        "SELECT DISTINCT date FROM screener_snapshot ORDER BY date DESC LIMIT 2").fetchall()]
    if len(dates) < 2:
        return []
    snap = con.execute("SELECT date, symbol, listed_in FROM screener_snapshot WHERE date IN (?, ?)", dates).df()
    out = []
    for etf in etfs:
        idx = ETF_INDEX[etf]
        mem = {d: set(snap[(snap["date"] == d) & snap["listed_in"].fillna("").str.split(",").apply(
            lambda x: idx in x)]["symbol"]) for d in dates}
        new, old = mem[dates[0]], mem[dates[1]]
        if new and old and new != old:
            add, rem = sorted(new - old), sorted(old - new)
            out.append(Alert("info", "etf_index", etf, f"{idx} (tracked by {etf}) changed since {dates[1]:%d %b}: "
                             + (f"added {', '.join(add)}" if add else "")
                             + ("; " if add and rem else "") + (f"removed {', '.join(rem)}" if rem else "")
                             + ". The ETF rebalances itself; nothing to do."))
    return out


def to_text(alerts: list[Alert]) -> str:
    if not alerts:
        return "No alerts.\n"
    lines = []
    for a in alerts:
        lines.append(f"  {'!' if a.level == 'action' else '-'} {a.message}")
    return "\n".join(lines) + "\n"


def write(con, alerts: list[Alert], review_text: str = "") -> str:
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    text = (f"PSX Predictor - alerts for {date.today()}\n"
            "  ! = needs a decision or an action, - = for information\n\n" + to_text(alerts))
    if review_text:
        text += "\nCompany reviews (Claude, from the PSX data portal figures)\n\n" + review_text
    (config.OUTPUT_DIR / f"alerts_{date.today()}.txt").write_text(text, encoding="utf-8")
    return text


def report(run_reviews: bool = True) -> str:
    """Weekly step: review new company results with Claude, then write and return the alerts report."""
    from . import buyplan, db, fundamentals, longterm, reviews
    con = db.connect()
    try:
        if run_reviews:
            reviews.run(con)
        s = buyplan.load_settings()
        sharia = {r[0] for r in con.execute("SELECT symbol FROM universe").fetchall()}
        tw, _ = buyplan.target_weights(s, longterm.load_panel(con), sharia, fundamentals.latest(con))
        found = check(con, s, tw)
        rv = reviews.recent(con, days=14)
        return write(con, found, reviews.to_text(rv) if not rv.empty else "")
    finally:
        con.close()
