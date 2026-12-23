"""Buy-day plan (Phase 9): what to buy with today's budget so holdings move toward the target.

Never sells. Money goes to the largest gaps between target and current weight, in at most
`orders_per_buy` orders, rounded to whole shares. Checks Sharia membership, ETF price vs iNAV,
and order size vs a typical day's trading.
    python main.py buyplan --budget 50000
"""
from __future__ import annotations

import json
import math
from datetime import datetime

import pandas as pd
import yaml

from . import alerts, config, db, dca, fundamentals, ingest, longterm, portfolio

DEFAULTS = {
    "budget": 50000,
    "core_share": 0.8,
    "core_etfs": {"MIIETF": 1.0, "MZNPETF": 0.0},
    "stocks": "auto",
    "n_stocks": 10,
    "pinned": [],
    "excluded": [],
    "max_stock_weight": 0.10,
    "max_sector_weight": 0.25,
    "orders_per_buy": 2,
    "min_order": 20000,
    "fees": {"commission_rate": 0.0015, "commission_min": 50, "other_rate": 0.0025},
    "use_short_term_tiebreak": False,
    "etf_max_premium": 0.01,
    "liquidity_warn_share": 0.10,
}

HEADER = """\
# PSX Predictor buy-plan settings. Edit and save; delete this file to get the defaults back.
#
# core_share   share of your holdings kept in Sharia ETFs. The Phase 9 backtest (2018-2026, 4 buys a month)
#              found buying the KMI-30 index alone beat every stock-picking mix tested (22.1% a year vs
#              19.7% for 40% ETF / 60% stocks), so the default is ETF-heavy. Lower it if you want more stocks.
# core_etfs    how the ETF part is split. MIIETF: 30 stocks, more traded. MZNPETF: 12 stocks.
# stocks       "auto" = the long-term list (momentum + low volatility), or a list such as [MEBL, OGDC]
# pinned       stocks always kept in the stock part; excluded: stocks never bought
# fees         commission_rate, commission_min (rupees per order), other_rate (taxes and charges)
# use_short_term_tiebreak  let the 5-day model choose between near-equal gaps (off: it didn't help in the test)
"""


PRICE_STALE_DAYS = 5      # a plan made on prices older than this says so (allows a long weekend)


def _clean(user: dict) -> dict:
    """Settings file merged over the defaults; a key left blank in the file means its default."""
    s = DEFAULTS | {k: v for k, v in user.items() if v is not None}
    s["fees"] = DEFAULTS["fees"] | {k: v for k, v in (user.get("fees") or {}).items() if v is not None}
    return s


def check_settings(user) -> list[str]:
    """Plain-language problems in a settings file's content. Empty list = usable."""
    if not isinstance(user, dict):
        return ["The file must be a list of `name: value` lines."]
    s, out = _clean(user), []
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    unknown = [str(k) for k in user if k not in DEFAULTS]
    if unknown:
        out.append(f"Unknown setting: {', '.join(unknown)}.")
    for k in ["core_share", "max_stock_weight", "max_sector_weight", "liquidity_warn_share"]:
        if not num(s[k]) or not 0 <= s[k] <= 1:
            out.append(f"{k} must be between 0 and 1 (0.8 means 80%).")
    for k in ["max_stock_weight", "max_sector_weight"]:
        if s[k] == 0:
            out.append(f"{k} must be above 0.")
    for k in ["budget", "min_order"]:
        if not num(s[k]) or s[k] <= 0:
            out.append(f"{k} must be above 0.")
    for k in ["n_stocks", "orders_per_buy"]:
        if not isinstance(s[k], int) or isinstance(s[k], bool) or s[k] < 1:
            out.append(f"{k} must be a whole number of at least 1.")
    if not num(s["etf_max_premium"]) or s["etf_max_premium"] < 0:
        out.append("etf_max_premium can't be negative.")
    if not isinstance(s["use_short_term_tiebreak"], bool):
        out.append("use_short_term_tiebreak must be true or false.")
    for k in ["pinned", "excluded"]:
        if not isinstance(s[k], list) or not all(isinstance(x, str) for x in s[k]):
            out.append(f"{k} must be a list such as [MEBL, OGDC].")
    if s["stocks"] != "auto" and not (isinstance(s["stocks"], list) and all(isinstance(x, str) for x in s["stocks"])):
        out.append('stocks must be "auto" or a list such as [MEBL, OGDC].')
    etfs = s["core_etfs"]
    if not isinstance(etfs, dict) or not all(num(v) and v >= 0 for v in etfs.values()):
        out.append("core_etfs must give each ETF a share of 0 or more.")
    else:
        other = [k for k in etfs if k not in config.SHARIA_ETFS]
        if other:
            out.append(f"Not a Sharia ETF this tool supports: {', '.join(map(str, other))}.")
        if num(s["core_share"]) and s["core_share"] > 0 and sum(etfs.values()) == 0:
            out.append("core_share is above 0 but no ETF in core_etfs has a share.")
    if not isinstance(s["fees"], dict) or not all(num(v) and v >= 0 for v in s["fees"].values()) \
            or set(s["fees"]) - set(DEFAULTS["fees"]):
        out.append("fees needs commission_rate, commission_min and other_rate, each 0 or more.")
    return out


def load_settings() -> dict:
    if not config.TARGET_FILE.exists():
        save_settings(DEFAULTS)
    user = yaml.safe_load(config.TARGET_FILE.read_text(encoding="utf-8")) or {}
    return _clean(user)


def save_settings(s: dict) -> None:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.TARGET_FILE.write_text(HEADER + "\n" + yaml.safe_dump(s, sort_keys=False), encoding="utf-8")


def target_weights(s: dict, panel: longterm.Panel, sharia: set[str],
                   fund: pd.DataFrame | None = None) -> tuple[pd.Series, pd.DataFrame | None]:
    core = {k: v for k, v in (s["core_etfs"] or {}).items() if v > 0}
    core_total = sum(core.values()) or 1.0
    w = {k: s["core_share"] * v / core_total for k, v in core.items()}
    excluded = {x.upper() for x in s["excluded"]}
    excluded |= {x for x in panel.stocks if x not in sharia}
    scored = None
    pinned = [x.upper() for x in s["pinned"]]
    if s["stocks"] == "auto":
        scored = longterm.current_list(panel, s["n_stocks"], s["max_sector_weight"], excluded, fund, pinned)
        names = scored.loc[scored["selected"], "symbol"].tolist()
    else:
        names = [x.upper() for x in s["stocks"]]
    names = list(dict.fromkeys(pinned + names))
    names = [x for x in names if x not in excluded][: max(s["n_stocks"], len(s["pinned"]))]
    stock_share = 1 - s["core_share"]
    if names and stock_share > 0:
        each = min(stock_share / len(names), s["max_stock_weight"])
        w |= {x: each for x in names}
    tw = pd.Series(w, dtype=float)
    spare = 1 - tw.sum()
    held_etfs = [k for k in core if tw[k] > 0]
    if spare > 1e-9 and held_etfs:
        # stocks capped at max_stock_weight leave money over: it goes to the ETFs, so the cap really holds
        tw[held_etfs] += spare * tw[held_etfs] / tw[held_etfs].sum()
    tw = tw[tw > 0]
    if tw.empty:
        raise ValueError("The settings leave nothing to buy: check core_share, core_etfs, stocks and excluded.")
    return tw / tw.sum(), scored      # without ETFs there is nowhere else to put it, so stocks scale up


def _fees(s: dict) -> dca.Fees:
    return dca.Fees(**s["fees"])


def build(budget: float | None = None, live_etf: bool = True, panel: longterm.Panel | None = None) -> dict:
    """`panel` lets a caller pass prices it already loaded (the dashboard's cache); it is only read."""
    s = load_settings()
    budget = float(budget or s["budget"])
    con = db.connect(read_only=True)
    try:
        panel = panel or longterm.load_panel(con)
        sharia = {r[0] for r in con.execute("SELECT symbol FROM universe").fetchall()}
        pos = portfolio.positions(con)
        fund = fundamentals.latest(con)
        tw, scored = target_weights(s, panel, sharia, fund)
        px = portfolio.last_prices(con, list(set(tw.index) | set(pos["symbol"])))
        names = dict(con.execute("SELECT symbol, name FROM universe").fetchall())
        sectors = dict(con.execute("SELECT symbol, sector FROM universe").fetchall())
        alert_list = alerts.check(con, s, tw, pos)
    finally:
        con.close()
    price = px.set_index("symbol")["close"]
    price_date = pd.Timestamp(px["date"].max()).date()

    held = pos.set_index("symbol")["value"].fillna(0.0) if not pos.empty else pd.Series(dtype=float)
    total = held.sum() + budget
    alerts_txt = [x.message for x in alert_list]
    alerts_lvl = {x.message: x.level for x in alert_list}

    def warn(msg: str) -> None:
        alerts_txt.insert(0, msg)
        alerts_lvl[msg] = "action"

    age = (datetime.now().date() - price_date).days
    if age > PRICE_STALE_DAYS:
        warn(f"Prices are {age} days old (close of {price_date:%d %b %Y}). Update the data before you order: "
             f"`python main.py update`.")
    if not pos.empty and pos["close"].isna().any():
        warn(f"No stored price for {', '.join(pos.loc[pos['close'].isna(), 'symbol'])}: counted as Rs 0 in this plan.")

    gaps = tw * total - held.reindex(tw.index).fillna(0.0)
    gaps = gaps[price.reindex(gaps.index).notna()]
    n_orders = int(min(s["orders_per_buy"], max(1, budget // s["min_order"])))
    prefer = _short_term_scores() if s["use_short_term_tiebreak"] else None
    chosen = dca.choose(gaps, n_orders, prefer)
    amounts = dca.allocate(budget, gaps, chosen, s["min_order"])

    fees = _fees(s)
    traded = panel.traded.iloc[-1]
    rows, spent = [], 0.0
    for sym, amt in amounts.items():
        p = float(price[sym])
        note = []
        if sym in config.SHARIA_ETFS and live_etf:
            q = ingest.etf_quote(sym)
            if q.get("price"):
                p = q["price"]
            if q.get("premium") is not None:
                note.append(f"price vs iNAV {q['premium']:+.2%}")
                if q["premium"] > s["etf_max_premium"]:
                    warn(f"{sym} trades {q['premium']:.1%} above its iNAV. Consider waiting or "
                         f"using a limit order near {q['inav']:.2f}.")
        qty = math.floor((amt - fees.cost(amt)) / p)
        if qty <= 0:
            continue
        gross = qty * p
        fee = fees.cost(gross)
        tv = traded.get(sym)
        if pd.notna(tv) and tv > 0 and gross > s["liquidity_warn_share"] * tv:
            note.append(f"order is {gross / tv:.0%} of a typical day's trading: use a limit order")
        spent += gross + fee
        rows.append({
            "symbol": sym, "name": config.SHARIA_ETFS_NAMES.get(sym) or names.get(sym, sym),
            "sector": "Sharia ETF" if sym in config.SHARIA_ETFS else sectors.get(sym, ""),
            "shares": qty, "price": round(p, 2), "amount": round(gross), "est_fees": round(fee),
            "target_%": round(tw[sym] * 100, 1),
            "now_%": round(held.get(sym, 0.0) / (total - budget) * 100, 1) if total > budget else 0.0,
            "note": "; ".join(note),
        })
    orders = pd.DataFrame(rows)
    after = held.reindex(tw.index.union(held.index)).fillna(0.0)
    for r in rows:
        after[r["symbol"]] = after.get(r["symbol"], 0.0) + r["amount"]
    now = held.reindex(after.index).fillna(0.0)
    weights = pd.DataFrame({
        "target_%": (tw.reindex(after.index).fillna(0) * 100).round(1),
        "now_%": (now / now.sum() * 100).round(1) if now.sum() > 0 else 0.0,
        "after_%": (after / after.sum() * 100).round(1),
    }).sort_values("target_%", ascending=False)
    return {"date": datetime.now().date(), "price_date": price_date, "budget": budget, "orders": orders,
            "leftover": budget - spent, "alerts": alerts_txt, "alert_levels": alerts_lvl,
            "weights": weights, "settings": s, "scored": scored,
            "holdings_value": float(held.sum())}


def _short_term_scores() -> pd.Series | None:
    con = db.connect(read_only=True)
    try:
        r = con.execute("""SELECT symbol, prob_up FROM prediction_log
                           WHERE date = (SELECT max(date) FROM prediction_log)""").df()
    except Exception:
        return None
    finally:
        con.close()
    return r.set_index("symbol")["prob_up"] if not r.empty else None


def to_text(plan: dict) -> str:
    s = plan["settings"]
    lines = [f"PSX Predictor - buy plan for {plan['date']}  (prices: close of {plan['price_date']})",
             f"Budget Rs {plan['budget']:,.0f}; holdings now Rs {plan['holdings_value']:,.0f}; "
             f"target {s['core_share']:.0%} Sharia ETFs, {1 - s['core_share']:.0%} stocks", ""]
    if plan["alerts"]:
        lv = plan.get("alert_levels", {})
        lines += ["Alerts (! = needs a decision or action):"] + [
            f"  {'!' if lv.get(a, 'action') == 'action' else '-'} {a}" for a in plan["alerts"]] + [""]
    if plan["orders"].empty:
        lines.append("No orders: the budget is too small for one share of the most underweight holding.")
    else:
        lines.append("Orders:")
        for _, r in plan["orders"].iterrows():
            lines.append(f"  BUY {r['shares']:>7,} {r['symbol']:<8} at about {r['price']:>9,.2f} = Rs {r['amount']:>9,}"
                         f"  (fees ~Rs {r['est_fees']:,})  target {r['target_%']}%, now {r['now_%']}%  {r['name']}"
                         + (f"  [{r['note']}]" if r["note"] else ""))
        lines.append(f"  Left over: Rs {plan['leftover']:,.0f} (carry it to the next buy day)")
    lines += ["", "Target vs holdings (after these orders):"]
    w = plan["weights"]
    for sym, r in w.iterrows():
        lines.append(f"  {sym:<8} target {r['target_%']:5.1f}%  now {r['now_%']:5.1f}%  after {r['after_%']:5.1f}%")
    lines += ["", "Prices are the last close: check the live price and use limit orders. Research, not advice."]
    return "\n".join(lines) + "\n"


def write(plan: dict) -> dict:
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    d = plan["date"]
    txt = config.OUTPUT_DIR / f"buyplan_{d}.txt"
    csv = config.OUTPUT_DIR / f"buyplan_{d}.csv"
    txt.write_text(to_text(plan), encoding="utf-8")
    plan["orders"].to_csv(csv, index=False)
    return {"txt": txt, "csv": csv}


def backtest_decision() -> dict | None:
    p = config.OUTPUT_DIR / "eval" / "dca_decision.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
