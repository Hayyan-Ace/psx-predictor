"""Phase 9 backtest of the real routine: a fixed budget on 4 buy days a month, never selling.

Options (fixed before results were seen; see the Phase 9 requirements doc):
  A  index core      KMI-30 minus ETF_FEE_ESTIMATE a year, standing in for a Sharia ETF
  B  broad stocks    equal weight across the 30 most traded Sharia stocks, reviewed quarterly
  C  long-term list  12 stocks on momentum + low volatility (longterm.py), reviewed quarterly
  D  core + list     40% A, 60% C
  E  D + tie-break   D, with the 5-day model choosing between roughly equal gaps (out-of-sample scores only)

Each buy day the budget goes to the largest gaps between target and current weights (at most ORDERS
orders). Stocks that leave a list are kept but no longer bought. Prices exclude cash dividends for every
option, and the stock list is today's KMI All Share members (survivorship bias, as in Phase 8).
    python -m psxpredictor.dca
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from . import config, longterm

log = logging.getLogger(__name__)

INDEX = "INDEX"          # synthetic instrument: KMI-30 with the ETF fee drag
BUY_DAYS = (1, 8, 15, 22)
START, END = "2018-01-01", "2026-12-31"
OUT_DIR = config.OUTPUT_DIR / "eval"


@dataclass
class Fees:
    commission_rate: float = 0.0015
    commission_min: float = 50.0
    other_rate: float = 0.0025      # taxes, CDC, exchange and SECP charges (approximate)

    def cost(self, amount: float) -> float:
        return max(self.commission_rate * amount, self.commission_min) + self.other_rate * amount


@dataclass
class Settings:
    budget: float = 50_000
    orders: int = 2
    min_order: float = 20_000      # fewer orders if the budget can't fill this many of this size
    core_share: float = 0.40
    n_stocks: int = 12
    max_sector_weight: float = 0.25
    fees: Fees = field(default_factory=Fees)


def buy_dates(index: pd.DatetimeIndex, start=START, end=END) -> list[pd.Timestamp]:
    idx = index[(index >= start) & (index <= end)]
    out = []
    for m in pd.period_range(start, min(pd.Timestamp(end), idx[-1]), freq="M"):
        for d in BUY_DAYS:
            day = pd.Timestamp(m.year, m.month, d)
            later = idx[idx >= day]
            if len(later) and later[0].month == m.month and later[0] not in out:
                out.append(later[0])
    return out


def index_series(panel: longterm.Panel) -> pd.Series:
    k = panel.close["KMI30"].ffill()
    years = (k.index - k.index[0]).days / 365.25
    return k * np.exp(-config.ETF_FEE_ESTIMATE * years)


def choose(gaps: pd.Series, orders: int, prefer: pd.Series | None = None) -> list[str]:
    """Names to buy: the largest positive gaps. With `prefer` (a score per symbol), stocks whose gap is
    within 80% of the largest stock gap are taken in order of that score instead."""
    g = gaps[gaps > 0].sort_values(ascending=False)
    order = list(g.index)
    if prefer is not None:
        stock = g.drop(INDEX, errors="ignore")
        if len(stock) >= 2:
            close = list(stock[stock >= 0.8 * stock.max()].index)
            ranked = sorted(close, key=lambda x: -prefer.get(x, -1.0))
            it = iter(ranked)
            order = [next(it) if x in close else x for x in order]
    return order[:orders]


def allocate(budget: float, gaps: pd.Series, names: list[str], min_order: float = 0.0) -> pd.Series:
    """Split the budget over the chosen names in proportion to their gaps (in rupees). Orders smaller than
    min_order are dropped (smallest first) and their money goes to the rest: a tiny order mostly pays the
    broker's minimum fee."""
    names = list(names)
    while names:
        g = gaps.reindex(names).clip(lower=0)
        amounts = budget * g / g.sum()
        if len(names) == 1 or amounts.min() >= min_order:
            return amounts
        names.remove(amounts.idxmin())
    return pd.Series(dtype=float)


class Strategy:
    def __init__(self, name: str, panel: longterm.Panel, s: Settings, oos: pd.DataFrame | None = None):
        self.name, self.panel, self.s, self.oos = name, panel, s, oos
        self.targets: dict[str, float] = {}

    def review(self, day: pd.Timestamp) -> None:
        prev = self.panel.close.index[self.panel.close.index < day][-1]   # data up to the day before
        s = self.s
        if self.name == "A":
            self.targets = {INDEX: 1.0}
            return
        if self.name == "B":
            tv = self.panel.traded.loc[prev].dropna().sort_values(ascending=False)
            hist = self.panel.close.loc[:prev, tv.index].notna().sum()
            top = [x for x in tv.index if hist[x] >= config.TRADABLE_MIN_HISTORY][:30]
            self.targets = {x: 1 / len(top) for x in top}
            return
        sc = longterm.scores_on(self.panel, prev)
        names = longterm.pick(sc, s.n_stocks, longterm.max_per_sector(s.n_stocks, s.max_sector_weight))
        if self.name == "C":
            self.targets = {x: 1 / len(names) for x in names}
        else:  # D, E
            self.targets = {INDEX: s.core_share} | {x: (1 - s.core_share) / len(names) for x in names}

    def preference(self, day: pd.Timestamp) -> pd.Series | None:
        """E only: the 5-day model's latest out-of-sample score before `day`."""
        if self.name != "E" or self.oos is None:
            return None
        past = self.oos[self.oos["date"] < day]
        if past.empty:
            return None
        return past[past["date"] == past["date"].max()].set_index("symbol")["p_model"]


def simulate(name: str, panel: longterm.Panel, s: Settings, start=START, end=END,
             oos: pd.DataFrame | None = None) -> dict:
    prices = panel.close.copy()
    prices[INDEX] = index_series(panel)
    prices = prices.ffill()
    days = buy_dates(prices.index, start, end)
    strat = Strategy(name, panel, s, oos)
    shares: dict[str, float] = {}
    flows, share_rows = [], {}
    n_orders, fees_paid, reviewed = 0, 0.0, None
    for day in days:
        q = (day.year, (day.month - 1) // 3)
        if q != reviewed:
            strat.review(day)
            reviewed = q
        px = prices.loc[day]
        held = pd.Series(shares, dtype=float)
        value = (held * px.reindex(held.index)).fillna(0.0)
        total = value.sum() + s.budget
        tgt = pd.Series(strat.targets, dtype=float)
        tgt = tgt[px.reindex(tgt.index).notna()]
        if tgt.empty:
            continue
        tgt = tgt / tgt.sum()
        gaps = tgt * total - value.reindex(tgt.index).fillna(0.0)
        orders = int(min(s.orders, max(1, s.budget // s.min_order)))
        amounts = allocate(s.budget, gaps, choose(gaps, orders, strat.preference(day)), s.min_order)
        for sym, amt in amounts.items():
            fee = s.fees.cost(amt)
            shares[sym] = shares.get(sym, 0.0) + (amt - fee) / px[sym]
            n_orders += 1
            fees_paid += fee
        flows.append((day, s.budget))
        share_rows[day] = dict(shares)
    hold = pd.DataFrame.from_dict(share_rows, orient="index").sort_index()
    span = prices.loc[hold.index[0]:min(pd.Timestamp(end), prices.index[-1])]
    hold = hold.reindex(span.index).ffill().fillna(0.0)
    value = (hold * span[hold.columns]).sum(axis=1)
    flow = pd.Series(dict(flows)).reindex(span.index).fillna(0.0)
    twr = ((value - flow) / value.shift(1)).fillna(1.0)
    twr.iloc[0] = 1.0
    curve = twr.cumprod()
    invested = flow.sum()
    return {
        "option": name, "start": span.index[0].date(), "end": span.index[-1].date(),
        "xirr": xirr(flows, span.index[-1], value.iloc[-1]),
        "value_per_rupee": value.iloc[-1] / invested,
        "worst_drop": (curve / curve.cummax() - 1).min(),
        "orders": n_orders, "fees_pct": fees_paid / invested,
        "invested": invested, "final_value": value.iloc[-1],
        "value_curve": value, "invested_curve": flow.cumsum(),
    }


def xirr(flows: list[tuple[pd.Timestamp, float]], end: pd.Timestamp, final_value: float) -> float:
    t0 = flows[0][0]
    times = np.array([(d - t0).days / 365.25 for d, _ in flows])
    amts = np.array([a for _, a in flows])
    T = (end - t0).days / 365.25

    def npv(r):
        return final_value / (1 + r) ** T - (amts / (1 + r) ** times).sum()
    try:
        return brentq(npv, -0.99, 5.0)
    except ValueError:
        return float("nan")


def load_oos() -> pd.DataFrame | None:
    p = OUT_DIR / "oos_predictions.parquet"
    if not p.exists():
        return None
    o = pd.read_parquet(p, columns=["date", "symbol", "p_model"])
    o["date"] = pd.to_datetime(o["date"])
    return o


def run(s: Settings | None = None) -> dict:
    s = s or Settings()
    panel = longterm.load_panel()
    oos = load_oos()
    options = ["A", "B", "C", "D", "E"]
    full = {o: simulate(o, panel, s, oos=oos) for o in options}
    windows = []
    for y in range(2018, 2025):
        for o in options:
            r = simulate(o, panel, s, f"{y}-01-01", f"{y + 2}-12-31", oos=oos)
            windows.append({"window": f"{y}-{y + 2}", "option": o, "xirr": r["xirr"]})
    win = pd.DataFrame(windows).pivot(index="window", columns="option", values="xirr")
    cols = ["start", "end", "xirr", "value_per_rupee", "worst_drop", "orders", "fees_pct", "invested", "final_value"]
    summary = pd.DataFrame([{k: r[k] for k in cols} for r in full.values()], index=options)

    a = summary.loc["A"]
    checks = {}
    for o in ["C", "D"]:
        r = summary.loc[o]
        checks[o] = {
            "xirr_beats_A_by_2pts": bool(r["xirr"] - a["xirr"] >= 0.02),
            "beats_A_in_most_windows": bool((win[o] > win["A"]).sum() > len(win) / 2),
            "worst_drop_within_5pts": bool(r["worst_drop"] >= a["worst_drop"] - 0.05),
        }
        checks[o]["pass"] = all(checks[o].values())
    d, e = summary.loc["D"], summary.loc["E"]
    checks["E"] = {"xirr_beats_D_by_half_pt": bool(e["xirr"] - d["xirr"] >= 0.005),
                   "worst_drop_no_worse": bool(e["worst_drop"] >= d["worst_drop"])}
    checks["E"]["pass"] = all(checks["E"].values())
    passed = [o for o in ["D", "C"] if checks[o]["pass"]]
    if passed:
        default = max(passed, key=lambda o: summary.loc[o, "xirr"])
    else:
        default = "A"
    decision = {"default": default, "tie_break": bool(checks["E"]["pass"] and default == "D"), "checks": checks}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT_DIR / "dca_summary.csv")
    win.to_csv(OUT_DIR / "dca_windows.csv")
    curves = pd.DataFrame({o: r["value_curve"] for o, r in full.items()})
    curves["invested"] = full["A"]["invested_curve"]
    curves.to_csv(OUT_DIR / "dca_curves.csv")
    (OUT_DIR / "dca_decision.json").write_text(json.dumps(
        {"settings": {"budget": s.budget, "orders": s.orders, "core_share": s.core_share, "n_stocks": s.n_stocks,
                      "max_sector_weight": s.max_sector_weight, "fees": vars(s.fees)}} | decision, indent=2, default=str), encoding="utf-8")
    return {"summary": summary, "windows": win, "decision": decision}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    pd.set_option("display.width", 200)
    r = run()
    print(r["summary"].round(4).to_string())
    print()
    print(r["windows"].round(4).to_string())
    print()
    print(json.dumps(r["decision"], indent=2))
