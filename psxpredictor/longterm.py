"""Long-term stock list (Phase 9).

Price part (testable over 2016-2026, point in time):
  - pool: the LONGTERM_POOL most traded KMI All Share stocks (60-day median traded value) with a year of history
  - score: average of two within-pool percentiles: 12-month momentum skipping the last month, and low
    1-year volatility
  - pick: best scores, at most `max_per_sector` names from one sector

Fundamentals (Phase 9b), today's list only (PSX shows only the latest 4 years, so they can't be backtested yet):
  - must pass: profitable in each of the last 4 years (at least 2 years of figures) and a positive P/E
  - score: average of four percentiles among the stocks that pass: momentum, low volatility,
    earnings yield (1 / P/E) and dividend yield
If fewer than FUND_MIN_COVERAGE of the pool has figures (e.g. the download failed), the list falls back to
the price score alone and says so.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config, db, features


FUND_MIN_COVERAGE = 0.6


@dataclass
class Panel:
    close: pd.DataFrame        # adjusted close, dates x symbols (stocks, ETFs, KMI30)
    traded: pd.DataFrame       # 60-day median traded value (stocks)
    sector: pd.Series          # symbol -> sector
    stocks: list[str]          # KMI All Share members (today's list)


def load_panel(con=None) -> Panel:
    own = con is None
    con = con or db.connect(read_only=True)
    try:
        uni = con.execute("SELECT symbol, sector FROM universe").df()
        stocks = uni["symbol"].tolist()
        prices = db.load_prices(con, stocks + config.SHARIA_ETFS + ["KMI30"])
    finally:
        if own:
            con.close()
    prices["date"] = pd.to_datetime(prices["date"])
    prices = pd.concat([features.adjust_for_corporate_actions(g) for _, g in prices.groupby("symbol")])
    close = prices.pivot(index="date", columns="symbol", values="close").sort_index()
    value = prices.assign(v=prices["close"] * prices["volume"]).pivot(index="date", columns="symbol", values="v")
    value = value.reindex(close.index)
    have = [s for s in stocks if s in value.columns]
    etfs = [s for s in config.SHARIA_ETFS if s in value.columns]
    traded = value[have + etfs].rolling(60, min_periods=40).median()
    return Panel(close=close, traded=traded, sector=uni.set_index("symbol")["sector"].fillna("Other"),
                 stocks=have)


def scores_on(panel: Panel, day: pd.Timestamp, pool: int = config.LONGTERM_POOL) -> pd.DataFrame:
    """Score the pool using data up to and including `day` only."""
    close = panel.close.loc[:day, panel.stocks]
    if len(close) < config.LONGTERM_MOM_DAYS + 1:
        return pd.DataFrame(columns=["symbol", "score"])
    hist = close.notna().sum()
    tv = panel.traded.loc[:day].iloc[-1]
    ok = (hist >= config.LONGTERM_MOM_DAYS) & tv.notna() & close.iloc[-1].notna()
    members = tv[ok].sort_values(ascending=False).head(pool).index
    c = close[members].ffill()
    mom = c.iloc[-1 - config.LONGTERM_SKIP_DAYS] / c.iloc[-1 - config.LONGTERM_MOM_DAYS] - 1
    vol = c.pct_change(fill_method=None).iloc[-config.LONGTERM_VOL_DAYS:].std() * np.sqrt(248)
    out = pd.DataFrame({"momentum_12_1": mom, "volatility_1y": vol, "traded_value_60": tv[members]})
    out = out.replace([np.inf, -np.inf], np.nan).dropna()
    out["score"] = (out["momentum_12_1"].rank(pct=True) + (-out["volatility_1y"]).rank(pct=True)) / 2
    out["sector"] = panel.sector.reindex(out.index).fillna("Other")
    return out.sort_values("score", ascending=False).rename_axis("symbol").reset_index()


def pick(scored: pd.DataFrame, n: int, max_per_sector: int, exclude: set[str] = frozenset(),
         taken: dict[str, int] | None = None) -> list[str]:
    """The n best-scored names within the sector limit. taken: names per sector already chosen (pinned stocks)."""
    chosen, per = [], dict(taken or {})
    if n <= 0:
        return chosen
    for _, r in scored.iterrows():
        if r["symbol"] in exclude:
            continue
        if per.get(r["sector"], 0) >= max_per_sector:
            continue
        chosen.append(r["symbol"])
        per[r["sector"]] = per.get(r["sector"], 0) + 1
        if len(chosen) == n:
            break
    return chosen


def max_per_sector(n: int, max_sector_weight: float) -> int:
    """Equal-weight names allowed per sector under a sector weight limit (at least 1)."""
    return max(1, int(np.floor(max_sector_weight * n + 1e-9)))


def current_list(panel: Panel, n: int, max_sector_weight: float, exclude: set[str] = frozenset(),
                 fund: pd.DataFrame | None = None, pinned: list[str] = ()) -> pd.DataFrame:
    """Today's scored pool with a `selected` flag and a `basis` column saying how it was scored.
    Pinned stocks are always selected; they use up places in the list and in their sector."""
    day = panel.close.index[-1]
    sc = scores_on(panel, day)
    sc["basis"] = "price only"
    exclude = set(exclude)
    dropped = frozenset(exclude)      # the caller's exclusions, which beat a pin; failing the check doesn't
    if fund is not None and not fund.empty:
        f = fund.set_index("symbol")[["pe", "earnings_yield", "dividend_yield", "profit_years", "check"]]
        sc = sc.join(f, on="symbol")
        sc["check"] = sc["check"].fillna("no data")
        if (sc["check"] != "no data").mean() >= FUND_MIN_COVERAGE:
            ok = sc["check"] == "pass"
            pct = lambda s: s.where(ok).rank(pct=True)
            sc["score"] = (pct(sc["momentum_12_1"]) + pct(-sc["volatility_1y"])
                           + pct(sc["earnings_yield"]) + pct(sc["dividend_yield"].fillna(0))) / 4
            sc["basis"] = "price + fundamentals"
            exclude |= set(sc.loc[~ok, "symbol"])
        else:
            sc["basis"] = "price only (too few company figures)"
    sc = sc.sort_values("score", ascending=False, na_position="last").reset_index(drop=True)
    pinned = [x for x in dict.fromkeys(pinned) if x not in dropped]
    taken = panel.sector.reindex(pinned).fillna("Other").value_counts().to_dict()
    keep = pick(sc, n - len(pinned), max_per_sector(n, max_sector_weight), exclude | set(pinned), taken)
    sc["selected"] = sc["symbol"].isin(keep + pinned)
    return sc
