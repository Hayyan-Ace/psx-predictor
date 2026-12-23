"""Build the model table: one row per (stock, trading day) with features and label.

Every feature on day t uses only information available at that day's close.
The label looks HORIZON trading days ahead and is NaN where the future is unknown.
"""
import numpy as np
import pandas as pd
import talib

from . import config, db, ingest

# Daily price limit is ~10% (or Rs 1 for cheap stocks); beyond that is a corporate action.
LIMIT_PCT = 0.105
LIMIT_RS = 1.05
FX_PUBLICATION_LAG_DAYS = 7  # the SBP rate series arrives about a week late


def adjust_for_corporate_actions(g: pd.DataFrame) -> pd.DataFrame:
    """Back-adjust OHLC (and volume) for splits/bonus issues, detected as moves beyond the price limit."""
    g = g.sort_values("date").copy()
    prev = g["close"].shift(1)
    ratio = g["close"] / prev
    limit = np.maximum(LIMIT_PCT, LIMIT_RS / prev)
    action = (ratio - 1).abs() > limit
    # factor applied to every day BEFORE an action day
    step = pd.Series(np.where(action, ratio, 1.0), index=g.index)
    factor = step[::-1].cumprod()[::-1].shift(-1, fill_value=1.0)
    for c in ["open", "high", "low", "close"]:
        g[c] = g[c] * factor
    g["volume"] = g["volume"] / factor
    g["corp_action"] = action
    return g


def _stock_features(g: pd.DataFrame) -> pd.DataFrame:
    c, h, l, v = (g[k].to_numpy(float) for k in ["close", "high", "low", "volume"])
    s = pd.Series(c, index=g.index)
    out = pd.DataFrame(index=g.index)
    for n in [1, 5, 10, 20, 60]:
        out[f"ret_{n}"] = s.pct_change(n)
    daily = s.pct_change()
    out["vol_20"] = daily.rolling(20).std()
    out["vol_60"] = daily.rolling(60).std()
    out["rsi_14"] = talib.RSI(c, 14)
    macd, sig, hist = talib.MACD(c)
    out["macd_hist"] = hist / c
    up, mid, lo = talib.BBANDS(c, 20)
    out["bb_pos"] = (c - mid) / (up - lo)
    out["atr_14"] = talib.ATR(h, l, c, 14) / c
    for n in [20, 50, 200]:
        out[f"dist_sma_{n}"] = c / talib.SMA(c, n) - 1
    out["dist_high_250"] = c / s.rolling(250, min_periods=120).max() - 1
    out["dist_low_250"] = c / s.rolling(250, min_periods=120).min() - 1
    vs = pd.Series(v, index=g.index).replace(0, np.nan)
    out["vol_ratio_5_20"] = np.log(vs.rolling(5).mean() / vs.rolling(20).mean())
    out["turnover_20"] = np.log1p((pd.Series(c * v, index=g.index)).rolling(20).mean())
    # labels: from today's close, and from tomorrow's close (what a trader acting on tonight's report gets)
    out["fwd_ret"] = s.shift(-config.HORIZON) / s - 1
    out["fwd_ret_next"] = s.shift(-(config.HORIZON + 1)) / s.shift(-1) - 1
    return out


def _market_features(prices: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for idx in config.MARKET_INDICES:
        g = prices[prices["symbol"] == idx].sort_values("date").set_index("date")
        c = g["close"]
        m = pd.DataFrame(index=g.index)
        p = idx.lower()
        for n in [1, 5, 20, 60]:
            m[f"{p}_ret_{n}"] = c.pct_change(n)
        m[f"{p}_vol_20"] = c.pct_change().rolling(20).std()
        m[f"{p}_dist_sma_50"] = c / c.rolling(50).mean() - 1
        m[f"{p}_dist_sma_200"] = c / c.rolling(200).mean() - 1
        frames.append(m)
    return pd.concat(frames, axis=1)


def _macro_features(dates: pd.Series, con) -> pd.DataFrame:
    d = pd.DataFrame({"date": pd.to_datetime(sorted(dates.unique()))})
    fx = con.execute("SELECT date, usd_pkr FROM fx ORDER BY date").df()
    fx["date"] = pd.to_datetime(fx["date"])
    fx["usd_pkr_ret_20"] = fx["usd_pkr"].pct_change(20)
    fx["usd_pkr_ret_60"] = fx["usd_pkr"].pct_change(60)
    fx["avail"] = fx["date"] + pd.Timedelta(days=FX_PUBLICATION_LAG_DAYS)
    d = pd.merge_asof(d, fx.drop(columns=["date", "usd_pkr"]), left_on="date", right_on="avail").drop(columns="avail")

    pr = ingest.load_policy_rate()
    pr["rate_change"] = pr["policy_rate"].diff().fillna(0)
    pr["change_date"] = pr["effective_date"]
    d = pd.merge_asof(d, pr, left_on="date", right_on="effective_date")
    d["days_since_rate_change"] = (d["date"] - d["change_date"]).dt.days
    return d[["date", "usd_pkr_ret_20", "usd_pkr_ret_60", "policy_rate", "rate_change",
              "days_since_rate_change"]].set_index("date")


def build_base(con=None) -> pd.DataFrame:
    """Features for every stored universe stock (KMI All Share), before choosing the tradable list."""
    own = con is None
    con = con or db.connect(read_only=True)
    try:
        uni = con.execute("SELECT symbol, coalesce(in_kmi30, false) AS in_kmi30 FROM universe").df()
        symbols = uni["symbol"].tolist()
        prices = db.load_prices(con, symbols + config.MARKET_INDICES)
        prices["date"] = pd.to_datetime(prices["date"])
        prices = pd.concat([adjust_for_corporate_actions(g) for _, g in prices.groupby("symbol")])

        stocks = prices[prices["symbol"].isin(symbols)]
        feats = pd.concat([_stock_features(g) for _, g in stocks.groupby("symbol")])
        df = stocks[["symbol", "date", "close", "volume", "corp_action"]].join(feats)
        g = df.groupby("symbol", sort=False)
        # liquidity, from past data only: 60-day median traded value, and days of history so far
        df["traded_value_60"] = (df["close"] * df["volume"]).groupby(df["symbol"]).transform(
            lambda v: v.rolling(60, min_periods=40).median())
        df["history_days"] = g.cumcount() + 1

        # a session missing from an index's history takes the previous session's values (at most 3 days old);
        # otherwise the market filter would silently read "no data" as "above the average"
        market = _market_features(prices)
        market = market.reindex(market.index.union(df["date"].unique())).ffill(limit=3)
        df = df.join(market, on="date")
        df = df.join(_macro_features(df["date"], con), on="date")
    finally:
        if own:
            con.close()
    df = df.merge(uni, on="symbol", how="left")
    # flat or untraded stretches in thin stocks give 0/0 or x/0 in a few ratios (Bollinger position, etc.)
    num = df.select_dtypes("number").columns
    df[num] = df[num].replace([np.inf, -np.inf], np.nan)
    df["rel_ret_5"] = df["ret_5"] - df["kmi30_ret_5"]
    df["rel_ret_20"] = df["ret_20"] - df["kmi30_ret_20"]
    df["dow"] = df["date"].dt.dayofweek
    # a corporate action inside the label window makes the label unreliable
    ca_ahead = df.groupby("symbol")["corp_action"].transform(
        lambda s: s[::-1].rolling(config.HORIZON, min_periods=1).max()[::-1].shift(-1))
    df["label_ok"] = df["fwd_ret"].notna() & ~ca_ahead.fillna(0).astype(bool)
    return df.sort_values(["date", "symbol"]).reset_index(drop=True)


def tradable_mask(df: pd.DataFrame, mode: str = config.TRADABLE_MODE, top_n: int = config.TRADABLE_TOP_N) -> pd.Series:
    """Which rows the model may pick on each date.

    kmi30:  today's KMI-30 members (uses today's list for the past: survivorship bias).
    liquid: the top_n stocks by 60-day median traded value on that date, among stocks with enough history.
    """
    if mode == "kmi30":
        return df["in_kmi30"].fillna(False).astype(bool)
    if mode == "liquid":
        ok = (df["history_days"] >= config.TRADABLE_MIN_HISTORY) & df["traded_value_60"].notna()
        rank = df["traded_value_60"].where(ok).groupby(df["date"]).rank(ascending=False, method="first")
        return (rank <= top_n).fillna(False)
    raise ValueError(mode)


def finalize(base: pd.DataFrame, mode: str = config.TRADABLE_MODE, top_n: int = config.TRADABLE_TOP_N) -> pd.DataFrame:
    """Keep each day's tradable rows; add within-day ranks and the targets.

    target      : 5-day return beats the round-trip cost (absolute; the original question)
    fwd_excess  : 5-day return minus the average of that day's tradable stocks
    target_rel  : fwd_excess > 0 (beats the market)
    """
    df = base[tradable_mask(base, mode, top_n)].copy()
    for col in ["ret_5", "ret_20", "rel_ret_20", "vol_ratio_5_20", "rsi_14"]:
        df[f"rank_{col}"] = df.groupby("date")[col].rank(pct=True)
    mkt = df["fwd_ret"].where(df["label_ok"]).groupby(df["date"]).transform("mean")
    df["fwd_excess"] = (df["fwd_ret"] - mkt).where(df["label_ok"])
    df["target"] = np.where(df["label_ok"], (df["fwd_ret"] > config.ROUND_TRIP_COST).astype(float), np.nan)
    df["target_rel"] = np.where(df["label_ok"], (df["fwd_excess"] > 0).astype(float), np.nan)
    return df.reset_index(drop=True)


def build(con=None, mode: str = config.TRADABLE_MODE, top_n: int = config.TRADABLE_TOP_N) -> pd.DataFrame:
    return finalize(build_base(con), mode, top_n)


NON_FEATURES = {"symbol", "date", "close", "volume", "corp_action", "fwd_ret", "target", "target_rel",
                "fwd_excess", "label_ok", "in_kmi30", "history_days", "traded_value_60"}


def feature_columns(df: pd.DataFrame) -> list[str]:
    # anything about the future (fwd_*, target*) can never be a feature, whatever else is added to the table
    return [c for c in df.columns if c not in NON_FEATURES and not c.startswith(("fwd_", "target", "p_"))]
