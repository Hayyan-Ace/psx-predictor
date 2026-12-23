"""Models, walk-forward evaluation and a simple after-cost backtest."""
import json
import logging
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRanker

from . import config
from .features import feature_columns

log = logging.getLogger(__name__)

MODEL_PATH = config.DATA_DIR / "model.joblib"
TOP_K = config.PORTFOLIO_TOP_K   # stocks bought per rebalance
CALIBRATION_PATH = config.DATA_DIR / "calibration.json"
FIRST_TEST_YEAR = 2020    # earlier years are training-only (needs ~3y history)
MIN_TRAIN_DATE = "2017-12-01"  # skip the first year: 200/250-day features still warming up


# Phase 8 model specs: name -> (model kind, target column)
#   xgb      the original: will the 5-day return beat the round-trip cost?
#   xgb_rel  will the stock beat the average tradable stock over 5 days?
#   rank     order the day's stocks by 5-day excess return (pairwise ranking)
SPECS = {"logreg": ("logreg", "target"), "xgb": ("xgb", "target"), "xgb_rel": ("xgb", "target_rel"),
         "rank": ("rank", "fwd_excess")}
CASH_SPREAD = 0.01        # cash in an Islamic money-market fund: assume policy rate minus 1 point a year


def make_model(kind: str):
    if kind == "logreg":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=0.1, max_iter=2000))
    if kind == "xgb":
        return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8,
                             colsample_bytree=0.7, min_child_weight=50, reg_lambda=5.0,
                             eval_metric="logloss", n_jobs=-1, random_state=42)
    if kind == "rank":
        return XGBRanker(objective="rank:pairwise", n_estimators=300, max_depth=3, learning_rate=0.03,
                         subsample=0.8, colsample_bytree=0.7, min_child_weight=50, reg_lambda=5.0,
                         n_jobs=-1, random_state=42)
    raise ValueError(kind)


def fit_spec(name: str, train: pd.DataFrame, cols: list[str]):
    kind, target = SPECS[name]
    train = train.dropna(subset=[target])
    if kind == "rank":
        # relevance = quintile of the 5-day excess return within its day
        rel = train.groupby("date")[target].rank(pct=True).mul(5).clip(upper=4.999).astype(int)
        qid = train["date"].factorize()[0]          # rows are sorted by date
        return make_model(kind).fit(train[cols], rel, qid=qid)
    return make_model(kind).fit(train[cols], train[target].astype(int))


def score(model, X: pd.DataFrame) -> np.ndarray:
    return model.predict(X) if isinstance(model, XGBRanker) else model.predict_proba(X)[:, 1]


def _train_rows(df: pd.DataFrame, before: pd.Timestamp) -> pd.DataFrame:
    """Labelled rows whose label window closes before `before` (no overlap with the test period)."""
    dates = np.sort(df["date"].unique())
    cut_idx = np.searchsorted(dates, before) - config.HORIZON
    if cut_idx <= 0:
        return df.iloc[0:0]
    cutoff = dates[cut_idx]
    m = (df["date"] >= MIN_TRAIN_DATE) & (df["date"] < cutoff) & df["fwd_ret"].notna()
    return df[m]


def walk_forward(df: pd.DataFrame, kinds=("logreg", "xgb")) -> pd.DataFrame:
    """Train on everything before each year, predict that year. Returns out-of-sample predictions."""
    cols = feature_columns(df)
    years = sorted(y for y in df["date"].dt.year.unique() if y >= FIRST_TEST_YEAR)
    out = []
    for y in years:
        start = pd.Timestamp(y, 1, 1)
        train = _train_rows(df, start)
        test = df[(df["date"].dt.year == y)].copy()
        for kind in kinds:
            test[f"p_{kind}"] = score(fit_spec(kind, train, cols), test[cols])
        log.info("year %d: train %d rows, test %d rows", y, len(train), len(test))
        out.append(test)
    return pd.concat(out)


@dataclass
class BacktestResult:
    equity: pd.DataFrame
    stats: pd.DataFrame
    yearly: pd.DataFrame


def backtest(preds: pd.DataFrame, score_cols: list[str], top_k: int = TOP_K,
             index_close: pd.Series | None = None, weighting: str = "equal",
             regime_cash: float = config.REGIME_CASH, lag: int = config.EXECUTION_LAG_DAYS,
             offset: int = 0) -> BacktestResult:
    """Every HORIZON days hold the top_k stocks by score.

    weighting   : "equal" or "invvol" (weights proportional to 1 / 60-day volatility)
    regime_cash : share held in cash when KMI-30 is below its 200-day average (0 = filter off);
                  cash earns the policy rate minus CASH_SPREAD.
    lag         : 0 = trade at the signal day's close; 1 = at the next day's close (realistic for an evening report)
    offset      : first signal day (0 to HORIZON - 1). Results move a lot with it: see `start_day_range`.
    Costs: ROUND_TRIP_COST on the one-way turnover at each rebalance, measured from the weights the last
    holdings have drifted to.
    Benchmarks: KMI-30 index buy-and-hold and equal weight of all tradable stocks (no costs).

    Picks are made from every tradable stock, with no peeking at which ones have a usable future price. A stock
    that stops trading before the period ends counts as unchanged. The equity curve is dated by the day each
    period ends and starts at 1 on the first purchase, so the worst drawdown includes a loss at the start.
    `sharpe` is measured over the return on cash (policy rate minus CASH_SPREAD), which is large in Pakistan;
    `return_risk` is the same ratio without subtracting it (what the Phase 8 comparison used).
    """
    ret = "fwd_ret_next" if lag else "fwd_ret"
    by_date = dict(tuple(preds.groupby("date")))
    days = sorted(by_date)
    last = len(days) - config.HORIZON - lag      # signal days before this have a complete holding period
    entry = {d: days[i + lag] for i, d in enumerate(days[:last])}
    exits = {d: days[i + lag + config.HORIZON] for i, d in enumerate(days[:last])}
    dates = days[offset:last:config.HORIZON]
    held = {c: pd.Series(dtype=float) for c in score_cols}
    rows, cash_rets = [], []
    for d in dates:
        day = by_date[d].assign(**{ret: by_date[d][ret].fillna(0.0)})
        r = {"date": d, "equal_weight_hold": day[ret].mean()}
        invest = 1.0 - (regime_cash if day["kmi30_dist_sma_200"].iloc[0] < 0 else 0.0)
        cash_ret = (day["policy_rate"].iloc[0] / 100 - CASH_SPREAD) * config.HORIZON / 250
        cash_rets.append(cash_ret)
        for c in score_cols:
            picks = day.nlargest(top_k, c).set_index("symbol")
            if weighting == "invvol":
                iv = 1 / picks["vol_60"].clip(lower=1e-3).fillna(picks["vol_60"].median())
                w = iv / iv.sum()
            else:
                w = pd.Series(1 / len(picks), index=picks.index)
            w = w * invest
            turnover = w.sub(held[c], fill_value=0).abs().sum() / 2
            gross = (w * picks[ret]).sum() + (1 - invest) * cash_ret
            held[c] = w * (1 + picks[ret]) / (1 + gross)
            r[c] = gross - turnover * config.ROUND_TRIP_COST
        rows.append(r)
    per = pd.DataFrame(rows).set_index("date")
    cash = pd.Series(cash_rets, index=per.index)
    if index_close is not None:
        ic = index_close.reindex(np.sort(preds["date"].unique())).ffill()
        fwd = ic.shift(-(config.HORIZON + lag)) / ic.shift(-lag) - 1
        per["kmi30_hold"] = fwd.reindex(per.index)
        per = per.dropna()
    cash = cash.reindex(per.index)
    first = entry[per.index[0]]
    per.index = cash.index = pd.DatetimeIndex([exits[d] for d in per.index], name="date")
    equity = pd.concat([pd.DataFrame(1.0, index=pd.DatetimeIndex([first], name="date"), columns=per.columns),
                        (1 + per).cumprod()])
    excess = per.sub(cash, axis=0)
    periods_per_year = 250 / config.HORIZON
    stats = pd.DataFrame({
        "total_return": equity.iloc[-1] - 1,
        "annual_return": equity.iloc[-1] ** (periods_per_year / len(per)) - 1,
        "sharpe": excess.mean() / excess.std() * np.sqrt(periods_per_year),
        "return_risk": per.mean() / per.std() * np.sqrt(periods_per_year),
        "max_drawdown": (equity / equity.cummax() - 1).min(),
        "hit_rate": (per > 0).mean(),
    })
    yearly = (1 + per).groupby(per.index.year).prod() - 1
    return BacktestResult(equity, stats, yearly)


def start_day_range(preds: pd.DataFrame, score_cols: list[str], index_close: pd.Series | None = None) -> pd.DataFrame:
    """The same backtest started on each of the HORIZON possible days. The start day is arbitrary, so the spread
    shows how much of a headline return is luck. One row per strategy: median, lowest and highest."""
    runs = [backtest(preds, score_cols, index_close=index_close, offset=k).stats for k in range(config.HORIZON)]
    out = {}
    for m in ["annual_return", "sharpe", "max_drawdown"]:
        t = pd.concat([r[m] for r in runs], axis=1)
        out |= {f"{m}_median": t.median(axis=1), f"{m}_low": t.min(axis=1), f"{m}_high": t.max(axis=1)}
    return pd.DataFrame(out)


def rank_ic(preds: pd.DataFrame, col: str) -> pd.Series:
    """Per day: Spearman correlation between the score and the realised 5-day return."""
    p = preds.dropna(subset=["fwd_ret", col])
    a = p.groupby("date")[col].rank()
    b = p.groupby("date")["fwd_ret"].rank()
    tmp = pd.DataFrame({"date": p["date"], "a": a, "b": b})
    return tmp.groupby("date").apply(lambda g: g["a"].corr(g["b"]), include_groups=False).dropna()


def fit_calibration(preds: pd.DataFrame, col: str) -> dict:
    """Map a score's percentile within its day to the chance of beating the market, from out-of-sample rows."""
    p = preds.dropna(subset=[col, "target_rel"])
    pct = p.groupby("date")[col].rank(pct=True).to_numpy().reshape(-1, 1)
    lr = LogisticRegression().fit(pct, p["target_rel"].astype(int))
    cal = {"a": float(lr.intercept_[0]), "b": float(lr.coef_[0][0]), "score": col, "rows": int(len(p)),
           # share of stocks that beat the average in a typical 5 days: the "no edge" level
           # (below 50% because a few big winners pull the average above the typical stock)
           "base_rate": float(p["target_rel"].mean())}
    config.DATA_DIR.mkdir(exist_ok=True)
    CALIBRATION_PATH.write_text(json.dumps(cal, indent=2), encoding="utf-8")
    return cal


def calibrated(pct: np.ndarray | pd.Series) -> np.ndarray:
    """Chance to beat the market for a within-day score percentile (falls back to the percentile itself)."""
    pct = np.asarray(pct, dtype=float)
    if not CALIBRATION_PATH.exists():
        log.warning("No calibration yet (run `main.py evaluate`); showing the score percentile instead")
        return pct
    cal = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
    return 1 / (1 + np.exp(-(cal["a"] + cal["b"] * pct)))


def base_rate() -> float:
    """Chance a randomly picked stock beats the average (the no-edge level for prob_up)."""
    if CALIBRATION_PATH.exists():
        return json.loads(CALIBRATION_PATH.read_text(encoding="utf-8")).get("base_rate", 0.5)
    return 0.5


EVAL_KINDS = ("xgb", "xgb_rel", "rank")


def evaluate(df: pd.DataFrame, index_close: pd.Series | None = None) -> dict:
    preds = walk_forward(df, kinds=EVAL_KINDS)
    preds["p_momentum"] = preds["ret_20"]
    cols = [f"p_{k}" for k in EVAL_KINDS] + ["p_momentum"]
    ics = {c: rank_ic(preds, c) for c in cols}
    metrics = []
    for y, g in preds.groupby(preds["date"].dt.year):
        row = {"year": y}
        for c in cols:
            row[f"ic_{c[2:]}"] = ics[c][ics[c].index.year == y].mean()
        for k in EVAL_KINDS:
            target = SPECS[k][1]
            if target != "fwd_excess":
                lab = g.dropna(subset=[target])
                row[f"auc_{k}"] = roc_auc_score(lab[target], lab[f"p_{k}"])
        metrics.append(row)
    metrics = pd.DataFrame(metrics).set_index("year")
    overall = {c[2:]: float(v.mean()) for c, v in ics.items()}
    bt = backtest(preds, cols, index_close=index_close)
    ranges = start_day_range(preds, cols, index_close)
    main = f"p_{config.MODEL_KIND}"
    cal = fit_calibration(preds, main)
    preds["p_model"] = calibrated(preds.groupby("date")[main].rank(pct=True))
    return {"preds": preds, "by_year": metrics, "overall_ic": overall, "backtest": bt,
            "start_days": ranges, "calibration": cal}


def train_final(df: pd.DataFrame, kind: str = config.MODEL_KIND):
    cols = feature_columns(df)
    train = _train_rows(df, df["date"].max() + pd.Timedelta(days=1))
    model = fit_spec(kind, train, cols)
    config.DATA_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": cols, "kind": kind,
                 "trained_through": str(train["date"].max().date())}, MODEL_PATH)
    log.info("Trained %s on %d rows through %s", kind, len(train), train["date"].max().date())
    return model
