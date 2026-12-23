"""Score the latest day and write CSV / Excel / text outputs, plus a prediction log."""
import json
import logging
from datetime import datetime

import joblib
import pandas as pd

from . import config, db, features, ingest, llm, model, news

log = logging.getLogger(__name__)

LOG_SCHEMA = """
CREATE TABLE IF NOT EXISTS prediction_log (
    date DATE, symbol VARCHAR, prob_up DOUBLE, rank INTEGER, model VARCHAR,
    horizon INTEGER, trained_through DATE, created_at TIMESTAMP,
    PRIMARY KEY (date, symbol));
"""

SHOW_COLS = {
    "ret_5": "5d %", "ret_20": "20d %", "rsi_14": "RSI14",
    "dist_sma_50": "vs SMA50 %", "vol_ratio_5_20": "vol ratio",
}


def cash_share(day: pd.DataFrame) -> float:
    """Market filter: part of the portfolio held in cash while KMI-30 is below its 200-day average."""
    return config.REGIME_CASH if day["kmi30_dist_sma_200"].iloc[0] < 0 else 0.0


def predict_latest(df: pd.DataFrame) -> pd.DataFrame:
    """Score the latest day's tradable stocks.

    prob_up keeps its old column name but now means: chance to beat the average tradable stock over
    HORIZON days (the model's score percentile, calibrated on the walk-forward test).
    """
    bundle = joblib.load(model.MODEL_PATH)
    last = df["date"].max()
    day = df[df["date"] == last].copy()
    day["score"] = model.score(bundle["model"], day[bundle["features"]])
    day["prob_up"] = model.calibrated(day["score"].rank(pct=True)).astype(float)
    day = day.sort_values("score", ascending=False)
    day["rank"] = range(1, len(day) + 1)
    cash = cash_share(day)
    day["weight"] = [(1 - cash) / model.TOP_K if r <= model.TOP_K else 0.0 for r in day["rank"]]
    day["cash_share"] = cash
    day["model"] = bundle["kind"]
    day["trained_through"] = pd.Timestamp(bundle["trained_through"])
    return day


def _log_predictions(con, day: pd.DataFrame) -> None:
    con.execute(LOG_SCHEMA)
    rows = day[["date", "symbol", "prob_up", "rank", "model", "trained_through"]].copy()
    rows["horizon"] = config.HORIZON
    rows["created_at"] = datetime.now()
    # a re-run replaces the whole day: a stock that left the tradable list must not keep its old rank
    con.execute("DELETE FROM prediction_log WHERE date = ?", [rows["date"].iloc[0].date()])
    db.upsert(con, "prediction_log", rows, ["date", "symbol"])


def track_record(con, df: pd.DataFrame) -> pd.DataFrame:
    """Logged predictions joined with what actually happened (once HORIZON days have passed)."""
    con.execute(LOG_SCHEMA)
    logp = con.execute("SELECT * FROM prediction_log ORDER BY date DESC, rank").df()
    if logp.empty:
        return logp
    logp["date"] = pd.to_datetime(logp["date"])
    out = logp.merge(df[["date", "symbol", "fwd_ret", "fwd_excess"]], on=["date", "symbol"], how="left")
    out["beat_market"] = (out["fwd_excess"] > 0).where(out["fwd_excess"].notna())
    return out


def _news_label(n, score) -> str:
    if not n or pd.isna(score):
        return ""
    word = "positive" if score > 0.15 else "negative" if score < -0.15 else "mixed"
    return f"{word} ({int(n)})"


def _table(day: pd.DataFrame, names: dict, scores: pd.DataFrame | None = None) -> pd.DataFrame:
    t = pd.DataFrame({
        "rank": day["rank"],
        "symbol": day["symbol"],
        "name": day["symbol"].map(names),
        "close": day["close"].round(2),
        "beat_mkt_%": (day["prob_up"] * 100).round(1),
        "signal": ["PICK" if r <= model.TOP_K else "" for r in day["rank"]],
        "weight_%": (day["weight"] * 100).round(1),
    })
    for c, label in SHOW_COLS.items():
        v = day[c] * (100 if c.startswith(("ret", "dist")) else 1)
        t[label] = v.round(2)
    if scores is not None and not scores.empty:
        sc = scores.set_index("symbol")
        t[f"news {config.NEWS_LOOKBACK_DAYS}d"] = [_news_label(sc["news_n"].get(s), sc["news_score"].get(s))
                                                for s in t["symbol"]]
    return t


def write_outputs(con, day: pd.DataFrame, df: pd.DataFrame, outlook: str | None = None,
                  focus: list[str] | None = None) -> dict:
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    names = dict(con.execute("SELECT symbol, name FROM universe").fetchall())
    d = day["date"].iloc[0].date()
    scores = news.stock_news_scores(con)
    table = _table(day, names, scores)
    headlines = news.recent_headlines(con, days=2)
    if headlines["relevant"].notna().any():  # tagged: keep what Claude marked relevant, plus anything not yet tagged
        headlines = headlines[headlines["relevant"].isna() | headlines["relevant"].fillna(False).astype(bool)]

    csv_path = config.OUTPUT_DIR / f"predictions_{d}.csv"
    table.to_csv(csv_path, index=False)

    _log_predictions(con, day)
    tr = track_record(con, df)
    hist = tr.assign(name=tr["symbol"].map(names), prob_up=(tr["prob_up"] * 100).round(1),
                     fwd_ret=(tr["fwd_ret"] * 100).round(2), fwd_excess=(tr["fwd_excess"] * 100).round(2))
    hist = hist[["date", "rank", "symbol", "name", "prob_up", "fwd_ret", "fwd_excess", "beat_market", "model",
                 "trained_through"]]
    hist = hist.rename(columns={"prob_up": "beat_mkt_%", "fwd_ret": f"actual_{config.HORIZON}d_%",
                                "fwd_excess": f"vs_market_{config.HORIZON}d_%"})

    xlsx_path = config.OUTPUT_DIR / "predictions.xlsx"
    with pd.ExcelWriter(xlsx_path) as xw:
        table.to_excel(xw, sheet_name="Latest", index=False)
        hist.to_excel(xw, sheet_name="History", index=False)
        if not headlines.empty:
            headlines.to_excel(xw, sheet_name="News", index=False)

    txt_path = config.OUTPUT_DIR / f"report_{d}.txt"
    txt_path.write_text(_text_report(d, table, tr, outlook, focus, float(day["cash_share"].iloc[0])), encoding="utf-8")
    return {"csv": csv_path, "xlsx": xlsx_path, "txt": txt_path}


def universe_label() -> str:
    if config.TRADABLE_MODE == "liquid":
        return f"the {config.TRADABLE_TOP_N} most traded KMI All Share stocks (Sharia-compliant)"
    return "KMI-30 (Sharia-compliant)"


def _text_report(d, table: pd.DataFrame, tr: pd.DataFrame, outlook: str | None = None,
                 focus: list[str] | None = None, cash: float = 0.0) -> str:
    lines = [
        f"PSX Predictor - {d}",
        f"Universe: {universe_label()}",
        f"Question: which stocks will beat the average of these stocks over the next {config.HORIZON} trading days?",
        "",
        f"Suggested portfolio: {model.TOP_K} picks, equal weight"
        + (f", {cash:.0%} in cash (KMI-30 is below its 200-day average)" if cash else ", fully invested"),
    ]
    news_col = f"news {config.NEWS_LOOKBACK_DAYS}d"
    for _, r in table.head(model.TOP_K).iterrows():
        nw = f"  news: {r[news_col]}" if news_col in r and r[news_col] else ""
        lines.append(f"  {r['rank']:>2}. {r['symbol']:<8} weight {r['weight_%']:4.1f}%  beat mkt {r['beat_mkt_%']:4.1f}%  "
                     f"close {r['close']:>9.2f}  5d {r['5d %']:+6.2f}%  20d {r['20d %']:+6.2f}%  "
                     f"RSI {r['RSI14']:5.1f}  {r['name']}{nw}")
    lines += ["", "Least likely to beat the market:"]
    for _, r in table.tail(3).iterrows():
        lines.append(f"  {r['rank']:>3}. {r['symbol']:<8} {r['beat_mkt_%']:5.1f}%  {r['name']}")
    # only the current kind of model: earlier rows answered a different question on a different stock list
    done = tr[tr["model"] == config.MODEL_KIND].dropna(subset=["fwd_excess"]) if not tr.empty else tr
    if not done.empty:
        top = done[done["rank"] <= model.TOP_K]
        lines += ["", f"Live track record ({done['date'].nunique()} scored days):",
                  f"  picks beat the market {top['beat_market'].mean():.0%} of the time, "
                  f"by {top['fwd_excess'].mean():+.2%} on average per {config.HORIZON} days"]
    if focus is not None:
        lines += ["", "Candidates for Claude (top picks clearly above today's average): "
                  + (", ".join(focus) if focus else "none today")]
    if outlook:
        lines += ["", "=" * 70, "Claude's outlook", "=" * 70, outlook]
    lines += ["", "Not investment advice. The edge is modest; buy the day after the report, mind trading costs, "
                  "and check news and results before acting."]
    return "\n".join(lines) + "\n"


def run_daily(retrain: bool = True) -> dict:
    con = db.connect()
    try:
        df = features.build(con)
        if retrain or not model.MODEL_PATH.exists():
            model.train_final(df)
        day = predict_latest(df)
        ingest.set_tradable(con, day["symbol"].tolist())
        news.fetch_feeds(con)
        focus = llm.select_focus(day)   # Phase 7: Claude only looks at the day's candidates
        log.info("Claude focus: %s", ", ".join(focus["symbol"]) or "none (no stock clearly above average)")
        llm.tag_pending(con, list(focus["symbol"]))
        names = dict(con.execute("SELECT symbol, name FROM universe").fetchall())
        outlook = llm.write_outlook(con, day, names, focus)
        paths = write_outputs(con, day, df, outlook, list(focus["symbol"]))
    finally:
        con.close()
    return paths


def write_evaluation() -> str:
    con = db.connect(read_only=True)
    try:
        df = features.build(con)
        k = db.load_prices(con, ["KMI30"])
    finally:
        con.close()
    k["date"] = pd.to_datetime(k["date"])
    r = model.evaluate(df, k.set_index("date")["close"])
    bt = r["backtest"]
    pd.set_option("display.width", 200)
    text = "\n".join([
        f"Walk-forward evaluation - {datetime.now():%Y-%m-%d %H:%M}",
        f"Universe: {universe_label()}; model {config.MODEL_KIND}; horizon {config.HORIZON} days; "
        f"cost {config.ROUND_TRIP_COST:.1%} round trip; top {model.TOP_K} equal weight; "
        f"{config.REGIME_CASH:.0%} cash below KMI-30's 200-day average; trades at the close "
        f"{config.EXECUTION_LAG_DAYS} day(s) after the signal",
        "", "Rank IC (daily correlation of score with the 5-day return; 0 = no skill): "
        + ", ".join(f"{k} {v:.3f}" for k, v in r["overall_ic"].items()),
        "", "By year (ic_ = rank IC, auc_ = AUC on each classifier's own target):", r["by_year"].round(3).to_string(),
        "", "Backtest (after costs; benchmarks without costs):", bt.stats.round(3).to_string(),
        "", f"Same backtest started on each of the {config.HORIZON} possible days (the start day is arbitrary, so "
        "judge by the median and the range, not by one run):", r["start_days"].round(3).to_string(),
        "", "sharpe = return above cash per unit of risk; return_risk = the same without subtracting cash.",
        "", "Return by year:", bt.yearly.round(3).to_string(), "",
    ])
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    (config.OUTPUT_DIR / "evaluation.txt").write_text(text, encoding="utf-8")
    save_eval_artifacts(r)
    return text


EVAL_DIR = config.OUTPUT_DIR / "eval"


def save_eval_artifacts(r: dict) -> None:
    """Files the dashboard reads: backtest curves, yearly tables, out-of-sample chances to beat the market."""
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    bt = r["backtest"]
    bt.equity.to_csv(EVAL_DIR / "equity.csv")
    bt.stats.to_csv(EVAL_DIR / "stats.csv")
    bt.yearly.to_csv(EVAL_DIR / "yearly_returns.csv")
    r["start_days"].to_csv(EVAL_DIR / "start_days.csv")
    r["by_year"].to_csv(EVAL_DIR / "metrics_by_year.csv")
    (EVAL_DIR / "auc_by_year.csv").unlink(missing_ok=True)   # replaced by metrics_by_year.csv
    r["preds"][["date", "symbol", "p_model", "fwd_ret", "fwd_excess", "target_rel"]].to_parquet(
        EVAL_DIR / "oos_predictions.parquet")
    meta = {"created": datetime.now().isoformat(timespec="seconds"), "universe": universe_label(),
            "model": config.MODEL_KIND, "horizon": config.HORIZON, "cost": config.ROUND_TRIP_COST,
            "top_k": model.TOP_K, "regime_cash": config.REGIME_CASH, "lag": config.EXECUTION_LAG_DAYS,
            "overall_ic": {k: round(v, 4) for k, v in r["overall_ic"].items()}}
    (EVAL_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
