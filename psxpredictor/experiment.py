"""Phase 8 comparison (as run on 8 Dec 2026: same-day execution; the robustness check added next-day trading): universe x target/model, then portfolio rules, judged by fixed walk-forward rules.

Stage 1 (prediction): 4 universes x 3 models (+ momentum), default portfolio (top 5, equal weight, no filter).
Stage 2 (risk rules): the stage-1 winner with 5/10 holdings x equal/inverse-vol x market filter off/on.
Every result is saved, not only the winner. Rules were fixed before the first run (see the Phase 8 doc).
"""
import json
import logging

import numpy as np
import pandas as pd

from . import config, db, features, model
from .report import EVAL_DIR

log = logging.getLogger(__name__)

UNIVERSES = [("kmi30", 30), ("liquid", 30), ("liquid", 60), ("liquid", 100)]
MODELS = ["xgb", "xgb_rel", "rank"]
BASELINE = ("kmi30-30", "p_xgb")      # the model in production before Phase 8
MIN_IC_YEARS = 5


def _uname(mode, n):
    return f"{mode}-{n}"


def _per_period(bt: model.BacktestResult) -> pd.DataFrame:
    eq = bt.equity                      # starts with a row of 1s on the first purchase day
    return (eq / eq.shift(1) - 1).iloc[1:]


def _sharpe(r: pd.Series) -> float:
    return float(r.mean() / r.std() * np.sqrt(250 / config.HORIZON))


def _sharpe_ex_best_year(r: pd.Series) -> float:
    yearly = (1 + r).groupby(r.index.year).prod() - 1
    return _sharpe(r[r.index.year != yearly.idxmax()])


def _summarise(bt, col, ic: pd.Series | None) -> dict:
    st = bt.stats.loc[col]
    r = _per_period(bt)[col]
    out = {"annual_return": st["annual_return"], "sharpe": st["return_risk"], "max_drawdown": st["max_drawdown"],
           "sharpe_ex_best_year": _sharpe_ex_best_year(r)}
    if ic is not None:
        by_year = ic.groupby(ic.index.year).mean()
        out.update({"rank_ic": ic.mean(), "ic_years_positive": int((by_year > 0).sum()),
                    "ic_years": len(by_year)})
    return out


def run() -> dict:
    con = db.connect(read_only=True)
    try:
        base = features.build_base(con)
        kmi = db.load_prices(con, ["KMI30"])
    finally:
        con.close()
    index_close = kmi.assign(date=pd.to_datetime(kmi["date"])).set_index("date")["close"]
    log.info("Base table: %d rows, %d stocks", len(base), base["symbol"].nunique())

    stage1, ic_rows, preds_by = [], [], {}
    for mode, n in UNIVERSES:
        u = _uname(mode, n)
        df = features.finalize(base, mode, n)
        log.info("Universe %s: %d rows, %.0f stocks a day", u, len(df), df.groupby("date").size().mean())
        preds = model.walk_forward(df, kinds=MODELS)
        preds["p_momentum"] = preds["ret_20"]
        preds_by[u] = preds
        cols = [f"p_{m}" for m in MODELS] + ["p_momentum"]
        bt = model.backtest(preds, cols, top_k=5, index_close=index_close, regime_cash=0.0, lag=0)
        for c in cols:
            ic = model.rank_ic(preds, c)
            stage1.append({"universe": u, "model": c[2:], **_summarise(bt, c, ic)})
            for y, v in ic.groupby(ic.index.year).mean().items():
                ic_rows.append({"universe": u, "model": c[2:], "year": y, "rank_ic": v})
        for b in ["equal_weight_hold", "kmi30_hold"]:
            stage1.append({"universe": u, "model": b, **_summarise(bt, b, None)})
    stage1 = pd.DataFrame(stage1)

    base_row = stage1[(stage1["universe"] == BASELINE[0]) & (stage1["model"] == BASELINE[1][2:])].iloc[0]
    # winner of stage 1: best Sharpe among model variants (not benchmarks) whose IC holds in enough years
    cand = stage1[stage1["model"].isin(MODELS) & (stage1["ic_years_positive"] >= MIN_IC_YEARS)]
    if cand.empty:
        cand = stage1[stage1["model"].isin(MODELS)]
        log.warning("No variant has positive rank IC in %d years; picking by Sharpe alone", MIN_IC_YEARS)
    win = cand.sort_values("sharpe", ascending=False).iloc[0]
    log.info("Stage 1 winner: %s / %s (Sharpe %.2f)", win["universe"], win["model"], win["sharpe"])

    stage2 = []
    wp = preds_by[win["universe"]]
    col = f"p_{win['model']}"
    ic = model.rank_ic(wp, col)
    for k in [5, 10]:
        for w in ["equal", "invvol"]:
            for cash in [0.0, 0.5]:
                bt = model.backtest(wp, [col], top_k=k, index_close=index_close, weighting=w, regime_cash=cash, lag=0)
                stage2.append({"top_k": k, "weighting": w, "regime_cash": cash, **_summarise(bt, col, ic)})
    stage2 = pd.DataFrame(stage2)

    def passes(r) -> dict:
        checks = {
            "sharpe_above_baseline": r["sharpe"] > base_row["sharpe"],
            "drawdown_not_worse": r["max_drawdown"] >= base_row["max_drawdown"],
            "ic_positive_enough_years": r["ic_years_positive"] >= MIN_IC_YEARS,
            "beats_baseline_ex_best_year": r["sharpe_ex_best_year"] > base_row["sharpe_ex_best_year"],
        }
        return {**checks, "passes": all(checks.values())}

    stage2 = pd.concat([stage2, stage2.apply(passes, axis=1, result_type="expand")], axis=1)
    passing = stage2[stage2["passes"]]
    best = (passing if not passing.empty else stage2).sort_values("sharpe", ascending=False).iloc[0]
    summary = {
        "baseline": {"universe": BASELINE[0], "model": BASELINE[1][2:], **base_row[
            ["annual_return", "sharpe", "max_drawdown", "sharpe_ex_best_year", "rank_ic", "ic_years_positive"]].to_dict()},
        "stage1_winner": {"universe": win["universe"], "model": win["model"]},
        "best_rules": best[["top_k", "weighting", "regime_cash"]].to_dict(),
        "best": best.drop(["top_k", "weighting", "regime_cash"]).to_dict(),
        "adopt": bool(best["passes"]),
    }
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    stage1.to_csv(EVAL_DIR / "phase8_stage1.csv", index=False)
    stage2.to_csv(EVAL_DIR / "phase8_stage2.csv", index=False)
    pd.DataFrame(ic_rows).to_csv(EVAL_DIR / "phase8_ic_by_year.csv", index=False)
    (EVAL_DIR / "phase8_summary.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.item()), encoding="utf-8")
    return {"stage1": stage1, "stage2": stage2, "summary": summary}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    res = run()
    pd.set_option("display.width", 200)
    print(res["stage1"].round(3).to_string(index=False))
    print(res["stage2"].round(3).to_string(index=False))
    print(json.dumps(res["summary"], indent=2, default=lambda o: o.item()))
