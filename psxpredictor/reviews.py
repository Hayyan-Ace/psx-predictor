"""Claude reviews of new company results (Phase 9c).

When the weekly fundamentals download finds a new annual or quarterly period on PSX for a stock you hold,
pin or have on the long-term list, Claude (psx-news-analyst skill, `review` mode) writes a short review:
what changed, red flags, and whether a decision is needed. Reviews are stored in `company_reviews`.
    python main.py review                  # pending new results only
    python main.py review --symbol MEBL    # review a company's latest results now
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta

import pandas as pd
from pydantic import ValidationError

from . import config, db, fundamentals, llm, news

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS company_reviews (
    symbol VARCHAR, period VARCHAR, created_at TIMESTAMP, model VARCHAR, summary VARCHAR,
    changes VARCHAR[], red_flags VARCHAR[], decision_needed BOOLEAN, note VARCHAR,
    PRIMARY KEY (symbol, period));
"""
BATCH_SIZE = 5          # companies per Claude call (each Claude Code session has a fixed start-up cost)
MAX_PER_RUN = 10        # cap per run, to keep plan usage predictable
HEADLINE_DAYS = 30


def ensure_schema(con) -> None:
    con.execute(SCHEMA)


def watch_list(con) -> tuple[list[str], dict]:
    """Stocks to review: held, pinned, or on the current long-term list. Returns (symbols, context)."""
    from . import buyplan, longterm, portfolio
    s = buyplan.load_settings()
    pos = portfolio.positions(con)
    sharia = {r[0] for r in con.execute("SELECT symbol FROM universe").fetchall()}
    panel = longterm.load_panel(con)
    tw, _ = buyplan.target_weights(s, panel, sharia, fundamentals.latest(con))
    held = pos[~pos["is_etf"]].set_index("symbol")["weight"] if not pos.empty else pd.Series(dtype=float)
    syms = [x for x in dict.fromkeys(list(held.index) + [p.upper() for p in s["pinned"]] + list(tw.index))
            if x not in config.SHARIA_ETFS]
    return syms, {"held": held, "target": tw}


def _table(t: pd.DataFrame | None) -> dict:
    if t is None or t.empty:
        return {}
    return {item: {p: (None if pd.isna(v) else round(float(v), 2)) for p, v in row.items()}
            for item, row in t.iterrows()}


def _headlines(con, symbol: str, name: str) -> list[str]:
    since = datetime.now() - timedelta(days=HEADLINE_DAYS)
    h = con.execute("SELECT published, title FROM news WHERE published >= ? ORDER BY published DESC", [since]).df()
    if h.empty:
        return []
    pat = news._pattern(news.company_terms(symbol, name))
    hits = h[h["title"].fillna("").str.contains(pat)]
    return [f"{p:%d %b}: {t}" for p, t in zip(hits["published"].head(8), hits["title"].head(8))]


def payload(con, items: pd.DataFrame, ctx: dict) -> dict:
    uni = con.execute("SELECT symbol, name, sector FROM universe").df().set_index("symbol")
    fund = fundamentals.latest(con).set_index("symbol")
    companies = []
    for r in items.itertuples():
        tabs = fundamentals.company_tables(con, r.symbol)
        name = uni["name"].get(r.symbol, r.symbol)
        f = fund.loc[r.symbol] if r.symbol in fund.index else None
        companies.append({
            "symbol": r.symbol, "company": name, "sector": uni["sector"].get(r.symbol, ""),
            "new_period": r.period,
            "annual": _table(tabs.get("annual")), "quarterly": _table(tabs.get("quarterly")),
            "ratios": _table(tabs.get("ratio")),
            "valuation": {} if f is None else {
                "pe": None if pd.isna(f["pe"]) else round(float(f["pe"]), 2),
                "dividend_yield_pct": None if pd.isna(f["dividend_yield"]) else round(float(f["dividend_yield"]) * 100, 2)},
            "held_weight_pct": round(float(ctx["held"].get(r.symbol, 0.0)) * 100, 1),
            "on_long_term_list": bool(r.symbol in ctx["target"].index),
            "company_check": "no data" if f is None else f["check"],
            "headlines": _headlines(con, r.symbol, name),
        })
    return {"companies": companies}


def pending(con, symbols: list[str]) -> pd.DataFrame:
    """New results for these symbols that haven't been reviewed yet."""
    ensure_schema(con)
    new = fundamentals.new_results(con, symbols)
    if new.empty:
        return new
    done = {(a, b) for a, b in con.execute("SELECT symbol, period FROM company_reviews").fetchall()}
    return new[[(s, p) not in done for s, p in zip(new["symbol"], new["period"])]]


def latest_period(con, symbol: str) -> str | None:
    rows = con.execute("SELECT period FROM financial_periods WHERE symbol = ?", [symbol]).fetchall()
    return max((r[0] for r in rows), key=fundamentals._period_key) if rows else None


def run(con, symbols: list[str] | None = None) -> int:
    """Review pending new results (default) or the latest results of `symbols`. Returns reviews stored."""
    ensure_schema(con)
    fundamentals.ensure_schema(con)
    backend = llm._backend()
    if not backend.available():
        log.info("Claude backend '%s' not available: skipping company reviews", config.CLAUDE_BACKEND)
        return 0
    watch, ctx = watch_list(con)
    if symbols:
        rows = [(s.upper(), latest_period(con, s.upper())) for s in symbols]
        items = pd.DataFrame([r for r in rows if r[1]], columns=["symbol", "period"])
    else:
        items = pending(con, watch)
    if items.empty:
        log.info("No new company results to review")
        return 0
    if len(items) > MAX_PER_RUN:
        log.info("%d results pending; reviewing %d this run (held stocks first)", len(items), MAX_PER_RUN)
        items = items.assign(h=items["symbol"].isin(ctx["held"].index)).sort_values("h", ascending=False)
        items = items.head(MAX_PER_RUN)
    stored = 0
    for i in range(0, len(items), BATCH_SIZE):
        batch = items.iloc[i:i + BATCH_SIZE]
        r = backend.review(payload(con, batch, ctx))
        llm._log_usage(con, "review", r)
        if r.error:
            log.error("Company review failed: %s", r.error)
            if r.fatal:
                break
            continue
        try:
            reviews = llm.ReviewBatch.model_validate(r.data).reviews
        except ValidationError as e:
            log.warning("Reviews did not match the schema; batch skipped (%d errors)", e.error_count())
            continue
        want = dict(zip(batch["symbol"], batch["period"]))
        rows = [{"symbol": v.symbol, "period": want[v.symbol], "created_at": datetime.now(), "model": r.model,
                 "summary": v.summary, "changes": v.changes[:3], "red_flags": v.red_flags[:3],
                 "decision_needed": v.decision_needed, "note": v.note}
                for v in reviews if v.symbol in want]
        if rows:
            db.upsert(con, "company_reviews", pd.DataFrame(rows).drop_duplicates("symbol"), ["symbol", "period"])
        stored += len(rows)
        log.info("Reviewed %s", ", ".join(x["symbol"] for x in rows))
    return stored


def recent(con, days: int = 120) -> pd.DataFrame:
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    if "company_reviews" not in tables:
        return pd.DataFrame()
    return con.execute("""SELECT * FROM company_reviews WHERE created_at >= current_date - ?::INTEGER
                          ORDER BY created_at DESC""", [days]).df()


def to_text(df: pd.DataFrame) -> str:
    out = []
    for r in df.itertuples():
        flag = "  ** decision needed **" if r.decision_needed else ""
        out.append(f"{r.symbol} - {r.period} results (reviewed {r.created_at:%d %b}){flag}")
        out.append(f"  {r.summary}")
        out += [f"  + {c}" for c in (r.changes if r.changes is not None else [])]
        out += [f"  ! {c}" for c in (r.red_flags if r.red_flags is not None else [])]
        out.append(f"  Note: {r.note}")
        out.append("")
    return "\n".join(out)
