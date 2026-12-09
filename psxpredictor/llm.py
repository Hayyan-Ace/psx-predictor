"""Claude steps of the pipeline: tag headlines, write the daily outlook, review company results (Phase 9c).

Two interchangeable backends (config.CLAUDE_BACKEND):
- "claude_code": runs the local Claude Code CLI headless with the psx-news-analyst skill, on your Claude
  plan (no API billing). See claude_code.py.
- "api": calls the Claude API directly (separate pay-as-you-go billing). See llm_api.py.

This module owns what both share: the output schema, validation, storage and usage logging.
Without a working backend these steps are skipped and the rest of the pipeline runs as before.
"""
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from . import config, db, news

log = logging.getLogger(__name__)


class HeadlineTag(BaseModel):
    id: str
    relevant: bool = Field(description="Could this move prices of PSX-listed stocks within about a week?")
    scope: Literal["stock", "sector", "market", "none"]
    symbols: list[str] = Field(description="Universe symbols the story is directly about; empty if none")
    sectors: list[str] = Field(description="Universe sector names affected; empty if none")
    sentiment: Literal["very_negative", "negative", "neutral", "positive", "very_positive"]
    impact: Literal["low", "medium", "high"]
    note: str = Field(description="At most 20 words: why it matters for the stock, sector or market")


class TagBatch(BaseModel):
    tags: list[HeadlineTag]


class Outlook(BaseModel):
    outlook: str = Field(description="Plain-text outlook, at most 250 words, three headings")


class CompanyReview(BaseModel):
    symbol: str
    period: str = Field(description="The new results period being reviewed, as given")
    summary: str = Field(description="1-2 sentences: what the new results show")
    changes: list[str] = Field(description="Up to 3 short points on what changed: vs the same period a year "
                                           "earlier, and the trend over the years shown")
    red_flags: list[str] = Field(description="Up to 3: a loss, sharply lower profit, a dividend cut, falling "
                                             "sales, one-off gains flattering profit, anything in the data that "
                                             "could threaten Sharia status. Empty list if none")
    decision_needed: bool = Field(description="True only if the investor should actively reconsider holding "
                                              "or buying more")
    note: str = Field(description="At most 30 words of plain English for the investor")


class ReviewBatch(BaseModel):
    reviews: list[CompanyReview]


@dataclass
class CallResult:
    """What a backend returns for one call."""
    data: dict | None = None          # parsed JSON (TagBatch / Outlook shape)
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cost_usd: float = 0.0             # API: billed cost. Claude Code: API-equivalent, not billed on a plan
    request_id: str = ""
    error: str | None = None
    fatal: bool = False               # stop further calls this run (not logged in, limit reached, ...)


def _backend():
    if config.CLAUDE_BACKEND == "api":
        from . import llm_api
        return llm_api
    from . import claude_code
    return claude_code


def available() -> bool:
    return _backend().available()


def _log_usage(con, purpose: str, r: CallResult) -> None:
    if not r.model:
        return
    con.execute("""INSERT INTO claude_usage (called_at, purpose, model, input_tokens, output_tokens,
                   cache_read_tokens, est_cost_usd, backend) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                [datetime.now(), purpose, r.model, r.input_tokens, r.output_tokens, r.cache_read_tokens,
                 r.cost_usd, config.CLAUDE_BACKEND])
    log.info("Claude %s via %s (%s): %d in / %d out tokens, %s~$%.3f",
             purpose, config.CLAUDE_BACKEND, r.model, r.input_tokens, r.output_tokens,
             "API-equivalent " if config.CLAUDE_BACKEND == "claude_code" else "", r.cost_usd)


# ---------------------------------------------------------------- Phase 7: focus
def select_focus(day: pd.DataFrame) -> pd.DataFrame:
    """The day's candidates: top-N by probability whose probability beats the day's average by the set margin.

    On flat days (the model separates the stocks poorly) this returns fewer stocks, or none.
    """
    edge_pp = (day["prob_up"] - day["prob_up"].mean()) * 100
    cand = day[(day["rank"] <= config.CLAUDE_FOCUS_TOP_N) & (edge_pp >= config.CLAUDE_FOCUS_MIN_EDGE_PP)]
    return cand.sort_values("rank")


def _focus_from_log(con) -> list[str] | None:
    """Candidates of the latest logged prediction (for `main.py news --tag`, run outside the daily job)."""
    rows = con.execute("""SELECT symbol, prob_up, rank FROM prediction_log
                          WHERE date = (SELECT max(date) FROM prediction_log)""").df()
    return None if rows.empty else select_focus(rows)["symbol"].tolist()


# ---------------------------------------------------------------- tagging
def _store_tags(con, data: dict, batch_ids: set, universe: pd.DataFrame, model: str) -> int:
    try:
        tags = TagBatch.model_validate(data).tags
    except ValidationError as e:
        log.warning("Claude's tags did not match the schema; batch skipped (%d errors)", e.error_count())
        return 0
    valid_syms, valid_secs = set(universe["symbol"]), set(universe["sector"].dropna())
    rows = [{
        "id": t.id, "relevant": t.relevant, "scope": t.scope,
        "symbols": [s for s in t.symbols if s in valid_syms],
        "sectors": [s for s in t.sectors if s in valid_secs],
        "sentiment": t.sentiment, "sentiment_score": news.SENTIMENT_SCORE[t.sentiment],
        "impact": t.impact, "note": t.note, "model": model, "tagged_at": datetime.now(),
    } for t in tags if t.id in batch_ids]
    if rows:
        db.upsert(con, "news_tags", pd.DataFrame(rows).drop_duplicates("id"), ["id"])
    return len({r["id"] for r in rows})


def tag_pending(con, focus: list[str] | None = None) -> int:
    """Tag recent untagged headlines that matter for the focus stocks (candidates), their sectors or the market.

    focus: candidate symbols; None = the latest logged prediction's candidates (all headlines if none logged).
    Headlines filtered out stay untagged and are reconsidered on later runs while still recent.
    """
    backend = _backend()
    if not backend.available():
        log.info("Claude backend '%s' not available: skipping headline tagging", config.CLAUDE_BACKEND)
        return 0
    if focus is None:
        focus = _focus_from_log(con)
    universe = con.execute("SELECT symbol, name, sector FROM universe WHERE tradable ORDER BY symbol").df()
    pending = news.untagged(con)
    if focus is not None:
        if not focus:
            log.info("No candidates today (no stock clearly above average): skipping headline tagging")
            return 0
        before = len(pending)
        pending = news.filter_for_focus(pending, universe[universe["symbol"].isin(focus)])
        log.info("Focus %s: %d of %d untagged headlines are about them, their sectors or the market",
                 ", ".join(focus), len(pending), before)
    if pending.empty:
        log.info("No new headlines to tag")
        return 0
    size = config.TAG_BATCH_SIZE
    total = 0
    for i in range(0, len(pending), size):
        batch = pending.iloc[i:i + size]
        items = [{"id": r.id, "source": r.source, "published": f"{r.published:%Y-%m-%d %H:%M}",
                  "title": r.title, "text": r.text} for r in batch.itertuples()]
        r = backend.tag_batch(items, universe)
        _log_usage(con, "tag", r)
        if r.error:
            log.error("Tagging failed: %s", r.error)
            if r.fatal:
                break
            continue
        n = _store_tags(con, r.data, set(batch["id"]), universe, r.model)
        total += n
        if n < len(batch):
            log.warning("%d headline(s) came back without a tag; they will be retried next run", len(batch) - n)
    log.info("Tagged %d of %d headlines", total, len(pending))
    return total


# ---------------------------------------------------------------- daily outlook
def outlook_payload(con, day: pd.DataFrame, names: dict, focus: pd.DataFrame) -> dict:
    d = day["date"].iloc[0]
    sectors_of = dict(con.execute("SELECT symbol, sector FROM universe").fetchall())
    focus_syms = set(focus["symbol"])
    focus_secs = {sectors_of.get(s) for s in focus_syms}
    pick = lambda r: {"symbol": r.symbol, "company": names.get(r.symbol, ""), "rank": int(r.rank),
                      "chance_beat_market_pct": round(float(r.prob_up) * 100, 1), "ret_5d_pct": round(float(r.ret_5) * 100, 2),
                      "ret_20d_pct": round(float(r.ret_20) * 100, 2), "rsi_14": round(float(r.rsi_14), 1)}
    tags = news.recent_tagged(con, days=2)
    if not tags.empty:  # only what bears on the candidates: their names, their sectors, or the whole market
        about = tags.apply(lambda t: t["scope"] == "market" or bool(focus_syms & set(t["symbols"]))
                           or bool(focus_secs & set(t["sectors"])), axis=1)
        tags = tags[tags["relevant"] & about]
    return {
        "date": f"{d:%A %d %B %Y}",
        "market": {
            "kmi30_ret_5d_pct": round(float(day["kmi30_ret_5"].iloc[0]) * 100, 2),
            "kmi30_ret_20d_pct": round(float(day["kmi30_ret_20"].iloc[0]) * 100, 2),
            "kse100_ret_5d_pct": round(float(day["kse100_ret_5"].iloc[0]) * 100, 2),
            "sbp_policy_rate_pct": float(day["policy_rate"].iloc[0]),
            "model_avg_chance_beat_market_pct": round(float(day["prob_up"].mean()) * 100, 1),
            "suggested_cash_share_pct": round(float(day["cash_share"].iloc[0]) * 100),
        },
        "candidates": [dict(pick(r), sector=sectors_of.get(r.symbol, ""),
                            edge_vs_avg_pp=round(float(r.prob_up - day["prob_up"].mean()) * 100, 2))
                       for r in focus.itertuples()],
        "headlines": [{"published": f"{t.published:%d %b %H:%M}", "source": t.source, "title": t.title,
                       "scope": t.scope, "symbols": list(t.symbols), "sectors": list(t.sectors),
                       "sentiment": t.sentiment, "impact": t.impact} for t in tags.head(40).itertuples()],
    }


def write_outlook(con, day: pd.DataFrame, names: dict, focus: pd.DataFrame | None = None) -> str | None:
    """day: today's scored rows; focus: the candidates (default select_focus(day)).
    Returns the outlook text, or None if there are no candidates or Claude is unavailable or fails."""
    backend = _backend()
    if not backend.available():
        log.info("Claude backend '%s' not available: skipping the written outlook", config.CLAUDE_BACKEND)
        return None
    focus = select_focus(day) if focus is None else focus
    if focus.empty:
        log.info("No candidates today: skipping the written outlook")
        return None
    r = backend.outlook(outlook_payload(con, day, names, focus))
    _log_usage(con, "outlook", r)
    if r.error:
        log.error("Outlook failed: %s", r.error)
        return None
    try:
        text = Outlook.model_validate(r.data).outlook.strip()
    except ValidationError:
        log.error("Outlook came back in the wrong shape; skipped")
        return None
    if not text:
        return None
    db.upsert(con, "outlook", pd.DataFrame([{"date": day["date"].iloc[0].date(), "text": text, "model": r.model,
                                             "created_at": datetime.now(),
                                             "focus": list(focus["symbol"])}]), ["date"])
    return text
