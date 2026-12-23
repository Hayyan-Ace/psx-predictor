"""Collect business-news RSS headlines and turn Claude's tags into per-stock news scores."""
import hashlib
import logging
import re
from datetime import datetime, timedelta, timezone

import feedparser
import pandas as pd
from bs4 import BeautifulSoup

from . import config, db

log = logging.getLogger(__name__)
PKT = timezone(timedelta(hours=5))



SENTIMENT_SCORE = {"very_negative": -1.0, "negative": -0.5, "neutral": 0.0, "positive": 0.5, "very_positive": 1.0}
IMPACT_WEIGHT = {"low": 0.5, "medium": 1.0, "high": 2.0}


def _clean(html: str) -> str:
    text = BeautifulSoup(html or "", "html.parser").get_text(" ", strip=True)
    return " ".join(text.split())


def _published(entry) -> datetime:
    t = entry.get("published_parsed") or entry.get("updated_parsed")
    if not t:
        return datetime.now(PKT).replace(tzinfo=None)
    return datetime(*t[:6], tzinfo=timezone.utc).astimezone(PKT).replace(tzinfo=None)


def fetch_feeds(con) -> int:
    """Store new headlines from every feed. Cheap (no Claude); safe to run every couple of hours."""
    rows = []
    for source, url in config.NEWS_FEEDS.items():
        f = feedparser.parse(url, agent="Mozilla/5.0 (PSXPredictor RSS reader)")
        if f.bozo and not f.entries:
            log.warning("%s: feed error %s", source, f.bozo_exception)
            continue
        for e in f.entries:
            link = e.get("link", "")
            rows.append({
                "id": hashlib.sha1((link or e.get("title", "")).encode()).hexdigest()[:16],
                "source": source, "published": _published(e), "title": _clean(e.get("title", "")),
                "text": _clean(e.get("summary", ""))[: config.NEWS_TEXT_CHARS], "link": link,
                "fetched_at": datetime.now(),
            })
        log.info("%s: %d items", source, len(f.entries))
    if not rows:
        return 0
    df = pd.DataFrame(rows).drop_duplicates("id")
    known = {r[0] for r in con.execute("SELECT id FROM news").fetchall()}
    new = df[~df["id"].isin(known)]  # keep the first copy (same story can appear in two feeds)
    db.upsert(con, "news", new, ["id"])
    log.info("News: %d new headlines (%d already stored)", len(new), len(df) - len(new))
    return len(new)


def untagged(con, days: int = config.TAG_LOOKBACK_DAYS) -> pd.DataFrame:
    since = datetime.now() - timedelta(days=days)
    return con.execute("""
        SELECT n.* FROM news n LEFT JOIN news_tags t USING (id)
        WHERE t.id IS NULL AND n.published >= ? ORDER BY n.published""", [since]).df()


def recent_tagged(con, days: int = config.NEWS_LOOKBACK_DAYS, until: datetime | None = None) -> pd.DataFrame:
    until = until or datetime.now()
    return con.execute("""
        SELECT n.id, n.source, n.published, n.title, n.link, t.relevant, t.scope, t.symbols, t.sectors,
               t.sentiment, t.sentiment_score, t.impact, t.note
        FROM news n JOIN news_tags t USING (id)
        WHERE n.published BETWEEN ? AND ? ORDER BY n.published DESC""",
        [until - timedelta(days=days), until]).df()


def stock_news_scores(con, days: int = config.NEWS_LOOKBACK_DAYS) -> pd.DataFrame:
    """Per stock: impact-weighted sentiment of headlines naming it, plus its sector's and the market's.

    Scores run from -1 (clearly negative) to +1. Not used by the model yet: there is no history to train on.
    """
    tags = recent_tagged(con, days)
    uni = con.execute("SELECT symbol, sector FROM universe WHERE tradable").df()
    if tags.empty:
        return uni.assign(news_n=0, news_score=None, sector_score=None, market_score=None)
    tags = tags[tags["relevant"]].copy()
    tags["w"] = tags["impact"].map(IMPACT_WEIGHT).fillna(1.0)

    def wavg(t):
        return (t["sentiment_score"] * t["w"]).sum() / t["w"].sum() if len(t) else None

    out = []
    market = wavg(tags[tags["scope"] == "market"])
    for sym, sector in uni.itertuples(index=False):
        own = tags[tags["symbols"].apply(lambda s: sym in list(s))]
        sec = tags[(tags["scope"] == "sector") & tags["sectors"].apply(lambda s: sector in list(s))]
        out.append({"symbol": sym, "sector": sector, "news_n": len(own), "news_score": wavg(own),
                    "sector_score": wavg(sec), "market_score": market})
    return pd.DataFrame(out)


def recent_headlines(con, days: int = 2) -> pd.DataFrame:
    """All headlines from the last `days`, with Claude's tags where they exist (blank otherwise)."""
    since = datetime.now() - timedelta(days=days)
    df = con.execute("""
        SELECT n.published, n.source, n.title, t.relevant, t.scope,
               coalesce(array_to_string(t.symbols, ', '), '') AS symbols,
               coalesce(array_to_string(t.sectors, ', '), '') AS sectors, t.sentiment,
               t.impact, t.note, n.link
        FROM news n LEFT JOIN news_tags t USING (id)
        WHERE n.published >= ? ORDER BY n.published DESC""", [since]).df()
    return df


# ---------------------------------------------------------------- Phase 7: headline pre-filter
# Cheap keyword match done in Python, so Claude only reads headlines that can matter for the day's
# candidates. Recall over precision: Claude still decides what is really relevant.
MARKET_KEYWORDS = [
    "psx", "kse", "kmi", "stock exchange", "stocks", "equities", "sbp", "state bank", "policy rate",
    "interest rate", "monetary policy", "imf", "budget", "tax", "inflation", "cpi", "rupee", "pkr",
    "reserves", "current account", "remittance", "secp", "finance minister", "fiscal", "gdp", "eurobond",
    "bond", "sukuk", "t-bill", "moody", "fitch", "rating", "circular debt", "privatisation", "privatization",
    "economy", "economic", "export", "import", "trade deficit", "inflow", "foreign investment", "energy",
    "tariff", "credit", "reko diq", "petroleum levy", "gas price", "electricity price",
]
SECTOR_KEYWORDS = {
    "Apparel": ["apparel", "garment", "textile", "cotton", "exports"],
    "Automobile Parts & Accessories": ["auto parts", "car", "cars", "vehicle", "automobile", "motorcycle", "tractor",
                                       "tyre", "battery", "pama"],
    "Chemical": ["chemical", "pvc", "caustic soda", "soda ash", "polyester", "petrochemical"],
    "Engineering": ["steel", "rebar", "scrap", "engineering", "construction", "iron"],
    "Glass & Ceramics": ["glass", "ceramic", "tile", "construction"],
    "Leather & Tanneries": ["leather", "footwear", "shoe", "tannery"],
    "Miscellaneous": [],
    "Modarabas": ["modaraba", "islamic finance", "kibor"],
    "Paper, Board & Packaging": ["paper", "packaging", "pulp", "paperboard"],
    "Property": ["real estate", "property", "housing", "construction"],
    "Real Estate Investment Trust": ["reit", "real estate", "property", "rental"],
    "Textile Spinning": ["textile", "cotton", "yarn", "spinning", "exports"],
    "Transport": ["shipping", "freight", "port", "airline", "aviation", "logistics", "transport"],
    "Vanaspati & Allied Industries": ["edible oil", "ghee", "palm oil", "vanaspati"],
    "Automobile Assembler": ["car", "cars", "vehicle", "auto", "automobile", "motorcycle", "tractor", "truck",
                             "assembler", "pama"],
    "Cable & Electrical Goods": ["appliance", "electrical", "refrigerator", "air conditioner", "transformer",
                                 "cable", "electronics"],
    "Cement": ["cement", "construction", "clinker", "coal"],
    "Commercial Banks": ["bank", "banks", "banking", "deposit", "lending", "credit", "islamic finance", "kibor"],
    "Fertilizer": ["fertiliser", "fertilizer", "urea", "dap", "gas allocation"],
    "Food & Personal Care Products": ["food", "dairy", "edible oil", "consumer goods", "fmcg", "blade"],
    "Inv. Banks / Inv. Cos. / Securities Cos.": ["engro", "holding company", "conglomerate"],
    "Oil & Gas Exploration Companies": ["exploration", "oil", "gas", "crude", "brent", "e&p", "reko diq",
                                        "discovery", "ogra", "petroleum"],
    "Oil & Gas Marketing Companies": ["petroleum", "petrol", "diesel", "lng", "gas", "ogra", "circular debt",
                                      "sui", "fuel", "oil marketing"],
    "Pharmaceuticals": ["pharma", "pharmaceutical", "drug", "medicine", "drap"],
    "Power Generation & Distribution": ["power", "electricity", "ipp", "ipps", "tariff", "nepra",
                                        "capacity payment", "circular debt"],
    "Refinery": ["refinery", "refiner", "refining", "crude", "oil", "petrol", "diesel", "furnace oil"],
    "Technology & Communication": ["it export", "software", "technology", "tech", "telecom", "mobile phone",
                                   "smartphone", "digital", "ai"],
    "Textile Composite": ["textile", "cotton", "yarn", "apparel", "garment", "exports"],
}
_GENERIC = r"\b(limited|ltd\.?|company|corporation|the|\(pakistan\))\b"


def _pattern(words: list[str]) -> re.Pattern:
    # whole words, plural allowed ("bond" matches "bonds")
    return re.compile(r"\b(?:" + "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)) + r")s?\b",
                      re.IGNORECASE)


def company_pattern(symbol: str, name: str) -> re.Pattern:
    """Matches the ticker only in capitals (LUCK, POWER and UNITY are also ordinary words) or the company name
    in any case."""
    parts = [rf"(?-i:\b{re.escape(symbol)}\b)"]
    parts += [_pattern([t]).pattern for t in company_terms(symbol, name) if t != symbol]
    return re.compile("|".join(parts), re.IGNORECASE)


def company_terms(symbol: str, name: str) -> list[str]:
    """Symbol plus the company name without generic words, e.g. 'Attock Refinery' for ATRL."""
    core = " ".join(re.sub(_GENERIC, " ", name or "", flags=re.IGNORECASE).split())
    return [t for t in {symbol, core} if t]


def filter_for_focus(headlines: pd.DataFrame, focus: pd.DataFrame) -> pd.DataFrame:
    """Keep headlines that mention a focus company, a focus sector's keywords, or market-wide topics.

    focus: rows of the universe table (symbol, name, sector). Adds a 'matched' column saying why.
    """
    if headlines.empty:
        return headlines.assign(matched=[])
    company = {s: company_pattern(s, n) for s, n, _ in focus[["symbol", "name", "sector"]].itertuples(index=False)}
    sectors = {sec: _pattern(SECTOR_KEYWORDS.get(sec, [])) for sec in focus["sector"].dropna().unique()
               if SECTOR_KEYWORDS.get(sec)}
    market = _pattern(MARKET_KEYWORDS)
    reasons = []
    for title, text in zip(headlines["title"], headlines["text"].fillna("")):
        blob = f"{title} {text}"
        why = [s for s, p in company.items() if p.search(blob)]
        why += [sec for sec, p in sectors.items() if p.search(title)]   # sector words: headline only
        if market.search(title):
            why.append("market")
        reasons.append(", ".join(why))
    out = headlines.assign(matched=reasons)
    return out[out["matched"] != ""]
