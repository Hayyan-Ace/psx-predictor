"""Central settings. Edit values here rather than in the modules."""
import os
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MACRO_DIR = DATA_DIR / "macro"
OUTPUT_DIR = ROOT / "outputs"
DB_PATH = Path(os.environ.get("PSX_DB_PATH", DATA_DIR / "psx.duckdb"))  # override for testing
POLICY_RATE_CSV = MACRO_DIR / "policy_rate.csv"

# Universe (Phase 8): prices are stored for every KMI All Share stock (~300 Sharia-compliant names).
# Which of them the model may pick on a given day is set by TRADABLE_MODE:
#   "kmi30"  - today's KMI-30 members (the original setup)
#   "liquid" - the TRADABLE_TOP_N most liquid stocks on that day, by 60-day median traded value
#              (past data only, so the backtest does not borrow today's index list)
UNIVERSE_INDEX = "KMIALLSHR"
CORE_INDEX = "KMI30"
TRADABLE_MODE = "liquid"     # Phase 8 winner (was "kmi30")
TRADABLE_TOP_N = 100
TRADABLE_MIN_HISTORY = 250   # trading days of history before a stock can be picked

# Index series stored alongside stocks, used as market features.
MARKET_INDICES = ["KMI30", "KSE100"]
# Indices downloaded only for the dashboard's Market tab. Never model inputs: adding to MARKET_INDICES above
# would change the model's market features (re-run evaluate if you ever do that on purpose).
CHART_INDICES = ["KMIALLSHR"]
INDEX_LABELS = {"KMIALLSHR": "KMI All Share", "KMI30": "KMI-30", "KSE100": "KSE-100"}

HISTORY_START = date(2016, 12, 1)

# Days re-fetched on each update, to pick up late corrections.
REFETCH_OVERLAP_DAYS = 10

# Prediction target: will close in HORIZON trading days beat today's close
# by more than the round-trip cost (~0.36% fees, rounded up)?
HORIZON = 5
ROUND_TRIP_COST = 0.004

# Model and portfolio rules (Phase 8: chosen by the walk-forward comparison in psxpredictor/experiment.py)
MODEL_KIND = "rank"          # "rank" (pairwise ranking), "xgb_rel" (beats the market?) or "xgb" (goes up?)
PORTFOLIO_TOP_K = 10         # stocks held, equal weight
REGIME_CASH = 0.5            # share kept in cash while KMI-30 is below its 200-day average
EXECUTION_LAG_DAYS = 1       # backtest buys at the next day's close: the report arrives after the market shuts

# ---------------- News + Claude (Phase 6) ----------------
NEWS_FEEDS = {
    "Business Recorder": "https://www.brecorder.com/feeds/latest-news",
    "Business Recorder Markets": "https://www.brecorder.com/feeds/markets",
    "Dawn Business": "https://www.dawn.com/feeds/business",
}
NEWS_TEXT_CHARS = 800        # headline + opening of the article sent to Claude (keeps cost low)
NEWS_LOOKBACK_DAYS = 3       # window for per-stock news scores
TAG_LOOKBACK_DAYS = 4        # untagged headlines this recent get tagged (covers Friday evening -> Monday run)

# Which Claude to use for news tagging and the daily outlook:
#   "claude_code" - the local Claude Code CLI with the psx-news-analyst skill, on your Claude plan (default)
#   "api"         - the Claude API, billed separately per token (needs ANTHROPIC_API_KEY or `ant auth login`)
CLAUDE_BACKEND = "claude_code"

# Claude Code backend
CLAUDE_CODE_BIN = Path.home() / ".local" / "bin" / "claude"   # absolute path: cron has a minimal PATH
CLAUDE_CODE_MODEL = None       # None = your account's default; e.g. "sonnet" uses less of the plan's allowance
CLAUDE_CODE_TIMEOUT_S = 600

# API backend models (the resource doc suggests claude-haiku-5-5 as a cheaper tagger)
CLAUDE_TAG_MODEL = "claude-opus-5-5"
CLAUDE_OUTLOOK_MODEL = "claude-opus-5-5"

# Phase 7: focus Claude on the stocks the model rates best. A stock is a candidate if it is in the top
# CLAUDE_FOCUS_TOP_N by probability AND its probability beats the day's average by CLAUDE_FOCUS_MIN_EDGE_PP
# percentage points. Only headlines about candidates, their sectors, or the market go to Claude.
CLAUDE_FOCUS_TOP_N = 5
CLAUDE_FOCUS_MIN_EDGE_PP = 0.5

TAG_BATCH_SIZE = 40            # headlines per call; each Claude Code session has a fixed start-up cost

# ---------------- Long-term investing (Phase 9) ----------------
# Sharia-compliant equity ETFs listed on PSX. Prices are stored like stocks but they never enter the
# stock-ranking model. MIIETF tracks MII30 (30 stocks), MZNPETF tracks MZNPI (12 stocks).
SHARIA_ETFS = ["MIIETF", "MZNPETF"]
SHARIA_ETFS_NAMES = {"MIIETF": "Mahaana Islamic Index ETF", "MZNPETF": "Meezan Pakistan ETF"}
ETF_FEE_ESTIMATE = 0.012      # yearly cost used when KMI-30 stands in for an ETF before MIIETF listed (Mar 2024)

HOLDINGS_CSV = DATA_DIR / "holdings.csv"      # your trades: date,symbol,quantity,price,fees,note
DIVIDENDS_CSV = DATA_DIR / "dividends.csv"    # dividends received: date,symbol,amount,purification,note
TARGET_FILE = DATA_DIR / "target.yaml"        # buy-plan settings (created with defaults on first use)

# Long-term list (price part, testable): 12-month momentum skipping the last month + low 1-year volatility,
# among the LONGTERM_POOL most traded KMI All Share stocks with a year of history.
LONGTERM_POOL = 100
LONGTERM_MOM_DAYS = 252
LONGTERM_SKIP_DAYS = 21
LONGTERM_VOL_DAYS = 252

ENV_FILE = ROOT / ".env"


def load_env_file() -> None:
    """Load KEY=VALUE lines from .env into the environment (cron and the dashboard don't see your shell)."""
    import os
    if not ENV_FILE.exists():
        return
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env_file()
