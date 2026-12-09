# PSX Predictor

Two tools for Sharia-compliant investing on PSX, with output to local files and a Streamlit dashboard:

- **Long-term (Phase 9):** a buy-day assistant for investing 3-4 times a month with a fixed budget. It
  says what to buy so your holdings move toward a target of Sharia ETFs (MIIETF, MZNPETF) and stocks,
  never selling. It also tracks your holdings, dividends, XIRR and a KMI-30 benchmark.
  A backtest of that routine (2018-2026) found buying the KMI-30 index alone (about 22% a year) beat every
  stock-picking mix tested (about 16-20%), so the default target is 80% ETFs. You can change it in `data/target.yaml`.
- **Short-term (weekly):** ranks the 100 most traded KMI All Share stocks by their chance to beat the
  average of them over the next 5 trading days. Claude reviews the top candidates' news.
  Walk-forward test (2020-2026, buying the day after the signal): about 16-28% a year depending on trading
  costs, worst drop about -27%, vs KMI-30 buy-and-hold 21.5% and -39%.

See `ROADMAP.md` for the phases. Research, not investment advice.

## Setup
Linux:
```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python main.py predict   # train this computer's model (~30 s; it isn't kept in git)
```
Windows (PowerShell, Python 3.14; no WSL needed):
```powershell
py -3.14 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python main.py predict
```
### Running commands
Activate the virtual environment once per terminal. After that, `python main.py …` (and `streamlit`) work
the same on both systems, as written below.

| | Linux (bash) | Windows (PowerShell) |
| --- | --- | --- |
| Activate the venv | `source .venv/bin/activate` | `.venv\Scripts\Activate.ps1` |
| Or skip activating | `.venv/bin/python main.py weekly` | `.venv\Scripts\python main.py weekly` |
| Leave the venv | `deactivate` | `deactivate` |

If PowerShell refuses `Activate.ps1` ("running scripts is disabled on this system"), allow local scripts
once for your user with `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or skip activating as shown above.
In PyCharm, set the interpreter to `.venv` and its terminal activates it for you.

## Commands
| Command | What it does |
| --- | --- |
| `python main.py update` | Download/refresh prices (~300 KMI All Share stocks + KMI-30, KSE-100) and USD/PKR into `data/psx.duckdb` |
| `python main.py evaluate` | Walk-forward test (2020 onward) + backtest after costs → `outputs/evaluation.txt` |
| `python main.py predict` | Retrain on all history and score the latest day |
| `python main.py daily` | `update` + `predict` + news + Claude tagging and outlook (what the scheduled job runs) |
| `python main.py news` | Fetch RSS headlines only (free; add `--tag` to tag them with Claude) |
| `python main.py weekly` | `daily` + `fundamentals` + `alerts` + a holdings summary (what the scheduled Friday job runs) |
| `python main.py buyplan --budget 50000` | What to buy today → `outputs/buyplan_YYYY-MM-DD.txt/.csv` (add `--no-live` to skip reading ETF iNAV from PSX) |
| `python main.py holdings` | Value, XIRR (with and without dividends) and the KMI-30 benchmark → `outputs/holdings_YYYY-MM-DD.txt/.csv` |
| `python main.py dca` | Backtest of the 4-buys-a-month routine, options A-E → `outputs/eval/dca_*` |
| `python main.py alerts` | Claude reviews of new company results, then alerts (Sharia status, ex-dividend/bonus/rights, unrecorded bonus shares, concentration, list changes, ETF index changes) → `outputs/alerts_YYYY-MM-DD.txt`; `--no-reviews` skips Claude |
| `python main.py review --symbol MEBL` | Claude review of a company's latest results now (repeat `--symbol` for more) |
| `python main.py fundamentals` | PSX screener snapshot (P/E, dividend yield, index membership) + company financials for the 100 most traded stocks and your holdings (about 4 minutes; pages fetched this week are skipped unless `--force`) |

### Your files (`data/`)
- `holdings.csv` — `date,symbol,quantity,price,fees,note`. Positive quantity = buy, negative = sell, bonus shares = a row with price 0. Fees from your broker's contract note.
- `dividends.csv` — `date,symbol,amount,purification,note` (amount received after tax).
- `target.yaml` — buy-plan settings: ETF share, ETF split, stock list (`auto` or your own), pinned/excluded stocks, weight limits, orders per buy day, broker fees. Created with defaults on first use; the comments in the file explain each setting.
Both CSVs can also be edited on the dashboard's Portfolio tab.

## Outputs (`outputs/`)
- `predictions_YYYY-MM-DD.csv` — today's ranking (import into Google Sheets: File → Import)
- `predictions.xlsx` — sheet `Latest` + sheet `History` (every past prediction and what actually happened)
- `report_YYYY-MM-DD.txt` — short readable summary, with Claude's outlook at the end when connected
- `predictions.xlsx` sheet `News` — recent headlines with Claude's tags
- `evaluation.txt` and `eval/` (backtest curves, yearly tables, out-of-sample chances) — from `evaluate`; the dashboard reads these. Run `evaluate` after changing model settings: it also refreshes the calibration that turns the model's rank into a chance to beat the market (`data/calibration.json`).
- `eval/phase8_*.csv` — the Phase 8 comparison (`python -m psxpredictor.experiment`) and its robustness check

## Dashboard
Linux:
```bash
.venv/bin/streamlit run dashboard.py
```
Windows (PowerShell):
```powershell
.venv\Scripts\streamlit run dashboard.py
```
Stop it with Ctrl+C in that terminal. If Windows Firewall asks about Python, choose **Private networks**
(lets other devices on your home Wi-Fi open it) or cancel (this PC only).

**Time periods.**
- **Charts** have a period picker:
    - holdings value, the routine backtest and the stock chart: 1W, 1M, 3M, 6M, 1Y, 3Y, 5Y, All;
    - the model's growth chart: 1M to All, because it moves in 5-day steps.
- **Tables and tiles** show price changes over 1D, 1W, 1M, 1Y and 5Y. This covers the ranking table, your
  holdings, the long-term list, the KMI-30 and KSE-100 tiles, and the selected stock.
- **1D** is the change since the previous session. Prices are daily closes, so there's no intraday chart:
  PSX's intraday feed refuses scripts.
- **Adjustments:** changes are adjusted for bonus shares and splits but leave out cash dividends.

Opens http://localhost:8501 with seven tabs:
- **Portfolio** — a one-line summary, plus a warning when an alert needs action, then four sub-tabs:
  - *🛒 Buy day*: alerts, then three steps: make the plan for today's budget (orders, fees, left over),
    place the orders, record the fills
  - *📊 Holdings*: value, XIRR and the KMI-30 benchmark, value vs money put in, allocation vs target, positions,
    and the table to record trades and dividends
  - *📋 Stock list*: today's long-term list (P/E, dividend yield, company check) and Claude's company reviews
  - *🎯 Strategy*: your target in plain words, the settings editor, and the backtest of your routine behind it
- **Market**:
  - a chart of the KMI All Share index (all ~297 Sharia stocks), KMI-30, KSE-100 and the two Sharia ETFs,
    with a period picker;
  - one line shows the actual level, and several lines are compared as % change from the start of the period;
  - price changes over 1D, 1W, 1M, 1Y and 5Y;
  - the 9 ETFs listed on PSX and why only MIIETF and MZNPETF are Sharia-compliant.
- **Short-term picks** — market tiles (KMI-30, KSE-100, policy rate, USD/PKR) and the ranked list with chance-to-beat-the-market bars, suggested weights and the market-filter status
- **News** — Claude's outlook for the day's candidates and the tagged headlines
- **Stock** — company financials from PSX (annual, quarterly, ratios) with Claude's latest review; candlestick chart with SMA 50/200, volume, the model's out-of-sample chance to beat the market over time, and how this stock's returns varied with model confidence
- **Track record** — live predictions vs what actually happened (fills in 5 trading days after each run)
- **Model** — walk-forward backtest vs KMI-30, momentum and equal weight; return by year; ranking skill (rank IC) by year
- **Reports** — every saved daily report and ranking from `outputs/`, picked by date, with downloads
  (.txt, .csv, the .xlsx workbook), the model evaluation report and the scheduled jobs' run logs

The sidebar buttons run `daily`, `evaluate` and the routine backtest without leaving the browser. Follows your system light/dark setting.

## Claude (news tagging, outlook, company reviews)
Runs on your **Claude plan through Claude Code** (no API billing). Each step starts a one-shot headless
session, `claude -p`, with the project skill `.claude/skills/psx-news-analyst/SKILL.md`, gets JSON back
(validated against a schema) and exits:
1. **Tag** (`/psx-news-analyst tag`): each new headline gets relevance to PSX, scope (stock/sector/market),
   symbols, sectors, likely price effect, impact and a one-line reason. 40 headlines per session.
2. **Outlook** (`/psx-news-analyst outlook`): a short brief checking the model's top picks against the news.
3. **Review** (`/psx-news-analyst review`): when a stock you hold, pin or have on the long-term list posts new
   results on PSX, a short review: what changed vs a year earlier, red flags, whether a decision is needed.
   Up to 10 companies a run, 5 per session (about 5k tokens a company); mostly in results season.

Claude only looks at the day's **candidates**: the top 5 picks whose chance is clearly above the day's
average (Phase 7). A free keyword filter sends it only headlines about those stocks, their sectors or the
market, and on flat days Claude is skipped. Tune it in `config.py` (`CLAUDE_FOCUS_TOP_N`,
`CLAUDE_FOCUS_MIN_EDGE_PP`).

The sessions are locked down: no tools (`--tools ""`), no MCP servers, no saved history. They only see the
data they're given, which matters because headlines are untrusted text from the internet.

Requirements: Claude Code installed and signed in. On Linux it's expected at `~/.local/bin/claude`. On
Windows it's found on PATH (for example the WinGet install; check with `where.exe claude`). When Claude Code warns that its
login is expiring, run `/login`; the dashboard's News tab also warns 3 days ahead.
Usage counts against your plan's limits (a typical weekly run is 2 sessions, roughly 15-30k tokens, plus reviews in results season). To use
less, set `CLAUDE_CODE_MODEL = "sonnet"` in `psxpredictor/config.py`. If a limit is reached, the job logs it,
skips Claude for that run, and tags the backlog next time.

You can also use the skill by hand in an interactive Claude Code session: `/psx-news-analyst tag` plus data.

*API alternative:* set `CLAUDE_BACKEND = "api"` in `config.py` and put a key in `.env` (separate billing).

## Schedule (local)
Linux (cron):
```bash
./schedule.sh install   # adds three jobs to your crontab
./schedule.sh status
./schedule.sh remove
```
- Fridays 5:45 PM PKT: `run_weekly.sh` (data, model, short-term picks, news, Claude Code tagging and outlook, fundamentals, holdings summary). About 8 minutes.
- 1st, 8th, 15th and 22nd at 9:00 AM: `run_buyplan.sh` writes a buy plan with the default budget, ready before the market opens.
- Every 2 hours: `run_news.sh` collects headlines (Business Recorder's feed only keeps about 4 hours). No Claude.
- Logs: `outputs/logs/`. The PC must be on (and Claude Code signed in) at run time.

Windows: cron and the `.sh` scripts don't run here. Windows Task Scheduler versions of the same three jobs
aren't written yet. Until then, run the jobs by hand from the project folder:
```powershell
.venv\Scripts\python main.py weekly                  # the Friday job
.venv\Scripts\python main.py buyplan --budget 50000   # a buy day
.venv\Scripts\python main.py news                     # collect headlines
```

## Maintenance
- **Policy rate**: `data/macro/policy_rate.csv` is maintained by hand (SBP's site blocks scripts).
  Add a row after each SBP decision (about 8 a year). Rows marked "from memory - verify" need checking.
- **Model settings** (`psxpredictor/config.py`): `TRADABLE_MODE` / `TRADABLE_TOP_N` (which stocks can be picked),
  `MODEL_KIND`, `PORTFOLIO_TOP_K`, `REGIME_CASH`. After a change, run `main.py evaluate`, then `main.py predict`.

## Layout
- `psxpredictor/ingest.py` — data download (psxdata, Frankfurter SBP rates)
- `psxpredictor/features.py` — corporate-action adjustment, indicators, market/macro features, label
- `psxpredictor/model.py` — XGBoost ranking / classifiers, walk-forward evaluation, backtest, calibration
- `psxpredictor/experiment.py` — the Phase 8 comparison of universes, models and portfolio rules
- `psxpredictor/longterm.py` — long-term stock list (company check; momentum, low volatility, earnings and dividend yield; sector limits)
- `psxpredictor/fundamentals.py` — screener snapshots and company-page financials from PSX; notices new results
- `psxpredictor/reviews.py` — Claude reviews of new company results (`review` mode of the skill)
- `psxpredictor/alerts.py` — alerts about holdings and the target list
- `psxpredictor/dca.py` — backtest of the buy-4-times-a-month routine, options A-E and the adoption rules
- `psxpredictor/portfolio.py` — holdings and dividends files, valuation, XIRR, benchmark
- `psxpredictor/buyplan.py` — target settings and the buy-day plan (ETF iNAV check, liquidity check)
- `psxpredictor/report.py` — daily scoring, CSV/XLSX/TXT outputs, prediction log
- `psxpredictor/news.py` — RSS collection, per-stock news scores
- `psxpredictor/llm.py` — Claude steps: schema, validation, storage; picks the backend
- `psxpredictor/claude_code.py` — backend: headless Claude Code with the `psx-news-analyst` skill (default)
- `psxpredictor/llm_api.py` — backend: Claude API (optional, separate billing)
- `.claude/skills/psx-news-analyst/SKILL.md` — the instructions Claude follows
