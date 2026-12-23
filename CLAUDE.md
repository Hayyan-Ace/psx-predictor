# CLAUDE.md — PSX Predictor

Guidance for Claude Code sessions on this repo. Read this first. `README.md` lists every command and
output, and `ROADMAP.md` has the phase history. This file covers what those leave out: who it's for,
the direction, the decisions, and the traps.

## What this is and where it's going

A personal research tool for **one private investor** in **Sharia-compliant stocks on the Pakistan Stock
Exchange (PSX)**. It advises only: it never places trades, and the owner places orders in their broker's app.

**The owner's investing style decides the direction.** They hold for **3–5 years**, buying **3–4 times a
month with a fixed budget** (dollar-cost averaging), and rarely sell. Phases 1–8 built a 5-day trading
model first. Phase 9 turned the tool into a **long-term buying assistant** covering **Sharia ETFs and
individual stocks**. The owner wants to keep both:

- **Long-term (the main use):**
  - a buy plan for each buy day: what to buy with this budget, filling the largest gaps against a target and never selling;
  - holdings tracking: XIRR, dividends, and a KMI-30 benchmark;
  - a long-term stock list;
  - alerts, and Claude reviews of company results.
- **Short-term (secondary, run weekly):** a ranking of the 100 most traded Sharia stocks by their chance to
  beat the average over 5 trading days, plus Claude's news check of the top candidates.

Judge new work by how it serves buy days and multi-year holding: what to buy with this week's money,
diversification, dividends, Sharia status, and costs. Short-term trading features are lower priority.

## Standing decisions

Don't reverse these without asking the owner.

- **Sharia-compliant only.**
    - Stocks: the KMI All Share index (`KMIALLSHR`, about 297 names). KMI-30 is used as the core index and benchmark.
    - ETFs: only **MIIETF** (Mahaana, tracks MII30, 30 stocks) and **MZNPETF** (Meezan, tracks MZNPI, 12 stocks).
      PSX lists 9 ETFs. On 9 Dec 2026 their index holdings were checked against KMI All Share: the other 7 hold
      conventional banks, non-compliant stocks or T-bills (table `PSX_ETFS` in `dashboard.py`, Market tab).
    - `KMIALLSHR` index prices are downloaded for the Market tab only (`config.CHART_INDICES`). Keep it out of
      `MARKET_INDICES`, which feeds the model's features.
- **Output goes to local files** (CSV/XLSX/TXT in `outputs/`) and the local Streamlit dashboard. No Telegram, no cloud hosting.
- **Claude runs through headless Claude Code on the owner's Claude Pro plan, not the API.**
    - The owner will not buy API credits.
    - Calls go through `claude -p` with the project skill `.claude/skills/psx-news-analyst/SKILL.md`.
    - The modes are `tag`, `outlook` and `review`.
    - `llm_api.py` exists only as an optional backend (`CLAUDE_BACKEND`).
    - Keep Claude usage lean: it looks only at focus candidates, keyword-filtered headlines, and results-season reviews.
- **Local scheduling with cron.**
    - Don't run `./schedule.sh install` or add cron jobs until the owner says so.
    - As of Dec 2026 they're still testing and will say when.
    - Don't keep asking about it.
- **Work is organised in numbered phases.**
    - Each phase gets a requirements doc first, written as a claude.ai doc.
    - Then comes implementation, a tick-off in that doc, and updates to README and ROADMAP.
- **Pre-registered adoption rules.**
    - Before any model or strategy comparison, write the rules for adopting a change, then run the test and apply the rules honestly.
    - Report results plainly, including when the simple option wins. It did in Phase 9: buying the index beat stock-picking.
- **The repo must stay private.**
    - On 9 Dec 2026 the owner chose to share the development state between their own computers through git.
    - That covers the DuckDB database, `data/calibration.json`, `outputs/` (reports, evaluation results), the holdings,
      dividends and `target.yaml` files, and `.env` if one is created.
    - Not the trained model (`data/model.joblib`): one pickled on Linux won't load on Windows (XGBoost reports
      "input stream corrupted" even on the same version), so each computer trains its own. `predict` rebuilds it if missing.
    - Never make the repo public, or push it elsewhere, without asking.
    - Anything pushed stays in the git history, so before committing a real API key in `.env`, remind the owner of that.
- **Commit the database only when it's safe.**
    - Commit `data/psx.duckdb` only when no job is writing, and run `CHECKPOINT` first. WAL files are ignored.
    - Each changed copy adds about 8 MB compressed to the history, so commit it when it matters (for example after
      the weekly run or before switching computers), not on every code commit.
    - GitHub refuses files over 100 MB. If the database nears that, move it to Git LFS or stop committing it.
- **Machine-specific files stay out of git:** `.venv`, `.idea`, `.mcp.json`, `.claude/settings.local.json`,
  `data/claude_code_status.json`, `data/model.joblib` and `outputs/logs/`.
- **Runs on Linux and Windows.** Built on Linux. Since 9 Dec 2026 it also runs natively on Windows 11 (Python 3.14,
  no WSL needed). Keep code portable: `pathlib` paths, explicit `encoding="utf-8"` (see Traps), no shell-only steps
  inside Python. The `.sh` job scripts and `schedule.sh` (cron) are Linux-only. On Windows, scheduled jobs will use
  Task Scheduler, written when the owner asks.
- **The tool gives research, not investment advice.** Keep that wording in reports. Don't tell the owner to buy or sell.

## Current state (as of 9 Dec 2026): Phases 1–9 done

Requirements docs (claude.ai), with the results recorded in each:
- Original spec: https://claude.ai/artifact/BtuKEnA7aJrM6S44LKVy95
- Phase 8 (better data, a better question, risk control): https://claude.ai/artifact/T2mKTifB1E7iKQw9emf7RK
- Phase 9 (long-term investing, 9a/9b/9c): https://claude.ai/artifact/WfWPUho3bvbAzKxdvGbnge

**Short-term model (Phase 8 setup, `config.py`)**
- **Universe:** each day's tradable list is the 100 most traded KMI All Share stocks, by 60-day median traded value, using past data only (`TRADABLE_MODE="liquid"`).
- **Model:** an XGBoost pairwise ranker (`MODEL_KIND="rank"`) on the 5-day excess return.
- **Calibration:** the score is turned into a chance to beat the market (`data/calibration.json`). The no-edge base rate is about 44%, not 50%.
- **Portfolio:** top 10, equal weight, with 50% cash while KMI-30 is below its 200-day average. Execution is the next day.
- **Results (2020–2026):**
    - rank IC about 0.08–0.10, positive in 7 of 7 years;
    - corrected 23 Dec 2026. The start day alone moves the result, so quote the median of the 5 possible start days
      and the range (`outputs/eval/start_days.csv`), never one run:
      about 27% a year at 0.4% costs (24–36%) and 16% at 0.8% costs (13–24%), worst drop about −27% (−26% to −37%);
    - KMI-30 buy and hold: about 21%, worst drop −39%. So at 0.8% costs the model does worse than the index.
    - `sharpe` is measured over the return on cash; `return_risk` is the older ratio that Phase 8's rules used.
- **Main risk:** trading costs.

**Long-term (Phase 9)**
- **Backtest of the routine** (`dca.py`: Rs 50k on 4 buy days a month, 2018–2026, price only):

  | Option | XIRR | Worst drop |
  |---|---|---|
  | Index only (KMI-30 minus 1.2% fees) | 22.1% | −50% |
  | 40% index + 60% long-term list | 19.7% | −46% |
  | 12-stock list | 17.9% | −44% |
  | 30 most traded stocks | 16.4% | −63% |

    - The 5-day tie-break didn't help.
    - So the default target is **80% ETFs (MIIETF) and 20% stocks**. The owner can change it in `data/target.yaml`.
- **Long-term list** (`longterm.py`):
    - **Must pass:** profitable in each of the last 4 years, and P/E above 0.
    - **Score:** average of four percentiles: 12-month momentum skipping the last month, low 1-year volatility, earnings yield and dividend yield.
    - **Limits:** at most about 25% per sector.
    - The fundamentals part can't be backtested yet: PSX shows only the latest 4 years.
- **Buy plan** (`buyplan.py`):
    - buys the largest gaps first, in at most 2 orders;
    - enforces a minimum order size (the broker's minimum fee makes small orders costly) and rounds to whole shares;
    - flags an ETF trading more than 1% above its iNAV, read from the PSX ETF page;
    - warns when an order is a large share of a typical day's trading.
- **Alerts** (`alerts.py`): Sharia list exits, XD/XB/XR flags, bonus shares not yet recorded, concentration, list dropouts, and ETF index changes.
- **Reviews** (`reviews.py`): when a stock that's held, pinned or on the list shows a new results period on PSX, Claude reviews it. Tracking new periods started on 8 Dec 2026.

**The owner hasn't entered real holdings yet** and is still testing. A full `main.py weekly` run takes about 11 minutes, 10 of them refreshing prices for 301 symbols.

## Open items and likely next steps

- **Speed up the weekly price refresh.** I offered, and the owner hasn't answered yet: refresh only the tradable 100, holdings and ETFs each week, and the other ~200 monthly. That would take about 4 minutes instead of 11.
- **Turnover:** lower it for the short-term picks (keep a pick until it drops out of the top 20).
- **Policy rate:** rows before June 2023 in `data/macro/policy_rate.csv` are marked "from memory - verify".
- **Dividends:** cash dividends are missing from the price history, so every backtest is price-only.
    - PSX's payouts endpoint returns 403 to scripts.
    - **Don't try to get around that.** The owner's own dividends come from `data/dividends.csv`.
- **Real ETF tracking:** unverified until dividends are logged. MIIETF has traded only since March 2024.
- **Fundamentals:** worth backtesting once a history of weekly snapshots has built up.
- **More ideas:** investor flows (NCCPL), event-day flags, and news-score features once there are about 6 months of tags.

## Setup on a new machine

The repo is `git@github.com:Hayyan-Ace/psx-predictor.git` (private).

The repo carries the database and evaluation outputs, so a fresh clone works straight away. Only the model
has to be trained on each computer (`predict`, about 30 seconds).

Linux:
```bash
git clone git@github.com:Hayyan-Ace/psx-predictor.git && cd psx-predictor
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt   # if TA-Lib won't install, install its C library first
.venv/bin/python main.py predict       # trains this computer's model (~30 s)
.venv/bin/streamlit run dashboard.py   # http://localhost:8501, with the committed data
.venv/bin/python main.py weekly        # bring the data up to date (~11 min)
```

Windows (PowerShell; Python 3.14 from python.org, where every pinned package, TA-Lib included, has a ready-made wheel):
```powershell
git clone git@github.com:Hayyan-Ace/psx-predictor.git; cd psx-predictor
py -3.14 -m venv .venv; .venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python main.py predict
.venv\Scripts\streamlit run dashboard.py
```

- **Pulling before work:** always `git pull` before working on another computer, so the database and holdings
  don't diverge. Binary files like the database can't be merged, so if both computers changed it, keep one copy
  and re-run `main.py update`.
- **Rebuilding from scratch** (if the database is missing or broken): `main.py update` (~10 min), then `evaluate`,
  `predict`, `fundamentals` and `dca`.
- **Claude Code:** it must be installed and signed in, so the Claude steps can run. On Linux it's expected at
  `~/.local/bin/claude` (`CLAUDE_CODE_BIN`, because cron has a minimal PATH). Elsewhere it's found on PATH
  (on Windows, the WinGet install).
- **Times:** the machine clock is assumed to be Pakistan time (PKT). `ingest.last_complete_day` uses PSX closing times: 15:50, and 16:50 on Fridays.

## Code map

The package is `psxpredictor/`, and `main.py` is the command line. See README for every command.

| Module | Role |
|---|---|
| `config.py` | All settings. Edit here, not in modules |
| `db.py` | DuckDB schema and helpers (`upsert`, `load_prices`) |
| `ingest.py` | psxdata download (universe, prices, ETFs), USD/PKR, ETF iNAV reader, `ca_flag`, `universe_history` |
| `features.py` | Corporate-action adjustment, indicators, market and macro features, labels, tradable list |
| `model.py` / `experiment.py` | Ranker and classifiers, walk-forward, backtest, calibration / Phase 8 comparison |
| `report.py` | Short-term scoring and outputs, prediction log, `run_daily` |
| `news.py`, `llm.py`, `claude_code.py`, `llm_api.py` | RSS feeds, Claude schemas and dispatch, Claude Code backend, API backend |
| `longterm.py` | Price panel and the long-term list (`current_list`) |
| `dca.py` | Backtest of the 4-buys-a-month routine, options A–E, with adoption rules |
| `portfolio.py` | Holdings and dividends CSVs, positions, XIRR, benchmark, history |
| `buyplan.py` | `target.yaml` settings, target weights, the buy plan |
| `fundamentals.py` | Screener snapshots, company-page financials, detection of new results periods |
| `reviews.py` / `alerts.py` | Claude results reviews / alerts and `outputs/alerts_<date>.txt` |
| `dashboard.py` | Streamlit tabs: Portfolio, Short-term picks, News, Stock, Track record, Model, Reports |

## Traps and conventions

- **DuckDB allows one writer at a time.**
    - Writers are the CLI jobs. The dashboard only opens short read-only connections through `_read`.
    - When a job holds the lock, the dashboard falls back to its last data fingerprints.
    - Never hold a connection open in the dashboard.
- **Dashboard caching:**
    - every `st.cache_data` loader takes a fingerprint token from `data_tokens()` (row counts and max dates per table, plus file modification times), so it refreshes when that data changes;
    - when adding a loader, give it the right token;
    - the price panel is an `st.cache_resource`, shared and read-only;
    - a buy plan in `session_state` is dropped when prices, holdings or settings change.
- **No look-ahead:**
    - `features.feature_columns` excludes any column starting with `fwd_`, `target` or `p_`. An earlier bug leaked future returns as a feature.
    - Liquidity ranks and tradable lists use only past data.
    - Fundamentals are snapshots of today, so they're never used in backtests.
- **Corporate actions:**
    - moves beyond the about 10% daily price limit are treated as splits or bonus issues and back-adjusted;
    - cash dividends are not adjusted;
    - the ETFs trade thinly, and one-off bad prints get mis-flagged as corporate actions (MIIETF on 26 Nov 2024,
      13 May 2025, 20 Jun 2025 and 24 Aug 2026; the June 2025 drop may be a dividend). So use raw ETF closes for
      returns, as the dashboard's `load_returns` does. Backtests use KMI-30, which has no false flags;
    - index lists append XD/XB/XR to symbols. `normalize_symbol` strips them and `ca_flag` keeps them.
- **Broken price bars:** PSX's history has bars with open, high or low stored as 0. `db.load_prices` repairs them
  (`repair_ohlc`), so read prices through it rather than with your own SQL when you need more than the close.
- **Overlapping 5-day returns:** predictions on nearby days share price moves. Never compound them at full weight;
  the track record puts 1/5 of the money behind each day.
- **psxdata quirks:**
    - it logs warnings for every flagged row, so set the `psxdata` logger to ERROR;
    - it returns rows newest first and sometimes duplicates them;
    - `fundamentals()` lists only report PDFs. Numeric figures come from scraping `dps.psx.com.pk/company/<SYM>`, with a 0.5 s pause and at most one fetch a week per company.
- **Scraping etiquette:** keep requests to PSX paced. Respect refusals (403) rather than working around them.
- **Claude Code calls:**
    - flags: `--tools "" --strict-mcp-config --no-session-persistence --json-schema …`;
    - the data goes in a `<data>` block and is treated as untrusted;
    - token use is logged to the `claude_usage` table;
    - a login expiring within 3 days is warned about in `data/claude_code_status.json` and on the News tab.
- **Testing the dashboard:**
    - use `streamlit.testing.v1.AppTest` on `dashboard.py`;
    - for sample holdings, point `config.HOLDINGS_CSV`, `DIVIDENDS_CSV` and `TARGET_FILE` at a scratch folder, and `PSX_DB_PATH` at a copy of the DB;
    - restart the running Streamlit server after changing package modules, because it caches imports.
- **Self-matching commands:** don't use `pkill -f "<pattern>"` or `pgrep -f` from a shell whose own command line contains the pattern. It matches itself.
- **Text encoding (Windows):**
    - Windows Python defaults to the cp1252 code page, which crashes on "−", Urdu and many characters in headlines
      and Claude's text.
    - Always pass `encoding="utf-8"` to `read_text`, `write_text`, `open()` in text mode and `subprocess.run(text=True)`.
    - `main.py` switches stdout and stderr to UTF-8. pandas CSV I/O is already UTF-8.

## How the owner likes to work

- Explain in plain, non-technical language with concrete numbers. Be honest about weak results and caveats.
- For each new phase, write the requirements doc first, then build. Keep the doc ticked off as steps finish.
- Ask before anything outward-facing (scheduling, pushing, creating accounts). The owner pushes to GitHub on request.
- Don't put the owner's email or personal details in requests to outside services.
