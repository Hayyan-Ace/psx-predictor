# PSX Predictor — Roadmap

Goal: a personal research tool for long-term (3-5 year) investing in Sharia-compliant PSX stocks and ETFs,
buying 3-4 times a month with a fixed budget: a buy plan for each buy day, holdings tracking, a long-term
stock list, alerts and Claude reviews of company results (Phase 9). A weekly short-term ranking (Phases 1-8)
stays as a secondary tool. Output goes to local files and a local dashboard. No auto-trading: the bot
advises, you place orders in your broker's app.

## Phase 1 — Data foundation ✅ done
- Universe: KMI-30 constituents (Sharia-compliant). Widened to KMI All Share in Phase 8.
- Daily OHLCV for every stock in the universe plus the KMI-30 and KSE-100 indices (psxdata, ~10 years).
- Macro: USD/PKR daily (SBP rate via Frankfurter), SBP policy rate (hand-maintained CSV, as SBP blocks scrapers).
- Store in a local DuckDB file (`data/psx.duckdb`); incremental updates (only fetch new days).
- Done when: `python main.py update` fills the database and re-runs in seconds.

## Phase 2 — Features and labels ✅ done
- Technical features per stock: returns over 1/5/10/20 days, RSI, MACD, Bollinger position, ATR, volume ratios, distance from moving averages.
- Market features: KMI-30 and KSE-100 returns and trend, stock return relative to the index.
- Macro features: USD/PKR change, policy rate level, days since the last rate change, rate-change direction.
- Label: does the stock's close in N days (default 5) beat today's close by more than round-trip costs (~0.4%)?
- Done when: one feature table with no future data leaking into any row.

## Phase 3 — Model and honest evaluation ✅ done (first version)
- Baseline (logistic regression) vs XGBoost classifier.
- Walk-forward evaluation: train on past years, test on the next unseen period, repeat.
- Metrics: accuracy, ROC AUC, precision of the top-ranked picks, and a simple long-only backtest after fees vs buy-and-hold KMI-30.
- Done when: an evaluation report shows whether the model beats the baselines after costs.

## Phase 4 — Daily run and outputs ✅ done (`./schedule.sh install` to schedule)
- `python main.py daily`: update data, retrain (or load model), score today, write:
  - `outputs/predictions_YYYY-MM-DD.csv` and a rolling `outputs/predictions.xlsx`
  - `outputs/report_YYYY-MM-DD.txt` (top picks, probabilities, key indicator values)
- Prediction log, so later runs record how past predictions actually turned out.
- Local scheduling with cron (Linux) at ~5:45 PM PKT on weekdays.

## Phase 5 — Dashboard ✅ done (`streamlit run dashboard.py`)
- Streamlit app (local): today's ranked list, price chart with signals, prediction track record, model metrics.

## Phase 6 — News and sentiment ✅ done (Claude Code skill, on the Claude plan)
- RSS headlines (Business Recorder latest + markets, Dawn business) stored every run; `run_news.sh` every 2 hours.
- Claude, via headless Claude Code and the `psx-news-analyst` skill: per-headline tagging (relevance, stocks,
  sector, effect, impact) and a short written daily outlook. The Claude API is an optional backend.
- Shown in the report, Excel `News` sheet and the dashboard's News tab, next to the model's picks.
- Not yet a model input: the feeds have only a few days of history. After ~6 months of collected tags,
  add news-score features and re-run the Phase 3 evaluation to check they actually help (Phase 7).

## Phase 7 — Focused Claude analysis ✅ done
- Claude analyses only the day's candidates: top 5 by probability that also beat the day's average by
  at least 0.5 percentage points (`CLAUDE_FOCUS_TOP_N`, `CLAUDE_FOCUS_MIN_EDGE_PP` in `config.py`).
  On flat days that can mean fewer stocks, or none, and then Claude is skipped entirely.
- A free keyword pre-filter in Python sends Claude only headlines that name a candidate, match a candidate's
  sector, or are market-wide (SBP, IMF, PSX, rupee, energy, ...). First day: 77 headlines -> 29.
- The outlook covers only the candidates (about 40% fewer input tokens).
- Headlines filtered out stay untagged; they are reconsidered for 4 days in case the candidates change.

## Phase 8 — Better data, a better question, risk control ✅ done
Requirements and results: https://claude.ai/artifact/T2mKTifB1E7iKQw9emf7RK
- Prices for all ~300 KMI All Share stocks; each day's tradable list = the 100 most traded (60-day median
  value, past data only), which removes most of the survivorship bias of using today's KMI-30.
- SBP policy-rate gap filled (22% peak in June 2023 was missing; 2025-2026 decisions added).
- Question changed from "will it go up?" to "will it beat the market?": XGBoost pairwise ranking model,
  calibrated into a chance to beat the market. Rank IC 0.03 -> 0.08-0.10, positive in all 7 test years.
- Portfolio: top 10 equal weight, 50% cash while KMI-30 is below its 200-day average.
- Backtest now buys at the next day's close (the report arrives after the market shuts).
- Result (2020-2026, next-day trading): 27.8% a year at 0.4% costs, 16.5% at 0.8%; worst drop -26% to -27%
  (old model -48%). Trading costs in the less-traded stocks are the main risk to the edge.

- Corrected 23 Dec 2026 (broken price bars, backtest bookkeeping, cash return in the Sharpe ratio): the median of the
  5 possible start days is about 27% a year at 0.4% costs (24-36%) and 16% at 0.8% (13-24%), against about 21% for
  KMI-30. The 27.8% above was a single run.

## Phase 9 — Long-term investing: buy-day assistant, Sharia ETFs, holdings (✅ done)
Requirements doc: https://claude.ai/artifact/WfWPUho3bvbAzKxdvGbnge
- 9a ✅ MIIETF and MZNPETF prices and live iNAV; holdings and dividends files with XIRR and a KMI-30 benchmark;
  target settings and the buy plan (largest gaps first, minimum order size, never sells); backtest of the routine;
  Portfolio tab; weekly short-term run and buy-day jobs in `schedule.sh`.
  Result (Rs 50,000 x 4 buy days a month, Jan 2018 - Dec 2026, price only): index 22.1% XIRR, worst drop -50%;
  40% index + 60% list 19.7%, -46%; 12-stock list 17.8%, -44%; 30 most traded 16.4%, -63%.
  The 5-day tie-break didn't help (19.5%). By the rules fixed in advance the default target is ETF-heavy (80%).
- 9b ✅ Weekly screener snapshots (P/E, dividend yield, index membership) and company-page financials
  (4 years + 4 quarters of sales or income, profit after tax, EPS; net margin, EPS growth) stored in DuckDB.
  Long-term list: must be profitable in each of the last 4 years with P/E > 0 (63 of the 100 most traded passed
  on 8 Dec 2026), then scored on momentum, low volatility, earnings yield and dividend yield. Falls back to
  price-only if under 60% of the pool has figures. Stock tab shows each company's financials.
  Not backtestable yet (PSX shows only the latest 4 years); history builds up from the weekly snapshots.
- 9c ✅ Alerts: a holding or pinned stock leaving the KMI All Share list (dated membership history kept from
  8 Dec 2026), XD/XB/XR flags on the index list, price gaps beyond the daily limit since purchase with no bonus
  shares recorded (market-wide crash days ignored), stock and sector concentration, held stocks dropped from
  the list, MII30/MZNPI changes, ETF price vs iNAV on buy days. Claude `review` mode: when a held, pinned or
  listed stock shows a new results period on PSX, Claude reviews it (up to 10 a run, 5 per call; about
  5k tokens a company). Shown on the Portfolio tab, the Stock tab and in `outputs/alerts_<date>.txt`.

## Later (optional)
- Lower turnover for the short-term picks (keep a pick until it drops out of the top 20).
- Investor flows (NCCPL), event-day flags (SBP decisions, budget), more macro (CPI, Brent, gold).
- News-score features once ~6 months of tagged headlines exist; keep only if the walk-forward test improves.
- Total-return data (cash dividends) for fairer long-run comparisons: PSX's payout table refuses scripts (403).

## Known limitations
- Cash dividends are missing from price history, so every backtest is price-only. Your own dividends are counted from `data/dividends.csv`.
- MIIETF has traded only since March 2024 and both ETFs trade thinly (a few lakh rupees a day): use limit orders.
- Stocks delisted or dropped from the Sharia list before today are missing from the history (some survivorship bias remains).
- Past changes in Sharia status are not tracked. 24 KMI All Share stocks return no price data from the PSX portal.
- Policy-rate rows before June 2023 are from memory and still need checking against SBP.
- Next-few-days direction is hard to predict; expect modest edge. Judge by the after-cost backtest, not accuracy alone.
