"""PSX Predictor dashboard.

    .venv/bin/streamlit run dashboard.py
"""
import json
import subprocess
import sys
import warnings
from datetime import datetime

import duckdb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import talib
from plotly.subplots import make_subplots

from psxpredictor import alerts, buyplan, config, db, features, fundamentals, llm, longterm, model, news, portfolio, reviews
from psxpredictor import report
from psxpredictor.report import EVAL_DIR, LOG_SCHEMA

warnings.filterwarnings("ignore", category=FutureWarning)
st.set_page_config(page_title="PSX Predictor", page_icon="📈", layout="wide")

# ---------- colours (validated categorical slots; dark steps for dark theme) ----------
PALETTE = {
    "light": {"model": "#257de0", "kmi30": "#f47230", "momentum": "#00b894", "equal": "#f2a600",
              "muted": "#9c9c9c", "grid": "#ececec", "text2": "#666666"},
    "dark": {"model": "#338ced", "kmi30": "#e76624", "momentum": "#00a888", "equal": "#d28e05",
             "muted": "#6b6b6b", "grid": "#2c2c2c", "text2": "#9c9c9c"},
}
try:
    MODE = "dark" if st.context.theme.type == "dark" else "light"
except Exception:
    MODE = "light"
C = PALETTE[MODE]
UP, DOWN = "#0aac23", "#dc3c3d"  # candle colours (status good/critical, paired with shape)

K = config.PORTFOLIO_TOP_K
MAIN = f"p_{config.MODEL_KIND}"
SERIES = {  # backtest column -> (label, colour key)
    MAIN: (f"Model top {K} (after costs)", "model"),
    "kmi30_hold": ("KMI-30 index, buy & hold", "kmi30"),
    "p_momentum": (f"Momentum top {K} (after costs)", "momentum"),
    "equal_weight_hold": ("All tradable stocks, equal weight", "equal"),
}
OTHER_MODELS = {"p_xgb": f"Old question: goes up? (top {K})", "p_xgb_rel": f"Beats market? classifier (top {K})",
                "p_rank": f"Ranking model (top {K})"}


def style(fig: go.Figure, height: int = 420) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    fig.update_xaxes(showgrid=False, linecolor=C["grid"])
    fig.update_yaxes(gridcolor=C["grid"], gridwidth=1, zeroline=False)
    return fig


# ---------- time periods (charts and price changes) ----------
# Prices are daily closes, so the shortest chart is 1 week. "1D" exists only as a price change (vs the previous
# session): PSX's intraday feed refuses scripts (403), and we don't work around refusals.
PERIODS = {"1W": pd.DateOffset(weeks=1), "1M": pd.DateOffset(months=1), "3M": pd.DateOffset(months=3),
           "6M": pd.DateOffset(months=6), "1Y": pd.DateOffset(years=1), "3Y": pd.DateOffset(years=3),
           "5Y": pd.DateOffset(years=5)}
CHART_PERIODS = [*PERIODS, "All"]
RETURN_PERIODS = ["1D", "1W", "1M", "1Y", "5Y"]
PERIOD_WORDS = {"1D": "1 day", "1W": "1 week", "1M": "1 month", "3M": "3 months", "6M": "6 months",
                "1Y": "1 year", "3Y": "3 years", "5Y": "5 years", "All": "all history"}
RET_COLS = {p: f"{p} %" for p in RETURN_PERIODS}   # table column names


def pick_period(where, label: str, key: str, default: str, options: list[str] = CHART_PERIODS) -> str:
    """A period selector; clicking the selected option again clears it, so fall back to the default."""
    return where.segmented_control(label, options, default=default, key=key) or default


def since(frame, period: str):
    """Rows of a date-indexed frame or series within `period` of its last date ("All" = everything)."""
    if period not in PERIODS or len(frame) == 0:
        return frame
    return frame[frame.index >= frame.index.max() - PERIODS[period]]


def trailing_returns(close: pd.DataFrame, periods: list[str] = RETURN_PERIODS) -> pd.DataFrame:
    """Price change of each column (dates x symbols) up to its latest close. 1D = vs the previous session; the
    others vs the last close on or before the same date 1 week/month/year earlier. Blank without enough history."""
    out = {}
    for sym, s in close.items():
        s = s.dropna()
        if len(s) < 2:
            continue
        end, last, r = s.index[-1], s.iloc[-1], {}
        for p in periods:
            if p == "1D":
                base = s.iloc[-2]
            else:
                cut = end - PERIODS[p]
                base = s.asof(cut) if s.index[0] <= cut else np.nan
            r[p] = last / base - 1
        out[sym] = r
    return pd.DataFrame.from_dict(out, orient="index").reindex(columns=periods)


def with_returns(table: pd.DataFrame, rets: pd.DataFrame, key: str = "symbol", at: int | None = None) -> pd.DataFrame:
    """Add the RET_COLS columns (in %) to a table, looked up by its `key` column; at = insert position."""
    add = (rets.rename(columns=RET_COLS) * 100).round(2)
    out = table.drop(columns=[c for c in RET_COLS.values() if c in table])
    vals = add.reindex(out[key].to_numpy())
    at = len(out.columns) if at is None else at
    for i, c in enumerate(RET_COLS.values()):
        out.insert(at + i, c, vals[c].to_numpy())
    return out


RET_CONFIG = {c: st.column_config.NumberColumn(c, format="%+.2f") for c in RET_COLS.values()}
RET_NOTE = ("Price changes (1D = since the previous session) are adjusted for bonus shares and splits but leave out "
            "cash dividends.")


# ---------- data loading (cached; connections closed straight away) ----------
def _read(fn):
    try:
        con = duckdb.connect(str(config.DB_PATH), read_only=True)
    except duckdb.IOException:
        st.warning("The database is busy (a data update is running). Reload in a minute.")
        st.stop()
    try:
        return fn(con)
    finally:
        con.close()


# Cache keys. Each loader takes a fingerprint of the data it reads, so a change to that data (a scheduled
# update, a news fetch, a new evaluation) makes the next page load read it again; unchanged data stays cached.
TOKEN_SQL = {
    "prices": """SELECT (SELECT max(date) FROM prices)::VARCHAR || '|' || (SELECT count(*) FROM prices)
                 || '|' || (SELECT max(as_of) FROM universe)::VARCHAR || '|' || (SELECT count(*) FROM universe)
                 || '|' || (SELECT coalesce(sum(tradable::INT), 0) FROM universe)
                 || '|' || coalesce((SELECT max(date) FROM fx)::VARCHAR, '')""",
    "log": "SELECT max(created_at)::VARCHAR || '|' || count(*) FROM prediction_log",
    "reviews": "SELECT max(created_at)::VARCHAR || '|' || count(*) FROM company_reviews",
    "fund": """SELECT (SELECT max(date) FROM screener_snapshot)::VARCHAR || '|'
               || (SELECT max(fetched_on) FROM company_stats)::VARCHAR || '|' || (SELECT count(*) FROM financials)""",
    "news": """SELECT coalesce((SELECT max(fetched_at) FROM news)::VARCHAR, '') || '|'
               || coalesce((SELECT max(tagged_at) FROM news_tags)::VARCHAR, '') || '|'
               || coalesce((SELECT max(created_at) FROM outlook)::VARCHAR, '') || '|'
               || coalesce((SELECT max(called_at) FROM claude_usage)::VARCHAR, '')""",
}


def flash(message: str) -> None:
    """Show a message after the next st.rerun() (one written before the rerun would vanish at once)."""
    st.session_state["flash"] = message


def _mtimes(*paths) -> str:
    return "|".join(f"{p.stat().st_mtime_ns}" if p.exists() else "-" for p in paths)


def data_tokens() -> dict:
    """Fingerprints of the database's contents. If the database is locked by a running update, keep the last
    known fingerprints so the page serves its cached data instead of stopping."""
    def q(con):
        out = {}
        for k, sql in TOKEN_SQL.items():
            try:
                out[k] = str(con.execute(sql).fetchone()[0])
            except duckdb.Error:   # table not created yet
                out[k] = "none"
        return out
    try:
        con = duckdb.connect(str(config.DB_PATH), read_only=True)
    except duckdb.IOException:
        if "tokens" in st.session_state:
            st.caption("A data update is running; showing the data from before it started.")
            return st.session_state["tokens"]
        st.warning("The database is busy (a data update is running). Reload in a minute.")
        st.stop()
    try:
        tok = q(con)
    finally:
        con.close()
    tok["prices"] += "|" + _mtimes(config.POLICY_RATE_CSV, model.MODEL_PATH)
    tok["eval"] = _mtimes(*(EVAL_DIR / f for f in ["meta.json", "equity.csv", "stats.csv", "yearly_returns.csv",
                                                     "metrics_by_year.csv", "oos_predictions.parquet",
                                                     "start_days.csv"]))
    tok["dca"] = _mtimes(*(EVAL_DIR / f for f in ["dca_summary.csv", "dca_windows.csv", "dca_curves.csv",
                                                    "dca_decision.json"]))
    st.session_state["tokens"] = tok
    return tok


@st.cache_data(max_entries=2, show_spinner="Building features…")
def load_features(token: str) -> pd.DataFrame:
    return _read(features.build)


@st.cache_data(max_entries=2)
def load_raw_prices(token: str) -> pd.DataFrame:
    df = _read(lambda con: db.load_prices(con))
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(max_entries=2)
def load_meta(token: str) -> tuple[dict, pd.DataFrame, float | None]:
    def q(con):
        names = dict(con.execute("SELECT symbol, name FROM universe").fetchall())
        fx = con.execute("SELECT date, usd_pkr FROM fx ORDER BY date DESC LIMIT 1").df()
        return names, fx
    names, fx = _read(q)
    return names, fx, (fx["usd_pkr"].iloc[0] if len(fx) else None)


@st.cache_data(max_entries=2)
def load_log(token: str) -> pd.DataFrame:
    def q(con):
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        if "prediction_log" not in tables:
            return pd.DataFrame()
        return con.execute("SELECT * FROM prediction_log ORDER BY date, rank").df()
    df = _read(q)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(max_entries=2)
def load_news(token: str) -> dict:
    def q(con):
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        if "news" not in tables:
            return {"headlines": pd.DataFrame(), "scores": pd.DataFrame(), "outlook": None, "usage": pd.DataFrame()}
        out = con.execute("SELECT date, text, model, created_at, focus FROM outlook ORDER BY date DESC LIMIT 1").fetchall()
        return {
            "headlines": news.recent_headlines(con, days=config.NEWS_LOOKBACK_DAYS),
            "scores": news.stock_news_scores(con),
            "outlook": out[0] if out else None,
            "usage": con.execute("""SELECT date_trunc('month', called_at) AS month, purpose,
                                    count(*) AS calls, sum(est_cost_usd) AS usd
                                    FROM claude_usage GROUP BY ALL ORDER BY month DESC""").df(),
        }
    return _read(q)


@st.cache_data(max_entries=2)
def load_eval(token: str) -> dict | None:
    if not (EVAL_DIR / "meta.json").exists() or not (EVAL_DIR / "metrics_by_year.csv").exists():
        return None   # none yet, or written by the pre-Phase 8 evaluation
    return {
        "meta": json.loads((EVAL_DIR / "meta.json").read_text(encoding="utf-8")),
        "equity": pd.read_csv(EVAL_DIR / "equity.csv", index_col=0, parse_dates=True),
        "stats": pd.read_csv(EVAL_DIR / "stats.csv", index_col=0),
        "yearly": pd.read_csv(EVAL_DIR / "yearly_returns.csv", index_col=0),
        "by_year": pd.read_csv(EVAL_DIR / "metrics_by_year.csv", index_col=0),
        "oos": pd.read_parquet(EVAL_DIR / "oos_predictions.parquet"),
        "start_days": (pd.read_csv(EVAL_DIR / "start_days.csv", index_col=0)
                       if (EVAL_DIR / "start_days.csv").exists() else None),
    }


def run_cli(*args: str, takes: str) -> None:
    with st.spinner(f"Running `main.py {' '.join(args)}`: about {takes}. Keep this page open."):
        res = subprocess.run([sys.executable, str(config.ROOT / "main.py"), *args], cwd=config.ROOT,
                             capture_output=True, text=True, encoding="utf-8", errors="replace")
    st.cache_data.clear()
    if res.returncode == 0:
        st.success("Done. Page data refreshed.")
    else:
        st.error("The run failed; last lines of its log:")
        st.code("\n".join((res.stdout + res.stderr).splitlines()[-25:]))


# ---------- sidebar ----------
with st.sidebar:
    st.header("PSX Predictor")
    st.caption("**Portfolio**: long-term buy plan and holdings (Sharia ETFs + stocks).  \n"
               f"**Short-term picks**: which of {report.universe_label()} beat the market over "
               f"{config.HORIZON} trading days (weekly run).")
    if st.button("Update data & predict", type="primary", width="stretch",
                 help="Downloads the latest prices for about 300 stocks (paced, so it takes about 11 minutes), "
                      "then rebuilds the ranking, news and outlook."):
        run_cli("daily", takes="11 minutes")
    if st.button("Re-run routine backtest", width="stretch"):
        run_cli("dca", takes="1 minute")
    if st.button("Re-run evaluation", width="stretch"):
        run_cli("evaluate", takes="2 minutes")
    if st.button("Reload page data", width="stretch"):
        st.cache_data.clear()
        st.cache_resource.clear()
    st.divider()
    st.caption("Not investment advice. The model's edge is small and unproven live; "
               "check news and results before acting.")

if not config.DB_PATH.exists():
    st.info("No data yet. Click **Update data & predict** in the sidebar.")
    st.stop()

TOK = data_tokens()
df = load_features(TOK["prices"])
raw = load_raw_prices(TOK["prices"])
names, fx, usd_pkr = load_meta(TOK["prices"])
plog = load_log(TOK["log"])
ev = load_eval(TOK["eval"])
nws = load_news(TOK["news"])

latest = df["date"].max()
today = df[df["date"] == latest].copy()

# today's probabilities: the logged run for the latest date, else score with the saved model
logged = plog[plog["date"] == latest] if not plog.empty else pd.DataFrame()
if not logged.empty:
    today = today.merge(logged[["symbol", "prob_up", "rank"]], on="symbol")
    trained_through = logged["trained_through"].iloc[0]
    cash = report.cash_share(today)
    today["weight"] = np.where(today["rank"] <= K, (1 - cash) / K, 0.0)
elif model.MODEL_PATH.exists():
    today = report.predict_latest(df)
    trained_through = today["trained_through"].iloc[0]
    cash = report.cash_share(today)
else:
    st.info("No model yet. Click **Update data & predict** in the sidebar.")
    st.stop()
today = today.sort_values("rank")

if "flash" in st.session_state:
    st.success(st.session_state.pop("flash"))
data_age = (pd.Timestamp.now().normalize() - latest).days
if data_age > buyplan.PRICE_STALE_DAYS:
    st.warning(f"Prices are {data_age} days old (last close {latest:%d %b %Y}). Rankings, holdings values and buy "
               "plans use those prices. Click **Update data & predict** in the sidebar before acting.", icon="🕒")

tab_port, tab_market, tab_today, tab_news, tab_stock, tab_track, tab_model, tab_reports = st.tabs(
    ["Portfolio", "Market", "Short-term picks", "News", "Stock", "Track record", "Model", "Reports"])

# ================= PORTFOLIO (Phase 9: long-term, buy 3-4 times a month) =================
@st.cache_resource(max_entries=1, show_spinner="Loading prices for the long-term list…")
def load_panel(token: str) -> longterm.Panel:
    """Shared, read-only price panel; rebuilt when the prices fingerprint changes (one copy kept)."""
    return longterm.load_panel()


@st.cache_data(max_entries=2, show_spinner="Working out price changes…")
def load_returns(token: str) -> pd.DataFrame:
    """1D/1W/1M/1Y/5Y price changes: stocks from the bonus/split-adjusted panel; indices and ETFs from raw closes.
    Neither has bonus issues or splits, and the ETFs' thin trading leaves one-off bad prints (MIIETF 18.68 on
    24 Aug 2026, back to 16.72 the next day) that the split detector would mistake for corporate actions."""
    unadjusted = config.MARKET_INDICES + config.CHART_INDICES + config.SHARIA_ETFS
    close = load_panel(token).close.drop(columns=unadjusted, errors="ignore")
    r = raw[raw["symbol"].isin(unadjusted)].pivot(index="date", columns="symbol", values="close")
    return pd.concat([trailing_returns(close), trailing_returns(r.sort_index())])


@st.cache_data(max_entries=4, show_spinner="Scoring the long-term list…")
def load_longterm(token: str, fund_token: str, n: int, max_sector: float, excluded: tuple,
                  pinned: tuple) -> pd.DataFrame:
    return longterm.current_list(load_panel(token), n, max_sector, set(excluded), load_fund(fund_token), list(pinned))


@st.cache_data(max_entries=2)
def load_fund(token: str) -> pd.DataFrame:
    return _read(fundamentals.latest)


@st.cache_data(max_entries=4)
def load_target(token: str, fund_token: str, settings_text: str) -> pd.Series:
    """Target weights for the current settings and data (settings_text keys the cache to the file's content)."""
    try:
        return buyplan.target_weights(buyplan.load_settings(), load_panel(token), set(load_meta(token)[0]),
                                      load_fund(fund_token))[0]
    except ValueError:      # settings that leave nothing to buy; making a plan explains it
        return pd.Series(dtype=float)


@st.cache_data(max_entries=8)
def load_company(token: str, symbol: str) -> dict:
    return _read(lambda con: fundamentals.company_tables(con, symbol))


@st.cache_data(max_entries=2)
def load_reviews(token: str) -> pd.DataFrame:
    return _read(lambda con: reviews.recent(con, days=365))


@st.cache_data(max_entries=4)
def load_alerts(token: str, fund_token: str, review_token: str, files: str) -> list:
    """Alerts for the current data, holdings and settings (files = their modification times)."""
    tw = load_target(token, fund_token, config.TARGET_FILE.read_text(encoding="utf-8"))
    return _read(lambda con: alerts.check(con, buyplan.load_settings(), tw))


@st.cache_data(max_entries=2)
def load_dca(token: str) -> dict | None:
    d = EVAL_DIR
    if not (d / "dca_summary.csv").exists():
        return None
    return {"summary": pd.read_csv(d / "dca_summary.csv", index_col=0),
            "windows": pd.read_csv(d / "dca_windows.csv", index_col=0),
            "curves": pd.read_csv(d / "dca_curves.csv", index_col=0, parse_dates=True),
            "decision": json.loads((d / "dca_decision.json").read_text(encoding="utf-8"))}


DCA_LABELS = {"A": "A. Index (KMI-30 minus ETF fees)", "B": "B. 30 most traded stocks",
              "C": "C. Long-term list (12 stocks)", "D": "D. 40% index + 60% list", "E": "E. D + 5-day tie-break"}
DCA_COLOURS = {"A": "kmi30", "B": "equal", "C": "momentum", "D": "model"}

with tab_port:
    settings = buyplan.load_settings()
    etf_names = ", ".join(k for k, v in settings["core_etfs"].items() if v > 0)
    target_line = (f"**{settings['core_share']:.0%} Sharia ETFs** ({etf_names}) and "
                   f"**{1 - settings['core_share']:.0%} stocks** "
                   f"({'the long-term list' if settings['stocks'] == 'auto' else 'your list'}, "
                   f"{settings['n_stocks']} names)")
    try:
        summ = _read(portfolio.summary)
        hist = _read(portfolio.history)
        holdings_error = None
    except Exception as e:  # a malformed CSV row shouldn't break the page
        summ, hist, holdings_error = {"empty": True, "positions": pd.DataFrame()}, pd.DataFrame(), e
    try:
        al = load_alerts(TOK["prices"], TOK["fund"], TOK["reviews"],
                         _mtimes(config.HOLDINGS_CSV, config.TARGET_FILE, config.DIVIDENDS_CSV))
    except Exception as e:
        al = []
        st.error(f"Couldn't check your alerts: {e}")
    n_action = sum(a.level == "action" for a in al)

    st.subheader("Long-term portfolio")
    st.caption(f"Target: {target_line}. Never sells: each buy day's money fills the biggest gaps. "
               + ("No holdings recorded yet." if summ.get("empty") else
                  f"Holdings worth Rs {summ['value']:,.0f} (prices of {summ['as_of']:%d %b %Y})."))
    if n_action:
        st.warning(f"{n_action} alert{'s' if n_action > 1 else ''} need{'' if n_action > 1 else 's'} action: "
                   "see **Buy day**.", icon="⚠️")

    sub_buy, sub_hold, sub_list, sub_strat = st.tabs(["🛒 Buy day", "📊 Holdings", "📋 Stock list", "🎯 Strategy"])

    # ---------------- Buy day: everything needed to act today, nothing else ----------------
    with sub_buy:
        if al:
            with st.expander(f"Alerts: {n_action} need action, {len(al) - n_action} for information",
                             expanded=bool(n_action)):
                for a in sorted(al, key=lambda a: a.level != "action"):
                    (st.warning if a.level == "action" else st.info)(a.message,
                                                                     icon="⚠️" if a.level == "action" else "ℹ️")
        elif holdings_error is None:
            st.success("No alerts.", icon="✅")

        with st.container(border=True):
            st.markdown("**1. Make the plan**")
            st.caption(f"Aims your holdings at the target: {target_line}. Change it in **Strategy**.")
            c1, c2, c3 = st.columns([2, 3, 2], vertical_alignment="bottom")
            budget = c1.number_input("Budget for this buy day (Rs)", min_value=1000, step=5000,
                                     value=max(1000, int(settings["budget"])))
            live = c2.checkbox("Read live ETF price and iNAV from PSX", value=True,
                               help="Checks the ETF isn't trading more than "
                                    f"{settings['etf_max_premium']:.0%} above the value of what it holds.")
            # a plan is tied to the data, holdings and settings it was made from
            plan_key = (TOK["prices"], TOK["fund"], _mtimes(config.HOLDINGS_CSV, config.TARGET_FILE))
            if c3.button("Make buy plan", type="primary", width="stretch"):
                try:
                    st.session_state["plan"] = buyplan.build(budget, live_etf=live, panel=load_panel(TOK["prices"]))
                    st.session_state["plan_key"] = plan_key
                except duckdb.IOException:
                    st.warning("The database is busy (a data update is running). Try again in a minute.")
                except Exception as e:
                    st.session_state.pop("plan", None)
                    st.error(f"Couldn't make a plan: {e}")
            if "plan" in st.session_state and st.session_state.get("plan_key") != plan_key:
                st.session_state.pop("plan")
                st.info("Prices, holdings or settings changed since the last plan. Click **Make buy plan** again.")
            elif "plan" in st.session_state and st.session_state["plan"]["budget"] != budget:
                st.info(f"The plan below is for Rs {st.session_state['plan']['budget']:,.0f}. Click **Make buy "
                        "plan** to use the new budget.")

        plan = st.session_state.get("plan")
        with st.container(border=True):
            st.markdown("**2. Place the orders** with your broker")
            if not plan:
                st.caption("Make a plan first.")
            else:
                shown = {a.message for a in al}
                for a in plan["alerts"]:
                    if a not in shown:   # e.g. the ETF price vs iNAV check made with live prices
                        st.warning(a)
                if plan["orders"].empty:
                    st.info("No orders: the budget is too small for one share of the most underweight holding.")
                else:
                    o = plan["orders"]
                    k = st.columns(4)
                    k[0].metric("To invest", f"Rs {o['amount'].sum():,.0f}", f"of Rs {plan['budget']:,.0f}",
                                delta_color="off", delta_arrow="off")
                    k[1].metric("Estimated fees", f"Rs {o['est_fees'].sum():,.0f}")
                    k[2].metric("Left over", f"Rs {plan['leftover']:,.0f}",
                                help="Carried to the next buy day: whole shares only, and orders below "
                                     f"Rs {settings['min_order']:,.0f} cost too much in minimum fees.")
                    k[3].metric("Orders", len(o))
                    st.dataframe(o, hide_index=True, width="stretch",
                                 column_config={"shares": st.column_config.NumberColumn(format="%,d"),
                                                "target_%": st.column_config.NumberColumn("target %", format="%.1f"),
                                                "now_%": st.column_config.NumberColumn("now %", format="%.1f"),
                                                "amount": st.column_config.NumberColumn("amount (Rs)", format="%,d"),
                                                "est_fees": st.column_config.NumberColumn("fees (Rs)", format="%,d"),
                                                "price": st.column_config.NumberColumn(format="%.2f")})
                    st.caption(f"Prices: close of {plan['price_date']} (ETFs: live if available). Use limit orders "
                               "and check the live price first.")
                d1, d2, _ = st.columns([1, 1, 3])
                d1.download_button("Plan (.txt)", buyplan.to_text(plan), file_name=f"buyplan_{plan['date']}.txt",
                                   width="stretch")
                if d2.button("Save to outputs/", width="stretch"):
                    p = buyplan.write(plan)
                    st.success(f"Saved {p['txt'].name} and {p['csv'].name}")
                with st.expander("Target vs holdings after these orders"):
                    st.dataframe(plan["weights"].rename(columns=lambda c: c.replace("_%", " %")), width="stretch",
                                 column_config={c: st.column_config.NumberColumn(format="%.1f")
                                                for c in ["target %", "now %", "after %"]})

        with st.container(border=True):
            st.markdown("**3. Record what you bought**")
            st.caption("Add the fills from your broker's contract note under **Holdings → Record trades and "
                       "dividends**, so the next plan starts from what you really own.")

    # ---------------- Holdings: how the portfolio is doing ----------------
    with sub_hold:
        if holdings_error is not None:
            st.error(f"Couldn't read your holdings files: {holdings_error}")
        if summ.get("empty"):
            st.info("No trades recorded yet. Add them below (or edit `data/holdings.csv`).")
        else:
            fmt = lambda x: "—" if pd.isna(x) else f"{x:.1%}"
            k = st.columns(4)
            k[0].metric("Value", f"Rs {summ['value']:,.0f}", f"Rs {summ['gain']:+,.0f} incl. dividends")
            k[1].metric("Net money put in", f"Rs {summ['net_invested']:,.0f}",
                        f"dividends Rs {summ['dividends']:,.0f}", delta_color="off", delta_arrow="off")
            k[2].metric("Your return (XIRR)", fmt(summ["xirr_with_dividends"]),
                        f"price only {fmt(summ['xirr_price_only'])}", delta_color="off", delta_arrow="off",
                        help="Annual return that accounts for when each rupee went in. Blank under a month of history.")
            if "benchmark_xirr" in summ:
                k[3].metric("Same rupees in KMI-30", fmt(summ["benchmark_xirr"]),
                            f"Rs {summ['benchmark_value']:,.0f} now", delta_color="off", delta_arrow="off",
                            help="Your net cash flows, on the same dates, into KMI-30 minus 1.2% a year of ETF fees. "
                                 "Price only: an ETF's dividends would add to it.")
            if summ["realised"]:
                st.caption(f"The gain includes Rs {summ['realised']:+,.0f} already realised by selling.")
            if summ["unpriced"]:
                st.warning(f"No stored price for {', '.join(summ['unpriced'])}, so it counts as Rs 0 here. "
                           "Check the symbol's spelling, or update the data.")
            left, right = st.columns([3, 2])
            with left:
                st.markdown("**Value vs money put in**")
                if not hist.empty:
                    hp = pick_period(st, "Period", "hold_period", "All")
                    h = since(hist, hp)
                    f = go.Figure()
                    f.add_trace(go.Scatter(x=h.index, y=h["net_invested"], name="Net money put in",
                                           line=dict(color=C["muted"], width=2, shape="hv", dash="dot"),
                                           hovertemplate="Rs %{y:,.0f}"))
                    f.add_trace(go.Scatter(x=h.index, y=h["value"], name="Value",
                                           line=dict(color=C["model"], width=2), hovertemplate="Rs %{y:,.0f}"))
                    f.update_yaxes(tickprefix="Rs ", tickformat="~s")
                    st.plotly_chart(style(f, 320), width="stretch")
                    if len(h) >= 2:
                        dv = h["value"].iloc[-1] - h["value"].iloc[0]
                        dn = h["net_invested"].iloc[-1] - h["net_invested"].iloc[0]
                        st.caption(f"Over {PERIOD_WORDS[hp]} (from {h.index[0]:%d %b %Y}): value {dv:+,.0f} Rs, "
                                   f"of which new money {dn:+,.0f} Rs and market moves {dv - dn:+,.0f} Rs (price "
                                   f"only, dividends not included). Your return as a yearly rate is the XIRR above.")
            with right:
                st.markdown("**Allocation: now vs target**")
                pos = summ["positions"]
                tw = load_target(TOK["prices"], TOK["fund"], config.TARGET_FILE.read_text(encoding="utf-8"))
                alloc = pd.DataFrame({"now": pos.set_index("symbol")["weight"]}).join(
                    tw.rename("target"), how="outer").fillna(0).sort_values("target")
                f = go.Figure()
                f.add_trace(go.Bar(y=alloc.index, x=alloc["target"] * 100, name="Target", orientation="h",
                                   marker_color=C["muted"], hovertemplate="%{x:.1f}%"))
                f.add_trace(go.Bar(y=alloc.index, x=alloc["now"] * 100, name="Now", orientation="h",
                                   marker_color=C["model"], hovertemplate="%{x:.1f}%"))
                f.update_layout(barmode="group", bargap=0.3, bargroupgap=0.1)
                f.update_xaxes(ticksuffix="%")
                f.update_layout(hovermode="y unified")
                st.plotly_chart(style(f, max(260, 26 * len(alloc) + 80)), width="stretch",
                                config={"displayModeBar": False})
            st.markdown("**Positions**")
            st.dataframe(with_returns(pos.drop(columns="is_etf"), load_returns(TOK["prices"])), hide_index=True, width="stretch",
                         column_config={"weight": st.column_config.NumberColumn(format="percent"),
                                        "quantity": st.column_config.NumberColumn("shares", format="%,.0f"),
                                        "avg_cost": st.column_config.NumberColumn(
                                            "avg cost", format="%.2f", help="Average cost of the shares you still "
                                            "hold, fees included. Selling doesn't change it."),
                                        "close": st.column_config.NumberColumn(format="%.2f"),
                                        "price_date": st.column_config.DateColumn("price date", format="D MMM YYYY"),
                                        "gain_pct": st.column_config.NumberColumn("gain %", format="percent"),
                                        "value": st.column_config.NumberColumn(format="%,.0f"),
                                        "cost": st.column_config.NumberColumn(format="%,.0f"),
                                        "gain": st.column_config.NumberColumn(format="%,.0f")} | RET_CONFIG)
            st.caption(RET_NOTE)

        with st.expander("Record trades and dividends", expanded=summ.get("empty", True)):
            st.caption("Buys: positive quantity; sells: negative; bonus shares: a row with price 0. Fees in rupees "
                       "(commission + taxes from your broker's contract note). Saved to `data/holdings.csv` and "
                       "`data/dividends.csv`.")
            try:
                trades, divs = portfolio.load_trades(), portfolio.load_dividends()
            except Exception as e:   # editing here would overwrite a file we couldn't read
                trades = divs = None
                st.error(f"Fix `data/holdings.csv` or `data/dividends.csv` by hand first: {e}")
            if trades is not None:
                st.markdown("**Trades**")
                trades["date"] = pd.to_datetime(trades["date"]).dt.date
                ed = st.data_editor(trades, num_rows="dynamic", width="stretch", key="ed_trades",
                                    column_config={"date": st.column_config.DateColumn(required=True),
                                                   "symbol": st.column_config.TextColumn(required=True),
                                                   "quantity": st.column_config.NumberColumn("shares", required=True),
                                                   "price": st.column_config.NumberColumn(required=True, min_value=0,
                                                                                          format="%.2f"),
                                                   "fees": st.column_config.NumberColumn("fees (Rs)", min_value=0,
                                                                                         format="%.0f")})
                if st.button("Save trades"):
                    ed = ed.dropna(how="all")
                    problems = portfolio.check_trades(ed)
                    if problems:
                        st.error("Not saved:\n" + "\n".join(f"- {x}" for x in problems))
                    else:
                        ed["symbol"] = ed["symbol"].str.strip().str.upper()
                        ed.fillna({"fees": 0, "note": ""}).to_csv(config.HOLDINGS_CSV, index=False)
                        unknown = sorted(set(ed["symbol"]) - set(raw["symbol"].unique()))
                        flash(f"Saved {len(ed)} trade(s)." + (f" Check the spelling of {', '.join(unknown)}: no "
                                                              "prices are stored for it." if unknown else ""))
                        st.rerun()
                st.markdown("**Dividends received**")
                divs["date"] = pd.to_datetime(divs["date"]).dt.date
                ed2 = st.data_editor(divs, num_rows="dynamic", width="stretch", key="ed_divs",
                                     column_config={"date": st.column_config.DateColumn(required=True),
                                                    "symbol": st.column_config.TextColumn(required=True),
                                                    "amount": st.column_config.NumberColumn(
                                                        "amount (Rs, after tax)", required=True, min_value=0),
                                                    "purification": st.column_config.NumberColumn(
                                                        "purification (Rs)", min_value=0)})
                if st.button("Save dividends"):
                    ed2 = ed2.dropna(how="all")
                    problems = portfolio.check_dividends(ed2)
                    if problems:
                        st.error("Not saved:\n" + "\n".join(f"- {x}" for x in problems))
                    else:
                        ed2["symbol"] = ed2["symbol"].str.strip().str.upper()
                        ed2.fillna({"purification": 0, "note": ""}).to_csv(config.DIVIDENDS_CSV, index=False)
                        flash(f"Saved {len(ed2)} dividend(s).")
                        st.rerun()

    # ---------------- Stock list: the candidates for the stock part ----------------
    with sub_list:
        lt = load_longterm(TOK["prices"], TOK["fund"], settings["n_stocks"], settings["max_sector_weight"],
                           tuple(x.upper() for x in settings["excluded"]),
                           tuple(x.upper() for x in settings["pinned"]))
        basis = lt["basis"].iloc[0] if len(lt) else "price only"
        st.markdown(f"**Long-term stock list**: the stock part of your target "
                    f"({1 - settings['core_share']:.0%}) picks the top {settings['n_stocks']} marked *selected*"
                    + (" (you've set your own list in Strategy, so this is for reference)."
                       if settings["stocks"] != "auto" else "."))
        rule = (f"at most {longterm.max_per_sector(settings['n_stocks'], settings['max_sector_weight'])} names per "
                "sector. The routine backtest (Strategy) used the price part only: PSX shows just the last 4 years "
                "of figures.")
        if basis == "price + fundamentals":
            st.caption("Among the 100 most traded KMI All Share stocks. **Must pass:** profitable in each of the last "
                       "4 years and a positive P/E. **Score:** average of four percentiles among those that pass: "
                       "12-month momentum (skipping the last month), low 1-year volatility, earnings yield (1 / P/E) "
                       "and dividend yield; " + rule)
        else:
            st.caption(f"Scored on **{basis}**: 12-month momentum and low 1-year volatility among the 100 most "
                       "traded KMI All Share stocks; " + rule
                       + " Run `python main.py fundamentals` to add the company checks.")
        show = lt.head(30).assign(name=lambda d: d["symbol"].map(names))
        cols = ["symbol", "name", "sector", "selected", "score", "momentum_12_1", "volatility_1y"]
        cols += [c for c in ["pe", "dividend_yield", "check"] if c in show]
        st.dataframe(with_returns(show[cols], load_returns(TOK["prices"])), hide_index=True, width="stretch",
                     column_config={"momentum_12_1": st.column_config.NumberColumn("12-1m momentum", format="percent"),
                                    "volatility_1y": st.column_config.NumberColumn("1y volatility", format="percent"),
                                    "score": st.column_config.NumberColumn(format="%.2f"),
                                    "pe": st.column_config.NumberColumn("P/E", format="%.1f"),
                                    "dividend_yield": st.column_config.NumberColumn("dividend yield", format="percent"),
                                    "check": st.column_config.TextColumn("company check")} | RET_CONFIG)
        st.caption(RET_NOTE)
        if "check" in lt:
            failed = lt[lt["check"] != "pass"]
            if len(failed):
                with st.expander(f"Stocks that failed the company check ({len(failed)})"):
                    st.dataframe(failed.assign(name=lambda d: d["symbol"].map(names))[
                        ["symbol", "name", "sector", "check", "pe", "momentum_12_1"]], hide_index=True,
                        width="stretch",
                        column_config={"momentum_12_1": st.column_config.NumberColumn("12-1m momentum",
                                                                                      format="percent"),
                                       "pe": st.column_config.NumberColumn("P/E", format="%.1f")})

        rvs = load_reviews(TOK["reviews"])
        st.markdown(f"**Company reviews by Claude** ({len(rvs)} in the last year)")
        if rvs.empty:
            st.caption("None yet. When a stock you hold, pin or have on the list posts new results on PSX, the weekly "
                       "run asks Claude for a short review (`python main.py alerts`). To review one now: "
                       "`python main.py review --symbol MEBL`.")
        else:
            for r in rvs.itertuples():
                with st.expander(f"{r.symbol}: {r.period} results ({r.created_at:%d %b %Y})"
                                 + ("  ⚠️ decision needed" if r.decision_needed else ""),
                                 expanded=bool(r.decision_needed)):
                    st.markdown(r.summary)
                    items = [f"- {c}" for c in (r.changes if r.changes is not None else [])]
                    items += [f"- ⚠️ {c}" for c in (r.red_flags if r.red_flags is not None else [])]
                    if items:
                        st.markdown("\n".join(items))
                    st.caption(r.note)

    # ---------------- Strategy: the target, and the evidence behind it ----------------
    with sub_strat:
        st.markdown("**Your target**")
        stock_src = ("the long-term list" if settings["stocks"] == "auto"
                     else "your own list: " + ", ".join(settings["stocks"]))
        etf_sum = sum(settings["core_etfs"].values()) or 1
        st.markdown(
            f"- **{settings['core_share']:.0%} in Sharia ETFs**, split "
            + ", ".join(f"{k} {v / etf_sum:.0%}" for k, v in settings["core_etfs"].items()) + "\n"
            f"- **{1 - settings['core_share']:.0%} in {settings['n_stocks']} stocks** from {stock_src}; at most "
            f"{settings['max_stock_weight']:.0%} in one stock and {settings['max_sector_weight']:.0%} in one sector"
            + (f"; always include {', '.join(settings['pinned'])}" if settings["pinned"] else "")
            + (f"; never buy {', '.join(settings['excluded'])}" if settings["excluded"] else "") + "\n"
            f"- **Each buy day:** default budget Rs {settings['budget']:,.0f}, at most {settings['orders_per_buy']} "
            f"orders, none under Rs {settings['min_order']:,.0f}. Never sells.")
        with st.expander("Edit the target settings (data/target.yaml)"):
            txt = st.text_area("Settings", config.TARGET_FILE.read_text(encoding="utf-8"), height=420,
                               label_visibility="collapsed")
            if st.button("Save settings"):
                import yaml
                try:
                    problems = buyplan.check_settings(yaml.safe_load(txt))
                except yaml.YAMLError as e:
                    problems = [f"The file isn't valid: {e}"]
                if problems:
                    st.error("Not saved:\n" + "\n".join(f"- {x}" for x in problems))
                else:
                    config.TARGET_FILE.write_text(txt, encoding="utf-8")
                    st.session_state.pop("plan", None)
                    flash("Settings saved.")
                    st.rerun()

        dres = load_dca(TOK["dca"])
        st.markdown("**Why this target: backtest of your routine**")
        if not dres:
            st.info("Not run yet: `python main.py dca`.")
        else:
            sm, dec = dres["summary"], dres["decision"]
            st.caption(f"Rs {dec['settings']['budget']:,.0f} on 4 buy days a month, "
                       f"{pd.Timestamp(sm['start'].iloc[0]):%b %Y} to {pd.Timestamp(sm['end'].iloc[0]):%b %Y}, never "
                       "selling; fees per order; prices exclude cash dividends for every option; stock lists use "
                       "today's KMI All Share members (flatters the stock options slightly).")
            win = "the index alone (A)" if dec["default"] == "A" else DCA_LABELS[dec["default"]]
            st.markdown(f"**Result:** by the rules fixed in advance, the default is **{win}**. "
                        f"The 5-day tie-break {'helped' if dec['tie_break'] else 'did not help'}.")
            dp = pick_period(st, "Period", "dca_period", "All")
            cv = since(dres["curves"], dp)
            if dp != "All":
                st.caption(f"Showing the last {PERIOD_WORDS[dp]} of the backtest. The table below covers the whole "
                           "period.")
            f = go.Figure()
            f.add_trace(go.Scatter(x=cv.index, y=cv["invested"], name="Money put in",
                                   line=dict(color=C["muted"], width=2, dash="dot"), hovertemplate="Rs %{y:,.0f}"))
            for o_, ck in DCA_COLOURS.items():
                f.add_trace(go.Scatter(x=cv.index, y=cv[o_], name=DCA_LABELS[o_], line=dict(color=C[ck], width=2),
                                       hovertemplate="Rs %{y:,.0f}"))
            f.update_yaxes(tickprefix="Rs ", tickformat="~s")
            st.plotly_chart(style(f, 400), width="stretch")
            tbl = sm[["xirr", "value_per_rupee", "worst_drop", "orders", "fees_pct"]].rename(index=DCA_LABELS)
            st.dataframe(tbl, width="stretch",
                         column_config={"xirr": st.column_config.NumberColumn("XIRR", format="percent"),
                                        "value_per_rupee": st.column_config.NumberColumn("value per rupee",
                                                                                         format="%.2f"),
                                        "worst_drop": st.column_config.NumberColumn("worst drop", format="percent"),
                                        "fees_pct": st.column_config.NumberColumn("fees", format="percent")})
            with st.expander("XIRR in each 3-year window"):
                st.dataframe(dres["windows"].rename(columns=DCA_LABELS), width="stretch",
                             column_config={v: st.column_config.NumberColumn(format="percent")
                                            for v in DCA_LABELS.values()})


# ================= MARKET: the Sharia indices and the ETFs that track them =================
# ETFs listed on PSX, checked 9 Dec 2026 against each ETF's index holdings vs the KMI All Share list.
PSX_ETFS = pd.DataFrame([
    ("MIIETF", "Mahaana", "MII30, 30 stocks", "Yes: Islamic ETF, all 30 holdings Sharia-compliant"),
    ("MZNPETF", "Al Meezan", "MZNPI, 12 stocks", "Yes: Islamic ETF, all 12 holdings Sharia-compliant"),
    ("ACIETF", "Alfalah", "Alfalah Consumer Index, 20 stocks", "No: holds NATF (about 4%); not an Islamic fund"),
    ("JSMFETF", "JS Investments", "JS Momentum Factor, 10 stocks", "No: holds PIAHCLA and WTL (about 6%)"),
    ("NITGETF", "NIT", "NIT Pakistan Gateway, 11 stocks", "No: holds HBL, MCB, UBL (about 25%)"),
    ("NBPGETF", "NBP Funds", "NBP Pakistan Growth, 15 stocks", "No: holds 5 conventional banks (about 27%)"),
    ("UBLPETF", "UBL Funds", "UBL Pakistan Enterprise, 9 stocks", "No: holds HBL, NBP, UBL (about 27%)"),
    ("JSGBETF", "JS Investments", "JS Global Banking, 8 stocks", "No: 7 conventional banks (about 86%)"),
    ("HBLTETF", "HBL Funds", "HBL Total Treasury", "No: government treasury bills (interest)"),
], columns=["ETF", "Manager", "Tracks", "Sharia-compliant?"])

with tab_market:
    MKT_SERIES = {"KMIALLSHR": "KMI All Share: all ~297 Sharia stocks", "KMI30": "KMI-30: 30 largest Sharia stocks",
                  "KSE100": "KSE-100: conventional market, for comparison",
                  "MIIETF": "MIIETF (Mahaana, tracks MII30)", "MZNPETF": "MZNPETF (Meezan, tracks MZNPI)"}
    MKT_COLOURS = {"KMIALLSHR": "model", "KMI30": "kmi30", "KSE100": "equal", "MIIETF": "momentum",
                   "MZNPETF": "text2"}
    have = set(raw["symbol"].unique())
    avail = [s for s in MKT_SERIES if s in have]
    short = lambda s: config.INDEX_LABELS.get(s, s)
    st.subheader("Sharia market")
    if "KMIALLSHR" not in have:
        st.info("KMI All Share history isn't downloaded yet: run `python main.py update`.")
    c1, c2 = st.columns([3, 2])
    pick = c1.multiselect("Show", avail, default=[s for s in ["KMIALLSHR", "KMI30"] if s in avail],
                          format_func=lambda s: MKT_SERIES[s], key="mkt_series")
    mper = pick_period(c2, "Period", "mkt_chart_period", "1Y")
    if not pick:
        st.caption("Pick at least one index or ETF.")
    else:
        piv = since(raw[raw["symbol"].isin(pick)].pivot(index="date", columns="symbol", values="close")
                    .sort_index()[pick], mper)
        tiles = st.columns(len(pick))
        for t_, s in zip(tiles, pick):
            v = piv[s].dropna()
            chg = v.iloc[-1] / v.iloc[0] - 1 if len(v) >= 2 else np.nan
            t_.metric(short(s), f"{v.iloc[-1]:,.2f}" if s in config.SHARIA_ETFS else f"{v.iloc[-1]:,.0f}",
                      f"{chg:+.1%} over {PERIOD_WORDS[mper]}" if pd.notna(chg) else None,
                      help=f"From {v.index[0]:%d %b %Y} to {v.index[-1]:%d %b %Y}." if len(v) else None)
        f = go.Figure()
        compare = len(pick) > 1
        for s in pick:
            v = piv[s].dropna()
            y = (v / v.iloc[0] - 1) * 100 if compare else v
            f.add_trace(go.Scatter(x=v.index, y=y, name=short(s), line=dict(color=C[MKT_COLOURS[s]], width=2),
                                   hovertemplate="%{y:+.1f}%" if compare else "%{y:,.2f}"))
        if compare:
            f.update_yaxes(ticksuffix="%", zeroline=True, zerolinecolor=C["muted"], zerolinewidth=1)
        f.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
        st.plotly_chart(style(f, 440), width="stretch")
        st.caption("With more than one line, each starts at 0% on its first day in the period so they can be "
                   "compared (an ETF that listed later starts later); pick one to see its actual level. "
                   "ETF prices fall when they pay a dividend, so they lag their index by the dividends paid.")
        rt = load_returns(TOK["prices"]).reindex(pick)
        st.dataframe((rt.rename(columns=RET_COLS) * 100).round(2).rename(index=short), width="stretch",
                     column_config=RET_CONFIG)

    with st.expander("ETFs on PSX, and why the tool only uses two"):
        st.markdown(f"PSX lists **{len(PSX_ETFS)} ETFs**. Each tracks its manager's own index. Only the two Islamic "
                    "ETFs hold nothing but Sharia-compliant stocks; the others hold conventional banks, a few "
                    "non-compliant stocks or interest-bearing treasury bills.")
        st.dataframe(PSX_ETFS, hide_index=True, width="stretch")
        st.caption("Checked 9 Dec 2026 by comparing each ETF's index holdings on PSX with the KMI All Share list. "
                   "Holdings change at each index rebalance. A fund is Islamic only if it has a Shariah board, so "
                   "a mostly compliant conventional ETF (like ACIETF) still doesn't qualify.")


# ================= TODAY =================
with tab_today:
    st.subheader(f"Ranking for {latest:%A %d %b %Y}")
    st.caption(f"{len(today)} stocks: {report.universe_label()}. Model trained on data through "
               f"{pd.Timestamp(trained_through):%d %b %Y}. The top {K} are the picks, equal weight; act on them the "
               f"next trading day.")

    idx = raw[raw["symbol"].isin(config.MARKET_INDICES)].sort_values("date")
    rets = load_returns(TOK["prices"])
    mp = pick_period(st, "Index change over", "mkt_period", "1D", RETURN_PERIODS)
    cols = st.columns(5)
    for col, ix in zip(cols[:2], config.MARKET_INDICES):
        s = idx[idx["symbol"] == ix].set_index("date")["close"]
        r_ = rets[mp].get(ix, np.nan)
        col.metric(f"{ix} close", f"{s.iloc[-1]:,.0f}",
                   f"{r_:+.2%} over {PERIOD_WORDS[mp]}" if pd.notna(r_) else f"under {PERIOD_WORDS[mp]} of data",
                   help=" · ".join(f"{p} {rets[p].get(ix, np.nan):+.1%}" for p in RETURN_PERIODS))
    pr = today["policy_rate"].iloc[0]
    cols[2].metric("SBP policy rate", f"{pr:.2f}%",
                   f"{today['rate_change'].iloc[0]:+.2f} pp at last change", delta_color="off", delta_arrow="off")
    if usd_pkr is not None:
        cols[3].metric("USD/PKR", f"{usd_pkr:.2f}", f"as of {pd.Timestamp(fx['date'].iloc[0]):%d %b}",
                       delta_color="off", delta_arrow="off")
    avg_p = today["prob_up"].mean()
    cols[4].metric("Market filter", f"{cash:.0%} cash" if cash else "No cash",
                   "KMI-30 below average" if cash else "KMI-30 above average",
                   delta_color="off", delta_arrow="off",
                   help=f"Average = KMI-30's 200-day average. While KMI-30 is below its 200-day average, the suggested portfolio keeps "
                        f"{config.REGIME_CASH:.0%} in cash. In the test this cut the worst drop.")

    # adjusted prices, so a bonus issue or split isn't drawn as a crash
    adj_close = load_panel(TOK["prices"]).close
    spark = {s_: adj_close[s_].dropna().tail(60).round(2).tolist() for s_ in today["symbol"]}
    table = pd.DataFrame({
        "Rank": today["rank"].to_numpy(),
        "Pick": np.where(today["rank"] <= K, "★ pick", ""),
        "Weight %": (today["weight"] * 100).round(1).to_numpy(),
        "Symbol": today["symbol"].to_numpy(),
        "Company": today["symbol"].map(names).to_numpy(),
        "Beat mkt %": (today["prob_up"] * 100).round(1).to_numpy(),
        "vs avg (pp)": ((today["prob_up"] - avg_p) * 100).round(1).to_numpy(),
        "Close": today["symbol"].map(raw[raw["date"] == latest].set_index("symbol")["close"]).to_numpy(),
        "Last 60 days": today["symbol"].map(spark).to_numpy(),
        "RSI 14": today["rsi_14"].round(1).to_numpy(),
        "vs SMA50 %": (today["dist_sma_50"] * 100).round(1).to_numpy(),
    })
    table = with_returns(table, rets, key="Symbol", at=table.columns.get_loc("Last 60 days") + 1)
    sc = nws["scores"].set_index("symbol") if not nws["scores"].empty else pd.DataFrame()
    if not sc.empty and sc["news_n"].sum() > 0:
        table.insert(6, "News", [
            "" if not sc["news_n"].get(s_, 0) else
            f"{'▲' if sc['news_score'][s_] > 0.15 else '▼' if sc['news_score'][s_] < -0.15 else '●'} "
            f"{sc['news_score'][s_]:+.1f} ({int(sc['news_n'][s_])})" for s_ in table["Symbol"]])
    lo, hi = table["Beat mkt %"].min(), table["Beat mkt %"].max()
    pad = max((hi - lo) * 0.15, 0.5)
    st.dataframe(
        table, hide_index=True, width="stretch", height=min(38 * len(table) + 40, 1200),
        column_config={
            "Beat mkt %": st.column_config.ProgressColumn(
                "Beat mkt %", format="%.1f%%", min_value=float(lo - pad), max_value=float(hi + pad),
                help="Chance the stock beats the average of today's list over 5 trading days, from the "
                     f"model's rank calibrated on the walk-forward test. {model.base_rate():.0%} = no edge "
                     "(a typical stock's chance). "
                     "Bar scaled to today's range."),
            "Weight %": st.column_config.NumberColumn(format="%.1f", help="Suggested weight in the portfolio"),
            "Last 60 days": st.column_config.LineChartColumn("Last 60 days"),
            "Close": st.column_config.NumberColumn(format="%.2f"),
            "vs avg (pp)": st.column_config.NumberColumn(format="%+.1f"),
        } | RET_CONFIG)
    spread = hi - lo
    st.caption(RET_NOTE + " "
               f"Today's spread between the most and least likely stock is {spread:.1f} percentage points. "
               + ("A narrow spread means the model sees little to separate the stocks; treat the ranking as weak."
                  if spread < 5 else "A wider spread means the model separates the stocks more confidently."))
    st.download_button("Download today's ranking (CSV)", table.drop(columns=["Last 60 days"]).to_csv(index=False),
                       file_name=f"psx_ranking_{latest:%Y-%m-%d}.csv", mime="text/csv")

# ================= NEWS =================
with tab_news:
    have_claude = llm.available()
    o = nws["outlook"]
    if o:
        st.subheader(f"Claude's outlook for {pd.Timestamp(o[0]):%A %d %b %Y}")
        st.caption(f"Written by {o[2]} via {'Claude Code' if config.CLAUDE_BACKEND == 'claude_code' else 'the API'} "
                   f"at {pd.Timestamp(o[3]):%H:%M}. Candidates analysed: {', '.join(o[4]) if o[4] else 'top picks'}. "
                   f"Uses the model ranking, market figures and "
                   f"tagged headlines. Not investment advice.")
        st.text(o[1])
    elif not have_claude:
        st.info("Claude isn't available, so headlines are shown untagged and there is no written outlook. "
                + ("Install Claude Code and sign in (the `claude` command), then click **Update data & predict**."
                   if config.CLAUDE_BACKEND == "claude_code" else
                   "Add `ANTHROPIC_API_KEY=...` to `.env` (or run `ant auth login`), then click "
                   "**Update data & predict**."))
    else:
        st.info("No outlook yet. It is written by **Update data & predict**.")

    h = nws["headlines"]
    st.subheader(f"Headlines, last {config.NEWS_LOOKBACK_DAYS} days")
    if h.empty:
        st.info("No headlines stored yet. Run `python main.py news`.")
    else:
        tagged = h["relevant"].notna()
        c1, c2 = st.columns([1, 3])
        only_rel = c1.toggle("Only market-relevant", value=bool(tagged.any()), disabled=not tagged.any())
        c2.caption(f"{len(h)} headlines, {int(tagged.sum())} tagged by Claude, "
                   f"{int(h['relevant'].fillna(False).astype(bool).sum())} marked relevant to PSX.")
        show = h[h["relevant"].fillna(False).astype(bool)] if only_rel else h
        arrows = {"very_positive": "▲▲", "positive": "▲", "neutral": "●", "negative": "▼", "very_negative": "▼▼"}
        st.dataframe(pd.DataFrame({
            "Time": show["published"], "Source": show["source"], "Headline": show["title"],
            "About": [x or y or (sc_ if sc_ not in (None, "none") else "") for x, y, sc_ in
                      zip(show["symbols"], show["sectors"], show["scope"].fillna("").replace("none", ""))],
            "Effect": [f"{arrows.get(v, '')} {str(v).replace('_', ' ')}" if isinstance(v, str) else ""
                       for v in show["sentiment"]],
            "Impact": show["impact"].fillna(""), "Why it matters": show["note"].fillna(""), "Link": show["link"],
        }), hide_index=True, width="stretch", height=min(36 * len(show) + 40, 700),
            column_config={"Time": st.column_config.DatetimeColumn(format="DD MMM HH:mm"),
                           "Link": st.column_config.LinkColumn(display_text="open")})
        st.caption("Effect = Claude's read of the likely price effect on what the story is about. "
                   "News is shown alongside the model; it is not a model input yet (no history to train on).")
    if config.CLAUDE_BACKEND == "claude_code":
        from psxpredictor import claude_code
        cs = claude_code.read_status()
        if cs:
            exp = pd.Timestamp(cs["credential_expires_at"]) if cs.get("credential_expires_at") else None
            days_left = (exp - pd.Timestamp.now(tz="UTC")).total_seconds() / 86400 if exp is not None else None
            if not cs["ok"]:
                st.error(f"Last Claude Code run ({cs['last_run'].replace('T', ' ')}) failed: {cs['error']}")
            if days_left is not None and days_left < claude_code.LOGIN_WARN_DAYS:
                st.warning(f"Claude Code login expires in {days_left:.1f} days. Open Claude Code and run `/login`, "
                           "or the scheduled job will stop tagging news.")
    u = nws["usage"]
    if not u.empty:
        cur = u[u["month"] == u["month"].max()]
        label = (f"Claude usage this month: {int(cur['calls'].sum())} runs on your Claude plan"
                 if config.CLAUDE_BACKEND == "claude_code" else
                 f"Claude API spend this month: ~${cur['usd'].sum():.2f}")
        with st.expander(label):
            st.dataframe(u.rename(columns={"usd": "API-equivalent $" if config.CLAUDE_BACKEND == "claude_code"
                                           else "$"}).round(3), hide_index=True, width="stretch")
            if config.CLAUDE_BACKEND == "claude_code":
                st.caption("Runs use your Claude plan's allowance, not API billing. The $ column is what the same "
                           "tokens would cost on the API, as Claude Code reports it.")

# ================= STOCK =================
with tab_stock:
    c1, c2 = st.columns([2, 3])
    ranked = today["symbol"].tolist()
    mine = [] if summ.get("empty") else summ["positions"]["symbol"].tolist()
    target_syms = list(load_target(TOK["prices"], TOK["fund"], config.TARGET_FILE.read_text(encoding="utf-8")).index)
    stored = set(raw["symbol"].unique())
    options = [x for x in dict.fromkeys(ranked + mine + target_syms + config.SHARIA_ETFS) if x in stored]
    sym = c1.selectbox("Stock or ETF", options, format_func=lambda s: f"{s}: "
                       f"{names.get(s) or config.SHARIA_ETFS_NAMES.get(s, 'not on the Sharia list')}"
                       + (" (held)" if s in mine else ""),
                       help="Today's ranked stocks, then anything else you hold or target, and the Sharia ETFs.")
    span = pick_period(c2, "Period", "stock_period", "1Y")

    g = raw[raw["symbol"] == sym].sort_values("date").set_index("date")
    is_etf = sym in config.SHARIA_ETFS
    # ETFs have no bonus issues; their odd thin-trading prints would be mistaken for some
    adj = g.reset_index() if is_etf else features.adjust_for_corporate_actions(g.reset_index())
    sma50 = adj.set_index("date")["close"].rolling(50).mean()
    sma200 = adj.set_index("date")["close"].rolling(200).mean()
    # SMAs are on adjusted prices; rescale to the raw price scale of each day
    scale = g["close"] / adj.set_index("date")["close"]
    gv = since(g, span)
    start = gv.index.min()
    adj_c = adj.set_index("date")["close"]
    span_ret = adj_c.iloc[-1] / adj_c.asof(start) - 1   # adjusted, so a bonus issue isn't shown as a crash

    row = today[today["symbol"] == sym].iloc[0] if sym in ranked else None
    sr = load_returns(TOK["prices"]).reindex([sym]).iloc[0]
    m = st.columns(4)
    if row is None:
        why = "The model ranks stocks, not ETFs." if is_etf else f"Not among {report.universe_label()} today."
        m[0].metric("Rank today", "Not ranked", help=why)
        m[1].metric("Chance to beat average", "—", help=why)
        rsi = talib.RSI(adj["close"].to_numpy(float), 14)[-1] if len(adj) > 14 else np.nan
    else:
        m[0].metric("Rank today", f"{int(row['rank'])} of {len(today)}")
        m[1].metric("Chance to beat average", f"{row['prob_up']:.1%}",
                    f"{(row['prob_up'] - model.base_rate()) * 100:+.1f} pp vs no edge",
                    delta_color="off", delta_arrow="off",
                    help=f"Beat the average of today's ranked stocks over {config.HORIZON} trading days. A typical "
                         f"stock's chance is {model.base_rate():.0%}, not 50%, because a few big winners lift the average.")
        rsi = row["rsi_14"]
    m[2].metric("Close", f"{gv['close'].iloc[-1]:,.2f}",
                f"{sr['1D']:+.2%} on the day" if pd.notna(sr["1D"]) else None)
    m[3].metric("RSI 14", f"{rsi:.0f}" if pd.notna(rsi) else "—", "oversold < 30, overbought > 70", delta_color="off", delta_arrow="off")
    rm = st.columns(len(RETURN_PERIODS))
    for c_, p in zip(rm, RETURN_PERIODS):
        c_.metric(f"{PERIOD_WORDS[p].replace(' ', '-').removesuffix('s')} change", f"{sr[p]:+.1%}" if pd.notna(sr[p]) else "—",
                  help=None if pd.notna(sr[p]) else f"Less than {PERIOD_WORDS[p]} of price history.")
    st.caption(RET_NOTE)

    oos = ev["oos"] if ev else pd.DataFrame(columns=["date", "symbol", "p_model"])
    ps = oos[(oos["symbol"] == sym) & (oos["date"] >= start)].set_index("date")["p_model"]
    if not plog.empty:
        live = plog[(plog["symbol"] == sym) & (plog["date"] >= start)].set_index("date")["prob_up"]
        ps = pd.concat([ps[~ps.index.isin(live.index)], live]).sort_index()

    n_rows = 2 if ps.empty else 3      # no empty panel for ETFs and stocks the model never ranked
    fig = make_subplots(rows=n_rows, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                        row_heights=[0.56, 0.17, 0.27][:n_rows],
                        subplot_titles=(f"{sym} price (PKR), {PERIOD_WORDS[span]}: {span_ret:+.1%}", "Volume (shares)",
                                        f"Chance to beat the market %, out-of-sample (grey line = "
                                        f"{model.base_rate():.0%}, a typical stock: no edge)")[:n_rows])
    fig.add_trace(go.Candlestick(x=gv.index, open=gv["open"], high=gv["high"], low=gv["low"], close=gv["close"],
                                 name="Price", increasing_line_color=UP, decreasing_line_color=DOWN,
                                 increasing_line_width=1, decreasing_line_width=1), row=1, col=1)
    for s_, name, color in [(sma50, "SMA 50", C["model"]), (sma200, "SMA 200", C["kmi30"])]:
        sv = (s_ * scale)[gv.index]
        fig.add_trace(go.Scatter(x=sv.index, y=sv, name=name, line=dict(color=color, width=2)), row=1, col=1)
    fig.add_trace(go.Bar(x=gv.index, y=gv["volume"], name="Volume", marker_color=C["muted"],
                         showlegend=False), row=2, col=1)
    if not ps.empty:
        fig.add_trace(go.Scatter(x=ps.index, y=ps * 100, name="Beat mkt %", line=dict(color=C["model"], width=2),
                                 showlegend=False, hovertemplate="%{y:.1f}%"), row=3, col=1)
        fig.add_hline(y=model.base_rate() * 100, line=dict(color=C["muted"], width=1), row=3, col=1)
    fig.update_layout(xaxis_rangeslider_visible=False)
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    st.plotly_chart(style(fig, 720 if n_rows == 3 else 540), width="stretch")
    st.caption("Moving averages leave out bonus issues and splits." if n_rows == 2 else
               "Before today, the chance comes from the walk-forward test: each year scored by a model trained only "
               "on earlier years. Gaps = days the stock was not in the tradable list. Corporate actions (bonus/splits) are removed from the moving averages.")

    # how did the model's picks in this stock work out?
    if ev:
        so = ev["oos"][ev["oos"]["symbol"] == sym].dropna(subset=["fwd_excess"])
        if len(so) > 50:
            so = so.assign(bucket=pd.qcut(so["p_model"], 5, labels=["1 (lowest)", "2", "3", "4", "5 (highest)"],
                                          duplicates="drop"))
            b = so.groupby("bucket", observed=True)["fwd_excess"].agg(["mean", "count"])
            st.markdown(f"**{sym}: average {config.HORIZON}-day return vs the market, by model confidence "
                        f"(2020 onward)**")
            fb = go.Figure(go.Bar(x=b.index.astype(str), y=b["mean"] * 100, marker_color=C["model"],
                                  text=[f"{round(v, 2) + 0:+.2f}%" for v in b["mean"] * 100], textposition="outside",
                                  customdata=b["count"], hovertemplate="%{y:+.2f}% avg, %{customdata} days"))
            fb.update_yaxes(title=f"Avg {config.HORIZON}-day return vs market %", ticksuffix="%")
            fb.update_xaxes(title="Model's chance to beat the market, grouped into fifths (1 = least confident)",
                            type="category")
            lo_b, hi_b = min(0, b["mean"].min() * 100), max(0, b["mean"].max() * 100)
            pad_b = (hi_b - lo_b) * 0.15       # room for the labels on both sides
            fb.update_yaxes(range=[lo_b - pad_b, hi_b + pad_b])
            st.plotly_chart(style(fb, 300).update_layout(hovermode="closest"), width="stretch")

    comp = load_company(TOK["fund"], sym)
    with st.expander("Company financials (PSX data portal, figures in Rs thousands except EPS)"):
        if not comp or len(comp) <= 1:
            st.caption("No figures stored for this company yet. They're downloaded weekly for the 100 most "
                       "traded stocks and your holdings (`python main.py fundamentals`).")
        else:
            s_ = comp["stats"].set_index("item")["text"]
            if len(s_):
                st.caption(" · ".join(f"**{k}** {v}" for k, v in s_.items())
                           + f" (fetched {comp['stats']['fetched_on'].max()})")
            rv_sym = load_reviews(TOK["reviews"])
            rv_sym = rv_sym[rv_sym["symbol"] == sym] if not rv_sym.empty else rv_sym
            if not rv_sym.empty:
                r = rv_sym.iloc[0]
                st.markdown(f"**Claude's review of the {r['period']} results** ({r['created_at']:%d %b %Y}): "
                            f"{r['summary']}")
                fl = list(r["red_flags"]) if r["red_flags"] is not None else []
                if fl:
                    st.markdown("\n".join(f"- ⚠️ {x}" for x in fl))
            for key, title in [("annual", "Annual"), ("quarterly", "Quarterly"), ("ratio", "Ratios")]:
                if key in comp:
                    st.markdown(f"**{title}**")
                    st.dataframe(comp[key], width="stretch",
                                 column_config={c: st.column_config.NumberColumn(format="%,.2f")
                                                for c in comp[key].columns})

# ================= TRACK RECORD =================
with tab_track:
    st.subheader("Live predictions vs what happened")
    if plog.empty:
        st.info("No predictions logged yet. Each daily run adds one.")
    else:
        tr = plog.merge(df[["date", "symbol", "fwd_ret", "fwd_excess"]], on=["date", "symbol"], how="left")
        # figures cover the current kind of model only; older rows answered a different question
        cur = tr[tr["model"] == config.MODEL_KIND]
        scored = cur.dropna(subset=["fwd_excess"])
        pending = int(cur["fwd_excess"].isna().groupby(cur["date"]).all().sum())
        k = st.columns(4)
        k[0].metric("Days logged", cur["date"].nunique(),
                    help="Days predicted by the current ranking model.")
        k[1].metric("Days scored", scored["date"].nunique(),
                    help=f"A prediction is scored once {config.HORIZON} trading days have passed.")
        if scored.empty:
            k[2].metric("Waiting for results", f"{pending} day(s)")
            st.info(f"Results appear once {config.HORIZON} trading days have passed after a prediction. "
                    f"Until then, the Model tab shows the historical (walk-forward) test.")
        else:
            top = scored[scored["rank"] <= K]
            k[2].metric("Picks that beat the market", f"{(top['fwd_excess'] > 0).mean():.0%}",
                        f"all stocks {(scored['fwd_excess'] > 0).mean():.0%}",
                        delta_color="off", delta_arrow="off")
            k[3].metric(f"Avg {config.HORIZON}-day return, picks", f"{top['fwd_ret'].mean():+.2%}",
                        f"all stocks {scored['fwd_ret'].mean():+.2%}", delta_color="off", delta_arrow="off")
            daily = scored.groupby("date").apply(lambda d: pd.Series({
                "picks": d.loc[d["rank"] <= K, "fwd_ret"].mean(), "all": d["fwd_ret"].mean()}))
            # 5-day returns logged on nearby days overlap: put 1/HORIZON of the money behind each prediction day,
            # otherwise the same price move would be counted up to HORIZON times
            cum = (1 + daily / config.HORIZON).cumprod() - 1
            f = go.Figure()
            for c_, lab, col in [("picks", f"Top {K} picks", C["model"]), ("all", "All tradable stocks", C["equal"])]:
                f.add_trace(go.Scatter(x=cum.index, y=cum[c_] * 100, name=lab, line=dict(color=col, width=2),
                                       mode="lines+markers", marker=dict(size=8)))
            f.update_yaxes(title="Cumulative return", ticksuffix="%")
            st.plotly_chart(style(f, 340), width="stretch")
            st.caption(f"By prediction date, before costs, with 1/{config.HORIZON} of the money behind each day's "
                       f"prediction because {config.HORIZON}-day results overlap. A few days or weeks of results say "
                       "little about skill.")
        show = tr.assign(company=tr["symbol"].map(names), prob=(tr["prob_up"] * 100).round(1),
                         actual=(tr["fwd_ret"] * 100).round(2), vs_mkt=(tr["fwd_excess"] * 100).round(2))
        show = show.sort_values(["date", "rank"], ascending=[False, True])
        only_top = st.toggle("Only top picks", value=True)
        if only_top:
            show = show[show["rank"] <= K]
        st.caption("Rows from before 8 Dec 2026 come from the old model: their % is the chance of going up, and they "
                   "aren't counted in the figures above.")
        st.dataframe(show[["date", "rank", "symbol", "company", "prob", "actual", "vs_mkt"]].rename(columns={
            "prob": "Beat mkt %", "actual": f"Actual {config.HORIZON}d %", "vs_mkt": "vs market %"}), hide_index=True,
            width="stretch", column_config={"date": st.column_config.DateColumn(format="YYYY-MM-DD")})

# ================= MODEL =================
with tab_model:
    if not ev:
        st.info("No evaluation yet. Click **Re-run evaluation** in the sidebar.")
    else:
        meta, stats, eq = ev["meta"], ev["stats"], ev["equity"]
        st.subheader(f"Walk-forward test, {eq.index.min():%Y} to {eq.index.max():%Y}")
        st.caption(f"{meta['universe'][:1].upper() + meta['universe'][1:]}. Each year is predicted by a model trained only on earlier "
                   f"years. Every {meta['horizon']} trading days the top {meta['top_k']} stocks are bought "
                   f"equal-weight at the next day's close and held {meta['horizon']} days, with "
                   f"{meta['regime_cash']:.0%} in cash while KMI-30 is below its 200-day average. "
                   f"{meta['cost']:.1%} round-trip cost is charged on the share replaced. "
                   f"Evaluated {meta['created'][:16].replace('T', ' ')}.")
        k = st.columns(4)
        mx, bx = stats.loc[MAIN], stats.loc["kmi30_hold"]
        sd = ev["start_days"]
        k[0].metric("Model: annual return", f"{mx['annual_return']:.1%}",
                    f"{(mx['annual_return'] - bx['annual_return']) * 100:+.1f} pp vs KMI-30")
        k[1].metric("Model: Sharpe", f"{mx['sharpe']:.2f}", f"KMI-30 {bx['sharpe']:.2f}", delta_color="off",
                    delta_arrow="off", help="Return above what cash earned (the SBP policy rate minus 1 point), per "
                                            "unit of risk. Higher is better; 0 = no better than cash.")
        k[2].metric("Model: worst drawdown", f"{mx['max_drawdown']:.0%}", f"KMI-30 {bx['max_drawdown']:.0%}",
                    delta_color="off", delta_arrow="off")
        k[3].metric("Ranking skill (rank IC)", f"{meta['overall_ic'][config.MODEL_KIND]:.3f}",
                    "0 = no skill", delta_color="off", delta_arrow="off",
                    help="Average daily correlation between the model's order and the actual order of "
                         "5-day returns. Around 0.05 to 0.10 is a useful edge for daily stock data.")

        if sd is not None:
            a_, b_ = sd.loc[MAIN], sd.loc["kmi30_hold"]
            st.info(f"**How much is luck?** The figures above start buying on one particular day. Started on each of "
                    f"the {meta['horizon']} possible days, the same model returns between "
                    f"**{a_['annual_return_low']:.0%} and {a_['annual_return_high']:.0%}** a year (middle "
                    f"{a_['annual_return_median']:.0%}); KMI-30 returns about {b_['annual_return_median']:.0%}.")

        mc1, mc2 = st.columns([2, 3])
        # the backtest steps every 5 trading days, so 1 week would be a single step
        ep = pick_period(mc2, "Period", "model_period", "All", CHART_PERIODS[1:])
        eq = since(eq, ep)
        eq = eq / eq.iloc[0] if ep != "All" else eq   # restart at 1 rupee at the start of the period
        mc1.markdown("**Growth of 1 rupee** (log scale)" + ("" if ep == "All" else
                     f"  \nover the last {PERIOD_WORDS[ep]}, from {eq.index[0]:%d %b %Y}"))
        f = go.Figure()
        ends = []
        for col, (lab, ck) in SERIES.items():
            if col not in eq:
                continue
            f.add_trace(go.Scatter(x=eq.index, y=eq[col], name=lab, line=dict(color=C[ck], width=2),
                                   hovertemplate="%{y:.2f}×"))
            ends.append([np.log10(eq[col].iloc[-1]), eq[col].iloc[-1]])
        # end-of-line labels, nudged apart so close values don't overlap
        lo_, hi_ = np.log10(eq.min().min()), np.log10(eq.max().max())
        gap = (hi_ - lo_) * 0.055
        ends.sort()
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
        for ypos, val in ends:
            f.add_annotation(x=eq.index[-1], y=ypos, text=f"{val:.1f}×", showarrow=False, xanchor="left",
                             xshift=6, font=dict(color=C["text2"]))
        ticks = [t for t in [0.25, 0.5, 1, 2, 4, 8, 16, 32] if 10 ** lo_ / 1.5 <= t <= 10 ** hi_ * 1.5]
        if hi_ - lo_ < np.log10(2):   # short periods: doubling ticks would leave one gridline
            ticks = sorted({round(t, 2) for t in np.linspace(10 ** lo_, 10 ** hi_, 5)})
        f.update_yaxes(type="log", tickvals=ticks, ticktext=[f"{t:g}×" for t in ticks])
        f.update_layout(margin=dict(r=50))
        st.plotly_chart(style(f, 420), width="stretch")

        st.markdown("**Return by year**")
        yr = ev["yearly"]
        f2 = go.Figure()
        for col, (lab, ck) in SERIES.items():
            if col in yr:
                f2.add_trace(go.Bar(x=yr.index.astype(str), y=yr[col] * 100, name=lab, marker_color=C[ck],
                                    hovertemplate="%{y:+.1f}%"))
        f2.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08)
        f2.update_yaxes(range=[min(0, yr.min().min() * 100) * 1.15, yr.max().max() * 100 * 1.08])
        f2.update_yaxes(ticksuffix="%", zeroline=True, zerolinecolor=C["muted"], zerolinewidth=1)
        st.plotly_chart(style(f2, 380), width="stretch")
        st.caption("The tradable list is rebuilt each day from past trading volume, so the test does not borrow "
                   "today's index list. Stocks delisted before today are still missing, which flatters results "
                   "a little. Higher real trading costs (wide spreads in less traded stocks) reduce returns.")

        with st.expander("Tables: strategy stats, return by year, ranking skill by year"):
            nice = stats.rename(index=OTHER_MODELS | {k_: v[0] for k_, v in SERIES.items()})
            st.dataframe(nice.style.format({"total_return": "{:.0%}", "annual_return": "{:.1%}", "sharpe": "{:.2f}",
                                            "return_risk": "{:.2f}",
                                            "max_drawdown": "{:.0%}", "hit_rate": "{:.0%}"}),
                         width="stretch")
            st.dataframe((yr * 100).round(1).rename(columns={k_: v[0] for k_, v in SERIES.items()}),
                         width="stretch")
            st.dataframe(ev["by_year"].round(3), width="stretch")
            st.caption("ic_ = rank IC by year (0 = no skill); auc_ = AUC of each classifier on its own question.")

# ================= REPORTS =================
with tab_reports:
    out_dir = config.OUTPUT_DIR
    st.subheader("Reports")
    st.caption(f"Files the daily and weekly runs write to `{out_dir}`. Newest first.")

    def _date_of(path, prefix):
        try:
            return pd.Timestamp(path.stem.removeprefix(prefix))
        except ValueError:
            return None

    reports = {_date_of(f, "report_"): f for f in out_dir.glob("report_*.txt")}
    tables = {_date_of(f, "predictions_"): f for f in out_dir.glob("predictions_*.csv")}
    dates = sorted({d for d in [*reports, *tables] if d is not None}, reverse=True)

    if not dates:
        st.info("No daily reports yet. Click **Update data & predict** in the sidebar, or wait for the scheduled run.")
    else:
        c1, c2 = st.columns([2, 3])
        pick_date = c1.selectbox("Report date", dates, format_func=lambda d: f"{d:%a %d %b %Y}")
        c2.caption(f"{len(dates)} daily report(s) stored, from {dates[-1]:%d %b %Y} to {dates[0]:%d %b %Y}.")

        rep, tbl = reports.get(pick_date), tables.get(pick_date)
        left, right = st.columns([3, 2])
        with left:
            st.markdown("**Daily report**")
            if rep:
                st.code(rep.read_text(encoding="utf-8"), language=None, wrap_lines=True)
            else:
                st.caption("No text report for this date.")
        with right:
            st.markdown("**Downloads**")
            if rep:
                st.download_button("Report (.txt)", rep.read_bytes(), file_name=rep.name, mime="text/plain",
                                   width="stretch", key=f"dl_rep_{pick_date:%Y%m%d}")
            if tbl:
                st.download_button("Ranking (.csv)", tbl.read_bytes(), file_name=tbl.name, mime="text/csv",
                                   width="stretch", key=f"dl_csv_{pick_date:%Y%m%d}")
            xlsx = out_dir / "predictions.xlsx"
            if xlsx.exists():
                st.download_button("Workbook, all days (.xlsx)", xlsx.read_bytes(), file_name=xlsx.name,
                                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                   width="stretch", key="dl_xlsx")
                st.caption("Sheets: Latest, History (every prediction and its outcome), News.")
        if tbl:
            st.markdown(f"**Ranking for {pick_date:%d %b %Y}**")
            st.dataframe(pd.read_csv(tbl), hide_index=True, width="stretch",
                         height=min(36 * 31 + 40, 1200))

    plans = sorted(out_dir.glob("buyplan_*.txt"), reverse=True) + sorted(out_dir.glob("holdings_*.txt"), reverse=True)
    with st.expander(f"Buy plans and holdings reports ({len(plans)})"):
        if not plans:
            st.caption("None yet. Make a buy plan on the Portfolio tab and click **Save to outputs/**, "
                       "or run `python main.py buyplan`.")
        else:
            pf = st.selectbox("File", plans, format_func=lambda f: f.name)
            st.code(pf.read_text(encoding="utf-8"), language=None)
            st.download_button("Download", pf.read_bytes(), file_name=pf.name, mime="text/plain", key="dl_plan")

    ev_txt = out_dir / "evaluation.txt"
    if ev_txt.exists():
        with st.expander(f"Model evaluation report (written {datetime.fromtimestamp(ev_txt.stat().st_mtime):%d %b %Y %H:%M})"):
            st.code(ev_txt.read_text(encoding="utf-8"), language=None)
            st.download_button("Download evaluation (.txt)", ev_txt.read_bytes(), file_name=ev_txt.name,
                               mime="text/plain", key="dl_eval")

    log_dir = out_dir / "logs"
    logs = sorted(log_dir.glob("*.log"), key=lambda f: f.stat().st_mtime, reverse=True) if log_dir.exists() else []
    with st.expander(f"Run logs ({len(logs)})"):
        if not logs:
            st.caption("No logs yet. The scheduled jobs (`run_weekly.sh`, `run_buyplan.sh`, `run_news.sh`) write them here.")
        else:
            lf = st.selectbox("Log file", logs, format_func=lambda f: f.name)
            lines = lf.read_text(encoding="utf-8", errors="replace").splitlines()
            st.caption(f"Last {min(len(lines), 300)} of {len(lines)} lines.")
            st.code("\n".join(lines[-300:]), language=None)
