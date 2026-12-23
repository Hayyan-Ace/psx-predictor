"""DuckDB storage helpers."""
import duckdb
import numpy as np
import pandas as pd

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS prices (
    symbol VARCHAR, date DATE, open DOUBLE, high DOUBLE, low DOUBLE,
    close DOUBLE, volume BIGINT, is_anomaly BOOLEAN,
    PRIMARY KEY (symbol, date));
CREATE TABLE IF NOT EXISTS universe (
    symbol VARCHAR PRIMARY KEY, name VARCHAR, index_name VARCHAR,
    idx_weight DOUBLE, market_cap_m DOUBLE, as_of DATE);
ALTER TABLE universe ADD COLUMN IF NOT EXISTS sector VARCHAR;
ALTER TABLE universe ADD COLUMN IF NOT EXISTS in_kmi30 BOOLEAN;
ALTER TABLE universe ADD COLUMN IF NOT EXISTS tradable BOOLEAN;
ALTER TABLE universe ADD COLUMN IF NOT EXISTS ca_flag VARCHAR;
CREATE TABLE IF NOT EXISTS universe_history (
    date DATE, symbol VARCHAR, in_kmi30 BOOLEAN, ca_flag VARCHAR, PRIMARY KEY (date, symbol));
CREATE TABLE IF NOT EXISTS fx (
    date DATE PRIMARY KEY, usd_pkr DOUBLE);
CREATE TABLE IF NOT EXISTS news (
    id VARCHAR PRIMARY KEY, source VARCHAR, published TIMESTAMP, title VARCHAR,
    text VARCHAR, link VARCHAR, fetched_at TIMESTAMP);
CREATE TABLE IF NOT EXISTS news_tags (
    id VARCHAR PRIMARY KEY, relevant BOOLEAN, scope VARCHAR, symbols VARCHAR[], sectors VARCHAR[],
    sentiment VARCHAR, sentiment_score DOUBLE, impact VARCHAR, note VARCHAR,
    model VARCHAR, tagged_at TIMESTAMP);
CREATE TABLE IF NOT EXISTS outlook (
    date DATE PRIMARY KEY, text VARCHAR, model VARCHAR, created_at TIMESTAMP);
CREATE TABLE IF NOT EXISTS claude_usage (
    called_at TIMESTAMP, purpose VARCHAR, model VARCHAR, input_tokens BIGINT, output_tokens BIGINT,
    cache_read_tokens BIGINT, est_cost_usd DOUBLE);
ALTER TABLE claude_usage ADD COLUMN IF NOT EXISTS backend VARCHAR;
ALTER TABLE outlook ADD COLUMN IF NOT EXISTS focus VARCHAR[];
"""


def connect(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(config.DB_PATH), read_only=read_only)
    if not read_only:
        con.execute(SCHEMA)
    return con


def upsert(con, table: str, df: pd.DataFrame, keys: list[str]) -> int:
    """Replace rows matching df's keys, then insert df. Returns rows written."""
    if df.empty:
        return 0
    con.register("_incoming", df)
    cols = ", ".join(df.columns)
    on = " AND ".join(f"t.{k} = s.{k}" for k in keys)
    con.execute(f"DELETE FROM {table} t USING _incoming s WHERE {on}")
    con.execute(f"INSERT INTO {table} ({cols}) SELECT {cols} FROM _incoming")
    con.unregister("_incoming")
    return len(df)


def repair_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """Make each bar consistent. PSX's history has bars with open, high or low stored as 0, or a close outside
    the high-low range; left alone they distort the ATR feature and draw candles down to zero.
    The close is trusted: a missing open becomes the close, and high/low are widened to contain both."""
    o, h, l = (df[c].where(df[c] > 0) for c in ["open", "high", "low"])
    o = o.fillna(df["close"])
    body = pd.concat([o, df["close"]], axis=1)
    return df.assign(open=o, high=np.fmax(h, body.max(axis=1)), low=np.fmin(l, body.min(axis=1)))


def load_prices(con, symbols: list[str] | None = None) -> pd.DataFrame:
    """Stored prices (symbols=None: all of them), with broken open/high/low values repaired."""
    q, args = "SELECT * FROM prices", []
    if symbols is not None:
        q, args = q + " WHERE symbol IN (SELECT unnest(?::VARCHAR[]))", [list(symbols)]
    return repair_ohlc(con.execute(q + " ORDER BY symbol, date", args).df())
