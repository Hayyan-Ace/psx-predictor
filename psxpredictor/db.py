"""DuckDB storage helpers."""
import duckdb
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


def load_prices(con, symbols: list[str] | None = None) -> pd.DataFrame:
    q = "SELECT * FROM prices"
    if symbols:
        q += " WHERE symbol IN (SELECT unnest(?))"
        return con.execute(q + " ORDER BY symbol, date", [symbols]).df()
    return con.execute(q + " ORDER BY symbol, date").df()
