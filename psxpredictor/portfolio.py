"""Your holdings (Phase 9): trades and dividends from local CSV files, valuation, XIRR and a benchmark.

data/holdings.csv   date,symbol,quantity,price,fees,note
                    quantity > 0 for a buy, < 0 for a sell; bonus shares: a row with price 0
data/dividends.csv  date,symbol,amount,purification,note    (amount received after tax, in rupees)
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from . import config, db, dca, longterm

TRADE_COLS = ["date", "symbol", "quantity", "price", "fees", "note"]
DIV_COLS = ["date", "symbol", "amount", "purification", "note"]


def ensure_files() -> None:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not config.HOLDINGS_CSV.exists():
        config.HOLDINGS_CSV.write_text(",".join(TRADE_COLS) + "\n", encoding="utf-8")
    if not config.DIVIDENDS_CSV.exists():
        config.DIVIDENDS_CSV.write_text(",".join(DIV_COLS) + "\n", encoding="utf-8")


def load_trades() -> pd.DataFrame:
    ensure_files()
    t = pd.read_csv(config.HOLDINGS_CSV, dtype={"symbol": str, "note": str})
    if t.empty:
        return pd.DataFrame(columns=TRADE_COLS)
    t["date"] = pd.to_datetime(t["date"])
    t["symbol"] = t["symbol"].str.strip().str.upper()
    for c in ["quantity", "price", "fees"]:
        t[c] = pd.to_numeric(t[c], errors="coerce").fillna(0.0)
    return t.sort_values("date").reset_index(drop=True)


def load_dividends() -> pd.DataFrame:
    ensure_files()
    d = pd.read_csv(config.DIVIDENDS_CSV, dtype={"symbol": str, "note": str})
    if d.empty:
        return pd.DataFrame(columns=DIV_COLS)
    d["date"] = pd.to_datetime(d["date"])
    d["symbol"] = d["symbol"].str.strip().str.upper()
    for c in ["amount", "purification"]:
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0.0)
    return d.sort_values("date").reset_index(drop=True)


def append_trade(day: date, symbol: str, quantity: float, price: float, fees: float, note: str = "") -> None:
    ensure_files()
    row = pd.DataFrame([[pd.Timestamp(day).date(), symbol.strip().upper(), quantity, price, fees, note]],
                       columns=TRADE_COLS)
    row.to_csv(config.HOLDINGS_CSV, mode="a", header=False, index=False)


def append_dividend(day: date, symbol: str, amount: float, purification: float = 0.0, note: str = "") -> None:
    ensure_files()
    row = pd.DataFrame([[pd.Timestamp(day).date(), symbol.strip().upper(), amount, purification, note]],
                       columns=DIV_COLS)
    row.to_csv(config.DIVIDENDS_CSV, mode="a", header=False, index=False)


def _cash(trades: pd.DataFrame) -> pd.Series:
    """Money put in by each trade: a buy costs price x quantity + fees; a sell (quantity < 0) returns
    price x quantity - fees, i.e. a negative amount of the same formula."""
    return trades["quantity"] * trades["price"] + trades["fees"]


def last_prices(con, symbols: list[str]) -> pd.DataFrame:
    """Latest stored close (unadjusted) per symbol and its date."""
    if not symbols:
        return pd.DataFrame(columns=["symbol", "date", "close"])
    return con.execute("""
        SELECT symbol, max(date) AS date, arg_max(close, date) AS close FROM prices
        WHERE symbol IN (SELECT unnest(?)) GROUP BY symbol""", [symbols]).df()


def cost_basis(trades: pd.DataFrame) -> pd.DataFrame:
    """Per symbol: shares held, what those shares cost (average-cost method, fees included) and the profit
    already realised by selling. Selling removes shares at their average cost; it doesn't change the average."""
    rows = []
    for sym, t in trades.groupby("symbol"):
        qty = cost = realised = 0.0
        # on one date, buys before sells
        for r in t.assign(_sell=t["quantity"] < 0).sort_values(["date", "_sell"], kind="stable").itertuples():
            if r.quantity >= 0:
                qty += r.quantity
                cost += r.quantity * r.price + r.fees
            else:
                sold = min(-r.quantity, qty)
                out = cost * sold / qty if qty > 0 else 0.0
                realised += -r.quantity * r.price - r.fees - out
                cost -= out
                qty += r.quantity
        rows.append({"symbol": sym, "quantity": qty, "cost": cost, "realised": realised})
    return pd.DataFrame(rows, columns=["symbol", "quantity", "cost", "realised"])


def check_trades(trades: pd.DataFrame) -> list[str]:
    """Problems that would make the holdings figures wrong. Empty list = fine to save."""
    out = []
    for i, r in enumerate(trades.itertuples(), 1):
        who = f"Row {i} ({r.symbol if isinstance(r.symbol, str) and r.symbol else 'no symbol'})"
        if pd.isna(r.date) or not isinstance(r.symbol, str) or not r.symbol.strip():
            out.append(f"{who}: needs a date and a symbol.")
        elif pd.Timestamp(r.date) > pd.Timestamp.today():
            out.append(f"{who}: the date is in the future.")
        if pd.isna(r.quantity) or r.quantity == 0:
            out.append(f"{who}: needs a quantity (negative for a sell).")
        if pd.isna(r.price) or r.price < 0:
            out.append(f"{who}: needs a price (0 only for bonus shares).")
        elif r.price == 0 and pd.notna(r.quantity) and r.quantity < 0:
            out.append(f"{who}: a sell needs a price.")
        if pd.notna(r.fees) and r.fees < 0:
            out.append(f"{who}: fees can't be negative.")
    if not out:
        t = trades.assign(date=pd.to_datetime(trades["date"]), symbol=trades["symbol"].str.strip().str.upper())
        daily = t.groupby(["symbol", "date"])["quantity"].sum().groupby(level=0).cumsum()
        for sym in daily[daily < -1e-9].index.get_level_values(0).unique():
            out.append(f"{sym}: sells more shares than you held on that date.")
    return out


def check_dividends(divs: pd.DataFrame) -> list[str]:
    out = []
    for i, r in enumerate(divs.itertuples(), 1):
        if pd.isna(r.date) or not isinstance(r.symbol, str) or not r.symbol.strip():
            out.append(f"Row {i}: needs a date and a symbol.")
        elif pd.Timestamp(r.date) > pd.Timestamp.today():
            out.append(f"Row {i} ({r.symbol}): the date is in the future.")
        if pd.isna(r.amount) or r.amount <= 0:
            out.append(f"Row {i}: needs an amount above 0.")
    return out


def positions(con, trades: pd.DataFrame | None = None) -> pd.DataFrame:
    trades = load_trades() if trades is None else trades
    cols = ["symbol", "name", "sector", "is_etf", "quantity", "cost", "avg_cost", "close", "price_date",
            "value", "gain", "gain_pct", "weight"]
    if trades.empty:
        return pd.DataFrame(columns=cols)
    g = cost_basis(trades).drop(columns="realised")
    g = g[g["quantity"].abs() > 1e-9]
    px = last_prices(con, g["symbol"].tolist()).rename(columns={"date": "price_date"})
    uni = con.execute("SELECT symbol, name, sector FROM universe").df()
    g = g.merge(px, on="symbol", how="left").merge(uni, on="symbol", how="left")
    g["is_etf"] = g["symbol"].isin(config.SHARIA_ETFS)
    g.loc[g["is_etf"], "sector"] = "Sharia ETF"
    g["name"] = g["name"].fillna(g["symbol"].map(config.SHARIA_ETFS_NAMES)).fillna(g["symbol"])
    g["sector"] = g["sector"].fillna("Other")
    g["avg_cost"] = g["cost"] / g["quantity"]
    g["value"] = g["quantity"] * g["close"]
    g["gain"] = g["value"] - g["cost"]
    g["gain_pct"] = g["gain"] / g["cost"].where(g["cost"] > 0)     # blank for shares that cost nothing
    g["weight"] = g["value"] / g["value"].sum()
    return g[cols].sort_values("value", ascending=False).reset_index(drop=True)


def _xirr(flows: list[tuple[pd.Timestamp, float]], end: pd.Timestamp, final_value: float) -> float:
    flows = [(d, a) for d, a in flows if a != 0]
    if not flows or (end - flows[0][0]).days < 30:
        return float("nan")    # too short to annualise meaningfully
    return dca.xirr(flows, end, final_value)


def summary(con) -> dict:
    """Totals, XIRR with and without dividends, and the same rupees put into KMI-30 (ETF stand-in)."""
    trades, divs = load_trades(), load_dividends()
    pos = positions(con, trades)
    if trades.empty:
        return {"positions": pos, "empty": True}
    flows_df = trades.assign(cash=_cash(trades))
    end = pd.Timestamp(pos["price_date"].max()) if pos["price_date"].notna().any() else pd.Timestamp.today()
    as_of = end.date()
    # money that moved after the last stored price still counts: value everything on the later date
    end = max([end, flows_df["date"].max()] + ([divs["date"].max()] if not divs.empty else []))
    value = float(pos["value"].sum())
    net_in = float(flows_df["cash"].sum())
    div_total = float(divs["amount"].sum()) if not divs.empty else 0.0
    price_flows = list(zip(flows_df["date"], flows_df["cash"]))
    div_flows = [(d, -a) for d, a in zip(divs["date"], divs["amount"])] if not divs.empty else []
    out = {
        "empty": False, "positions": pos, "as_of": as_of,
        "realised": float(cost_basis(trades)["realised"].sum()),
        "unpriced": pos.loc[pos["close"].isna(), "symbol"].tolist(),
        "value": value, "net_invested": net_in, "dividends": div_total,
        "gain": value + div_total - net_in,
        "xirr_with_dividends": _xirr(sorted(price_flows + div_flows), end, value),
        "xirr_price_only": _xirr(price_flows, end, value),
        "purification": float(divs["purification"].sum()) if not divs.empty else 0.0,
    }
    out |= benchmark(con, flows_df, end)
    return out


def benchmark(con, flows_df: pd.DataFrame, end: pd.Timestamp) -> dict:
    """Your net cash flows, on the same dates, into KMI-30 minus the ETF fee estimate (price only)."""
    k = db.load_prices(con, ["KMI30"])
    if k.empty:
        return {}
    s = k.assign(date=pd.to_datetime(k["date"])).set_index("date")["close"].sort_index()
    years = (s.index - s.index[0]).days / 365.25
    idx = s * np.exp(-config.ETF_FEE_ESTIMATE * years)
    units = 0.0
    for d, cash in zip(flows_df["date"], flows_df["cash"]):
        p = idx[:d]
        if p.empty:
            continue
        units += cash / p.iloc[-1]
    bval = units * idx[:end].iloc[-1]
    flows = list(zip(flows_df["date"], flows_df["cash"]))
    return {"benchmark_value": bval, "benchmark_xirr": _xirr(flows, end, bval)}


def history(con) -> pd.DataFrame:
    """Daily value of your holdings vs net money put in (for the dashboard chart)."""
    trades = load_trades()
    if trades.empty:
        return pd.DataFrame()
    syms = trades["symbol"].unique().tolist()
    p = db.load_prices(con, syms)
    p["date"] = pd.to_datetime(p["date"])
    close = p.pivot(index="date", columns="symbol", values="close").sort_index().ffill()
    close = close[close.index >= trades["date"].min()]
    qty = trades.pivot_table(index="date", columns="symbol", values="quantity", aggfunc="sum")
    qty = qty.reindex(close.index.union(qty.index)).fillna(0).cumsum().reindex(close.index).ffill()
    cash = _cash(trades)
    inv = pd.Series(cash.values, index=trades["date"]).groupby(level=0).sum()
    inv = inv.reindex(close.index.union(inv.index)).fillna(0).cumsum().reindex(close.index).ffill()
    return pd.DataFrame({"value": (qty * close.reindex(columns=qty.columns)).sum(axis=1), "net_invested": inv})


def summary_text(s: dict) -> str:
    if s.get("empty"):
        return ("Holdings: none recorded yet. Add your trades to data/holdings.csv "
                "(date,symbol,quantity,price,fees,note) or use the dashboard's Portfolio tab.\n")
    pct = lambda x: "n/a (under a month of history)" if pd.isna(x) else f"{x:.1%} a year"
    lines = [
        f"Holdings - prices as of {s['as_of']}",
        f"  Value Rs {s['value']:,.0f}; net money put in Rs {s['net_invested']:,.0f}; "
        f"dividends received Rs {s['dividends']:,.0f}; gain Rs {s['gain']:,.0f}"
        + (f" (of which Rs {s['realised']:,.0f} from sales)" if s["realised"] else ""),
        f"  Your return (XIRR): {pct(s['xirr_with_dividends'])} with dividends, {pct(s['xirr_price_only'])} price only",
    ]
    if "benchmark_xirr" in s:
        lines.append(f"  Same rupees on the same dates in KMI-30 minus ETF fees (price only): "
                     f"Rs {s['benchmark_value']:,.0f}, {pct(s['benchmark_xirr'])}")
    if s["unpriced"]:
        lines.append(f"  No stored price for {', '.join(s['unpriced'])}: counted as Rs 0. Check the symbol.")
    if s.get("purification"):
        lines.append(f"  Purification recorded: Rs {s['purification']:,.0f}")
    lines.append("")
    for _, r in s["positions"].iterrows():
        lines.append(f"  {r['symbol']:<8} {r['quantity']:>9,.0f} @ {r['close']:>9,.2f} = Rs {r['value']:>11,.0f}  "
                     f"{r['weight']:6.1%}  gain " + ("   n/a" if pd.isna(r["gain_pct"]) else f"{r['gain_pct']:+6.1%}")
                     + f"  {r['name']}")
    return "\n".join(lines) + "\n"


def write_summary() -> str:
    con = db.connect(read_only=True)
    try:
        s = summary(con)
    finally:
        con.close()
    text = summary_text(s)
    if not s.get("empty"):
        config.OUTPUT_DIR.mkdir(exist_ok=True)
        (config.OUTPUT_DIR / f"holdings_{s['as_of']}.txt").write_text(text, encoding="utf-8")
        s["positions"].to_csv(config.OUTPUT_DIR / f"holdings_{s['as_of']}.csv", index=False)
    return text
