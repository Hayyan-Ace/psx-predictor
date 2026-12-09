"""PSX Predictor command line.

    python main.py update      # download / refresh prices and macro data
    python main.py evaluate    # walk-forward evaluation + backtest -> outputs/evaluation.txt
    python main.py predict     # retrain on all data and score the latest day -> outputs/
    python main.py daily       # update + predict + news + Claude outlook (what the scheduled job runs)
    python main.py news        # fetch RSS headlines only (cheap; run every few hours)
    python main.py weekly      # Phase 9 schedule: daily's work once a week + a holdings summary
    python main.py buyplan --budget 50000   # what to buy today (long-term, never sells)
    python main.py holdings    # value, XIRR and benchmark of data/holdings.csv
    python main.py dca         # backtest of the 4-buys-a-month routine (options A-E)
    python main.py fundamentals  # screener snapshot + company financials for the 100 most traded (weekly)
    python main.py alerts      # Claude reviews of new results + alerts -> outputs/alerts_<date>.txt
    python main.py review --symbol MEBL   # Claude review of a company's latest results now
"""
import argparse
import logging
import sys
import warnings


def main() -> None:
    parser = argparse.ArgumentParser(description="PSX Predictor")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("update", help="download or refresh prices and macro data")
    sub.add_parser("evaluate", help="walk-forward evaluation and backtest")
    p = sub.add_parser("predict", help="score the latest trading day")
    p.add_argument("--no-retrain", action="store_true", help="reuse the saved model")
    sub.add_parser("daily", help="update data, retrain, predict, news, Claude outlook")
    n = sub.add_parser("news", help="fetch RSS headlines (no Claude)")
    n.add_argument("--tag", action="store_true", help="also tag new headlines with Claude")
    sub.add_parser("weekly", help="weekly run: update, short-term picks, news, Claude outlook, holdings summary")
    b = sub.add_parser("buyplan", help="what to buy today with a fixed budget")
    b.add_argument("--budget", type=float, help="rupees to invest today (default: data/target.yaml)")
    b.add_argument("--no-live", action="store_true", help="skip reading live ETF prices / iNAV from PSX")
    sub.add_parser("holdings", help="value, XIRR and benchmark of your holdings")
    sub.add_parser("dca", help="backtest the buy-4-times-a-month routine")
    fu = sub.add_parser("fundamentals", help="P/E, dividend yield and company financials from PSX")
    fu.add_argument("--force", action="store_true", help="refetch company pages fetched this week")
    al = sub.add_parser("alerts", help="review new company results with Claude and list alerts")
    al.add_argument("--no-reviews", action="store_true", help="skip the Claude reviews")
    rv = sub.add_parser("review", help="Claude review of company results")
    rv.add_argument("--symbol", action="append", help="review this company's latest results now (repeatable)")
    args = parser.parse_args()

    # Windows consoles and scheduler logs default to a legacy code page; reports and Claude text can
    # contain characters it lacks (−, Urdu), which would crash print(). UTF-8 works on every platform.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    # psxdata logs a warning for every flagged row; keep the output readable.
    logging.getLogger("psxdata").setLevel(logging.ERROR)
    for noisy in ("httpx", "httpx2", "anthropic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    warnings.filterwarnings("ignore", category=FutureWarning)

    from psxpredictor import ingest, report

    if args.cmd == "news":
        from psxpredictor import db, llm, news
        con = db.connect()
        try:
            news.fetch_feeds(con)
            if args.tag:
                llm.tag_pending(con)
        finally:
            con.close()

    if args.cmd in ("update", "daily", "weekly"):
        ingest.update_all()
    if args.cmd == "evaluate":
        print(report.write_evaluation())
    if args.cmd in ("predict", "daily", "weekly"):
        paths = report.run_daily(retrain=not getattr(args, "no_retrain", False))
        print(paths["txt"].read_text(encoding="utf-8"))
        for k, v in paths.items():
            print(f"{k:>4}: {v}")


    if args.cmd == "buyplan":
        from psxpredictor import buyplan
        plan = buyplan.build(args.budget, live_etf=not args.no_live)
        paths = buyplan.write(plan)
        print(paths["txt"].read_text(encoding="utf-8"))
        for k, v in paths.items():
            print(f"{k:>4}: {v}")
    if args.cmd in ("fundamentals", "weekly"):
        from psxpredictor import fundamentals
        fundamentals.update_all(force=getattr(args, "force", False))
    if args.cmd in ("alerts", "weekly"):
        from psxpredictor import alerts
        print(alerts.report(run_reviews=not getattr(args, "no_reviews", False)))
    if args.cmd == "review":
        from psxpredictor import db, reviews
        con = db.connect()
        try:
            n = reviews.run(con, args.symbol)
            rv = reviews.recent(con, days=1)
            print(reviews.to_text(rv.head(n)) if n else "No reviews written.")
        finally:
            con.close()
    if args.cmd in ("holdings", "weekly"):
        from psxpredictor import portfolio
        print(portfolio.write_summary())
    if args.cmd == "dca":
        import json
        from psxpredictor import dca
        import pandas as pd
        pd.set_option("display.width", 200)
        r = dca.run()
        print(r["summary"].round(4).to_string(), "\n")
        print("XIRR in each 3-year window:\n" + r["windows"].round(4).to_string(), "\n")
        print(json.dumps(r["decision"], indent=2))


if __name__ == "__main__":
    main()
