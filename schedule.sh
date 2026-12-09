#!/usr/bin/env bash
# Install, remove or show the PSX Predictor cron jobs (your user's crontab; no sudo).
#   ./schedule.sh install   Fridays 5:45 PM PKT: weekly run (data, model, news, Claude Code skill, holdings)
#                           1st, 8th, 15th, 22nd at 9:00 AM: buy plan with the default budget
#                           every 2 hours: collect RSS headlines (no Claude)
#   (the old every-weekday run is still available by hand: .venv/bin/python main.py daily)
#   ./schedule.sh remove
#   ./schedule.sh status
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
MARK="# psx-predictor"
JOBS="45 17 * * 5 $DIR/run_weekly.sh $MARK
0 9 1,8,15,22 * * $DIR/run_buyplan.sh $MARK
0 */2 * * * $DIR/run_news.sh $MARK"

current() { crontab -l 2>/dev/null | grep -v "$MARK" || true; }

case "${1:-status}" in
  install)
    { current; echo "$JOBS"; } | crontab -
    echo "Installed:"; crontab -l | grep "$MARK" ;;
  remove)
    current | crontab -
    echo "Removed PSX Predictor jobs." ;;
  status)
    crontab -l 2>/dev/null | grep "$MARK" || echo "No PSX Predictor jobs installed."
    echo "Logs: $DIR/outputs/logs/" ;;
  *) echo "usage: $0 install|remove|status"; exit 1 ;;
esac
