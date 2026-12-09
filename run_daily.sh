#!/usr/bin/env bash
# Daily job: update data, retrain, write predictions to outputs/. Logs to outputs/logs/.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p outputs/logs
# skip weekends
[ "$(date +%u)" -ge 6 ] && exit 0
.venv/bin/python main.py daily >> "outputs/logs/daily_$(date +%F).log" 2>&1
