#!/usr/bin/env bash
# Weekly job (Phase 9): update data, retrain, short-term picks, news, Claude outlook, holdings summary.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p outputs/logs
.venv/bin/python main.py weekly >> "outputs/logs/weekly_$(date +%F).log" 2>&1
