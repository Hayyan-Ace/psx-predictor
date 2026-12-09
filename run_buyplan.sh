#!/usr/bin/env bash
# Buy-day job (Phase 9): write outputs/buyplan_<date>.txt with the default budget from data/target.yaml.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p outputs/logs
.venv/bin/python main.py buyplan >> "outputs/logs/buyplan_$(date +%F).log" 2>&1
