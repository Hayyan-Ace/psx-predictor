#!/usr/bin/env bash
# Fetch RSS headlines (no Claude, no cost). Business Recorder's feed only holds ~4 hours, so run this every 2 hours.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p outputs/logs
.venv/bin/python main.py news >> "outputs/logs/news_$(date +%F).log" 2>&1
