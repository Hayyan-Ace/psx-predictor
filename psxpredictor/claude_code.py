"""Claude Code backend: run the local `claude` CLI headless with the psx-news-analyst skill.

Each call starts a one-shot Claude Code session (`claude -p`) in the project folder, hands it the data,
gets JSON back that matches a schema (`--json-schema`), and exits. Usage counts against your Claude plan
(Pro/Max), not API billing. The session is locked down: no built-in tools (`--tools ""`), no MCP servers,
nothing saved to the session history. It can only read the data it is given and answer.

The skill's instructions live in .claude/skills/psx-news-analyst/SKILL.md.
"""
import json
import logging
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import config
from .llm import CallResult, Outlook, ReviewBatch, TagBatch

log = logging.getLogger(__name__)

SKILL = "psx-news-analyst"
SKILL_FILE = config.ROOT / ".claude" / "skills" / SKILL / "SKILL.md"
STATUS_FILE = config.DATA_DIR / "claude_code_status.json"
LOGIN_WARN_DAYS = 3


def _bin() -> str | None:
    if config.CLAUDE_CODE_BIN and Path(config.CLAUDE_CODE_BIN).exists():
        return str(config.CLAUDE_CODE_BIN)
    return shutil.which("claude")


def available() -> bool:
    return bool(_bin()) and SKILL_FILE.exists()


def _save_status(ok: bool, error: str | None, out: dict | None) -> None:
    status = {"last_run": datetime.now().isoformat(timespec="seconds"), "ok": ok, "error": error}
    if out:
        status["credential_expires_at"] = out.get("credential_expires_at")
        status["model"] = next(iter(out.get("modelUsage") or {}), None)
    config.DATA_DIR.mkdir(exist_ok=True)
    STATUS_FILE.write_text(json.dumps(status, indent=2), encoding="utf-8")
    exp = status.get("credential_expires_at")
    if exp:
        left = datetime.fromisoformat(exp.replace("Z", "+00:00")) - datetime.now(timezone.utc)
        if left.days < LOGIN_WARN_DAYS:
            log.warning("Claude Code login expires in %.1f days: open Claude Code and run /login, or the "
                        "scheduled job will stop tagging news.", left.total_seconds() / 86400)


def read_status() -> dict | None:
    return json.loads(STATUS_FILE.read_text(encoding="utf-8")) if STATUS_FILE.exists() else None


def _run(mode: str, data: dict, schema: dict, effort: str) -> CallResult:
    claude = _bin()
    cmd = [claude, "-p", "--output-format", "json", "--json-schema", json.dumps(schema),
           "--tools", "", "--strict-mcp-config", "--no-session-persistence", "--effort", effort]
    if config.CLAUDE_CODE_MODEL:
        cmd += ["--model", config.CLAUDE_CODE_MODEL]
    prompt = f"/{SKILL} {mode}\n\n<data>\n{json.dumps(data, ensure_ascii=False)}\n</data>"
    try:
        # explicit UTF-8: Windows would otherwise use its legacy code page and fail on −, Urdu, etc.
        proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", cwd=config.ROOT,
                              timeout=config.CLAUDE_CODE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        _save_status(False, "timed out", None)
        return CallResult(error=f"Claude Code timed out after {config.CLAUDE_CODE_TIMEOUT_S}s", fatal=True)
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError:
        msg = (proc.stderr or proc.stdout or "").strip()[-400:]
        _save_status(False, msg, None)
        return CallResult(error=f"Claude Code exited {proc.returncode}: {msg}", fatal=True)

    usage = out.get("usage") or {}
    r = CallResult(
        model=next(iter(out.get("modelUsage") or {}), ""),
        input_tokens=(usage.get("input_tokens") or 0) + (usage.get("cache_creation_input_tokens") or 0),
        output_tokens=usage.get("output_tokens") or 0,
        cache_read_tokens=usage.get("cache_read_input_tokens") or 0,
        cost_usd=out.get("total_cost_usd") or 0.0,
        request_id=out.get("session_id", ""),
    )
    if out.get("is_error") or out.get("subtype") != "success":
        # not logged in, plan usage limit reached, network down, ...: stop for this run
        r.error = f"{out.get('subtype')}: {str(out.get('result'))[:300]}"
        r.fatal = True
        _save_status(False, r.error, out)
        return r
    r.data = out.get("structured_output")
    if r.data is None:
        r.error = "Claude Code returned no structured output"
    _save_status(r.error is None, r.error, out)
    return r


def tag_batch(items: list[dict], universe: pd.DataFrame) -> CallResult:
    data = {
        "universe": [{"symbol": u.symbol, "company": u.name, "sector": u.sector} for u in universe.itertuples()],
        "sectors": sorted(universe["sector"].dropna().unique()),
        "headlines": items,
    }
    return _run("tag", data, TagBatch.model_json_schema(), effort="low")


def outlook(payload: dict) -> CallResult:
    return _run("outlook", payload, Outlook.model_json_schema(), effort="medium")


def review(payload: dict) -> CallResult:
    return _run("review", payload, ReviewBatch.model_json_schema(), effort="medium")
