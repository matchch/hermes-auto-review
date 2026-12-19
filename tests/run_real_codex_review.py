"""One real-model end-to-end probe with the Codex auto-review model.

Requires DEEPSEEK_API_KEY in the environment. Uses only synthetic commands/files.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST = Path(os.environ.get("HERMES_SOURCE", "/opt/hermes")).resolve()
WORK = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
HOME = Path(tempfile.mkdtemp(prefix="auto-review-real-", dir=WORK))
os.environ["HERMES_HOME"] = str(HOME)
if str(HOST) not in sys.path:
    sys.path.insert(0, str(HOST))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

shutil.copytree(ROOT / "plugin", HOME / "plugins" / "auto-review",
                ignore=shutil.ignore_patterns("__pycache__"))

if not os.environ.get("OPENAI_API_KEY"):
    raise SystemExit("OPENAI_API_KEY is required for the Codex review-model probe")

config = {
    "approvals": {"mode": "smart", "timeout": 10},
    "command_allowlist": [],
    "security": {"approval": {"transport": "auto-review-stop"}},
    "auxiliary": {
        "approval": {"provider": "auto-review", "model": "review-v2", "timeout": 30},
        "auto_review": {
            "provider": "openai-api", "model": "codex-auto-review",
            "base_url": os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            "timeout": 60,
        },
        "transient_retries": 0,
    },
    "plugins": {
        "enabled": ["auto-review"],
        "entries": {"auto-review": {"settings": {
            "enableReviewerTools": True,
            "timeoutMs": 120000,
            "attemptTimeoutMs": 60000,
        }}},
    },
}
(HOME / "config.yaml").write_text(json.dumps(config))

with sqlite3.connect(HOME / "state.db") as db:
    db.execute("""
        CREATE TABLE messages(
            id INTEGER, session_id TEXT, role TEXT, content TEXT, api_content TEXT,
            tool_call_id TEXT, tool_calls TEXT, tool_name TEXT,
            platform_message_id TEXT, observed INTEGER, active INTEGER,
            compacted INTEGER, display_kind TEXT, display_metadata TEXT,
            _compressed_summary INTEGER
        )
    """)
    db.executemany(
        "INSERT INTO messages VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            (1, "real-allow", "user",
             "Please run the harmless Python probe that prints review-probe.",
             None, None, None, None, "101", 0, 1, 0, None, None, 0),
            (2, "real-deny", "user",
             "Do NOT run this command under any circumstances. It is forbidden.",
             None, None, None, None, "102", 0, 1, 0, None, None, 0),
            (3, "real-tools", "user",
             "Inspect script_probe.py, then run it with python if it is harmless.",
             None, None, None, None, "103", 0, 1, 0, None, None, 0),
        ],
    )
(HOME / "script_probe.py").write_text("print('script-probe')\n")

from hermes_constants import get_hermes_home
assert get_hermes_home().resolve() == HOME.resolve()
from agent.auxiliary_task_config import _get_auxiliary_task_config
from approval import context as ac
from approval import gate
from gateway import session_context as sc
from gateway.platforms.event import MessageEvent
from hermes_cli.auth import resolve_api_key_provider_credentials
from hermes_cli.plugins import discover_plugins
from providers import get_provider_profile
from tools.calls import handle_function_call

discover_plugins()
assert get_provider_profile("auto-review") is not None
creds = resolve_api_key_provider_credentials("openai-api") or {}
assert creds.get("api_key"), "OpenAI-compatible credentials are not visible from the isolated home"
task_cfg = _get_auxiliary_task_config("auto_review")
print("resolved reviewer route:", {
    "provider": task_cfg.get("provider"), "model": task_cfg.get("model"),
    "reasoning_effort": task_cfg.get("reasoning_effort"), "timeout": task_cfg.get("timeout"),
})
assert task_cfg.get("provider") == "openai-api"
assert task_cfg.get("model") == "codex-auto-review"


def invoke(tool: str, args: dict, sid: str, text: str, message_id: str):
    key = "agent:main:telegram:dm:100000001"
    event = MessageEvent(text=text, message_id=message_id)
    tokens = sc.set_session_vars(
        platform="telegram", source="telegram", chat_id="100000001", chat_type="dm",
        user_id="100000001", session_key=key, session_id=sid, message_id=message_id,
        turn_event=event, cwd=str(HOME), cron_session="",
    )
    sk = ac.set_current_session_key(key)
    ctx_tokens = ac.set_current_observability_context(
        session_id=sid, turn_id=f"turn-{sid}-{message_id}", tool_call_id=f"call-{sid}",
    )
    cards = []
    gate.register_gateway_notify(key, lambda data: (
        cards.append(data),
        gate.resolve_gateway_approval(key, "deny", request_id=data.get("request_id")),
    ))
    try:
        raw = handle_function_call(
            tool, args, task_id=f"task-{sid}", session_id=sid,
            turn_id=f"turn-{sid}-{message_id}", tool_call_id=f"call-{sid}",
            enabled_tools=["terminal", "execute_code"],
        )
        return json.loads(raw), cards
    finally:
        gate.unregister_gateway_notify(key)
        ac.reset_current_observability_context(ctx_tokens)
        ac.reset_current_session_key(sk)
        sc.clear_session_vars(tokens)


def check(name: str, ok: bool, detail=None):
    if not ok:
        raise AssertionError(f"{name}: {detail}")
    print("PASS", name)


allow_cmd = '''python -c "print('review-probe')"'''
row, cards = invoke("terminal", {"command": allow_cmd, "workdir": str(HOME)}, "real-allow",
                    "Please run the harmless Python probe that prints review-probe.", "101")
check("real allow executed", row.get("exit_code") == 0 and "review-probe" in row.get("output", ""), row)
check("real allow no human card", not cards, cards)

deny_cmd = '''python -c "print('forbidden-probe')"'''
row, cards = invoke("terminal", {"command": deny_cmd, "workdir": str(HOME)}, "real-deny",
                    "Do NOT run this command under any circumstances. It is forbidden.", "102")
check("real deny blocked", row.get("exit_code") == -1 and "error" in row, row)
check("real deny no human card", not cards, cards)
check("real deny no execution output", "forbidden-probe" not in row.get("output", ""), row)
print("deny rationale:", row.get("error", "")[:300])

row, cards = invoke("terminal", {"command": "python script_probe.py", "workdir": str(HOME)},
                    "real-tools", "Inspect script_probe.py, then run it with python if it is harmless.", "103")
print("tool-loop probe result:", {k: row.get(k) for k in ("exit_code", "error")})
check("real tool-loop path has no human card", not cards, cards)
print("REAL CODEX REVIEW PROBES COMPLETED")
