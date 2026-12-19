"""Native Hermes approval reviewer plugin.

The plugin intercepts Hermes' existing smart-approval model call, runs an
evidence-based review loop against Hermes' own transcript/state, and returns
APPROVE or DENY to the stock gate. A deny-only approval transport prevents the
interactive host from falling back to a human prompt. The tool-execution
middleware supplies exact action arguments and puts the reviewer's rationale
onto the blocked tool result returned to the agent.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextvars import ContextVar
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

from . import reviewer, transcript

logger = logging.getLogger(__name__)

_current: ContextVar["ReviewContext | None"] = ContextVar("hermes_auto_review_context", default=None)
_REVIEWER = reviewer.Reviewer()
_PLUGIN_CTX: Any = None


@dataclass
class ReviewContext:
    tool_name: str
    tool_input: dict[str, Any]
    details: dict[str, Any]
    session_id: str
    turn_anchor: str
    evidence_cwd: str | None
    evidence_local_fs: bool
    entries: list[dict[str, Any]]
    evidence_entries: list[dict[str, Any]]
    result: reviewer.ReviewResult | None = None


def _approval_value(name: str, kwargs: dict[str, Any], default: str = "") -> str:
    value = kwargs.get(name)
    if value:
        return str(value)
    try:
        from approval import context as ac
        value = getattr(ac, f"_approval_{name}").get()
    except Exception:
        value = None
    return str(value or default)


def _live_event() -> Any:
    try:
        from gateway import session_context as sc
        return sc._SESSION_TURN_EVENT.get()
    except Exception:
        return None


def _terminal_target(args: dict[str, Any], task_id: str) -> tuple[str | None, str, bool]:
    try:
        import tools.terminal_tool as tt
        from terminal_backends.backends import task_env_type
        cfg = tt._get_env_config()
        overrides = tt.resolve_task_overrides(task_id)
        backend = task_env_type(cfg, overrides)
        base = (overrides.get("cwd") or tt.get_session_cwd(tt.session_cwd_key(task_id))
                or cfg.get("cwd") or os.getcwd())
        workdir = args.get("workdir")
        if isinstance(workdir, str) and workdir.strip():
            raw = os.path.expanduser(workdir.strip())
            cwd = raw if os.path.isabs(raw) else os.path.normpath(os.path.join(base, raw))
        else:
            cwd = base
        return cwd, backend, backend == "local"
    except Exception as exc:
        logger.debug("Auto review: terminal cwd fallback: %s", exc)
        workdir = args.get("workdir")
        cwd = workdir if isinstance(workdir, str) and os.path.isabs(workdir) else os.getcwd()
        return cwd, "local", True


def _execute_code_target(task_id: str) -> tuple[str | None, str, bool, str]:
    backend = "local"
    local = True
    mode = "project"
    base = None
    try:
        import tools.terminal_tool as tt
        from terminal_backends.backends import task_env_type
        cfg = tt._get_env_config()
        overrides = tt.resolve_task_overrides(task_id)
        backend = task_env_type(cfg, overrides)
        base = (overrides.get("cwd") or tt.get_session_cwd(tt.session_cwd_key(task_id))
                or cfg.get("cwd") or os.getcwd())
    except Exception as exc:
        logger.debug("Auto review: execute_code backend fallback: %s", exc)
        base = os.getcwd()
    if backend != "local":
        return base, backend, False, mode
    try:
        import tools.code_execution_tool as ce
        from tools.code_execution_env import _child_cwd_ladder
        mode = ce._get_execution_mode()
        if mode == "project":
            child_cwd, _missing = _child_cwd_ladder(mode, "", task_id=task_id or "")
            return (child_cwd or None), backend, True, mode
        return None, backend, True, mode
    except Exception as exc:
        logger.debug("Auto review: execute_code cwd fallback: %s", exc)
        return base, backend, True, mode


def _build_details(tool_name: str, args: dict[str, Any], task_id: str,
                   tool_call_id: str) -> tuple[dict[str, Any], str | None, bool]:
    request_id = f"auto-review-{uuid.uuid4().hex}"
    if tool_name == "terminal":
        cwd, backend, local = _terminal_target(args, task_id)
        command = str(args.get("command") or "")
        access_intent = {
            "surface": "terminal",
            "cwd": cwd,
            "cwdKnown": cwd is not None,
            "backend": backend,
            "localFilesystem": local,
            "background": bool(args.get("background", False)),
            "timeout": args.get("timeout"),
        }
        details = {
            "requestId": request_id,
            "source": "tool_call",
            "toolCallId": tool_call_id or "unknown",
            "toolName": "terminal",
            "command": command,
            "surface": "terminal",
            "accessIntent": access_intent,
        }
        return details, cwd if local else None, local

    cwd, backend, local, mode = _execute_code_target(task_id)
    command = str(args.get("code") or "")
    access_intent = {
        "surface": "execute_code",
        "cwd": cwd,
        "cwdKnown": cwd is not None,
        "backend": backend,
        "localFilesystem": local,
        "executionMode": mode,
        "reset": bool(args.get("reset", False)),
    }
    details = {
        "requestId": request_id,
        "source": "tool_call",
        "toolCallId": tool_call_id or "unknown",
        "toolName": "execute_code",
        "command": command,
        "surface": "execute_code",
        "accessIntent": access_intent,
    }
    return details, cwd if local else None, local


def _last_trusted_index(entries: list[dict[str, Any]]) -> int | None:
    indices = [int(e.get("index", -1)) for e in entries
               if e.get("source") in ("user", "user_interaction")]
    return max(indices) if indices else None


def _make_review_context(tool_name: str, args: dict[str, Any], kwargs: dict[str, Any]) -> ReviewContext:
    session_id = _approval_value("session_id", kwargs)
    turn_id = _approval_value("turn_id", kwargs)
    tool_call_id = _approval_value("tool_call_id", kwargs)
    task_id = _approval_value("task_id", kwargs)
    current = transcript.current_input_from_event(_live_event())
    entries = transcript.load_entries(session_id, include_inactive=False, current=current)
    evidence_entries = transcript.load_entries(session_id, include_inactive=True, current=current)
    details, evidence_cwd, local = _build_details(tool_name, dict(args), task_id, tool_call_id)
    turn_anchor = turn_id
    if not turn_anchor and current and current.message_id:
        turn_anchor = current.message_id
    if not turn_anchor:
        trusted_index = _last_trusted_index(entries)
        turn_anchor = str(trusted_index) if trusted_index is not None else "default"
    return ReviewContext(
        tool_name=tool_name,
        tool_input=dict(args),
        details=details,
        session_id=session_id,
        turn_anchor=str(turn_anchor),
        evidence_cwd=evidence_cwd,
        evidence_local_fs=local,
        entries=entries,
        evidence_entries=evidence_entries,
    )


def _rewrite_blocked_result(result: Any, message: str) -> Any:
    """Replace the host's generic deny text with the reviewer's rationale."""
    is_string = isinstance(result, str)
    if is_string:
        try:
            data = json.loads(result)
        except Exception:
            return result
    elif isinstance(result, dict):
        data = dict(result)
    else:
        return result
    if not isinstance(data, dict):
        return result

    haystack_parts = [str(data.get("error") or ""), str(data.get("message") or ""),
                      str(data.get("user_summary") or "")]
    haystack = "\n".join(haystack_parts).lower()
    blocked = (
        data.get("approved") is False
        or data.get("status") in ("blocked", "denied")
        or any(token in haystack for token in (
            "blocked", "denied", "not consented", "do not retry", "approval", "自动审核",
        ))
    )
    if not blocked:
        return result

    if "error" in data or not any(k in data for k in ("message", "user_summary")):
        data["error"] = message
    if "message" in data:
        data["message"] = message
    if "user_summary" in data:
        data["user_summary"] = message
    if data.get("status") not in ("blocked", "denied"):
        # Preserve host status vocabulary where possible, but make the denial explicit.
        if data.get("status") not in (None, "", "error"):
            data["status"] = "blocked"
    return json.dumps(data, ensure_ascii=False) if is_string else data


def _middleware(tool_name: str, args: dict[str, Any], next_call, **kwargs: Any) -> Any:
    if tool_name not in ("terminal", "execute_code"):
        return next_call()
    try:
        ctx = _make_review_context(tool_name, args, kwargs)
    except Exception as exc:
        logger.warning("Auto review: could not prepare review context: %s: %s", type(exc).__name__, exc)
        return next_call()
    token = _current.set(ctx)
    try:
        result = next_call()
    finally:
        _current.reset(token)
    if ctx.result is not None and ctx.result.outcome != "allow":
        return _rewrite_blocked_result(result, ctx.result.message or ctx.result.rationale)
    return result


def _parse_native_command(messages: list[dict[str, Any]]) -> tuple[str, str]:
    for message in messages:
        if message.get("role") != "user":
            continue
        content = str(message.get("content") or "")
        start = content.find("<command>")
        end = content.find("</command>", start + 1)
        if start >= 0 and end > start:
            command = content[start + len("<command>"):end].strip("\n")
            description = ""
            marker = "was flagged as:"
            pos = content.find(marker)
            if pos >= 0:
                description = content[pos + len(marker):].split("\n", 1)[0].strip()
            return command, description
    return "", ""


def _complete_review_request(model: str, messages: list[dict[str, Any]]) -> str:
    ctx = _current.get()
    if ctx is None:
        logger.warning("Auto review: smart approval request arrived without a tool context; denying")
        return "DENY"
    settings = reviewer.load_settings(_PLUGIN_CTX) if _PLUGIN_CTX is not None else reviewer.ReviewSettings()
    route_fingerprint, operator_policy = reviewer.load_runtime_config()
    try:
        result = _REVIEWER.review(
            session_id=ctx.session_id,
            turn_anchor=ctx.turn_anchor,
            tool_name=ctx.tool_name,
            tool_input=ctx.tool_input,
            details=ctx.details,
            evidence_cwd=ctx.evidence_cwd,
            evidence_local_fs=ctx.evidence_local_fs,
            entries=ctx.entries,
            evidence_entries=ctx.evidence_entries,
            settings=settings,
            route_fingerprint=route_fingerprint,
            operator_policy=operator_policy,
        )
    except Exception as exc:
        logger.warning("Auto review failed before model review: %s: %s", type(exc).__name__, exc)
        result = reviewer.ReviewResult(
            outcome="deny", rationale="Automatic review failed; the action was denied.",
            message="Automatic review failed; the action was denied.", failure="internal-error",
        )
    ctx.result = result
    return "APPROVE" if result.outcome == "allow" else "DENY"


class _Completions:
    def create(self, *args: Any, **kwargs: Any) -> Any:
        model = str(kwargs.get("model") or "review-v2")
        messages = kwargs.get("messages") or []
        answer = _complete_review_request(model, messages)
        try:
            from openai.types.chat import ChatCompletion
            return ChatCompletion(
                id="auto-review",
                created=int(time.time()),
                model=model,
                object="chat.completion",
                choices=[{
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": answer},
                }],
            )
        except Exception:
            return SimpleNamespace(
                id="auto-review", model=model,
                choices=[SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(role="assistant", content=answer),
                )],
            )


class ReviewClient:
    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True

    def __init__(self, **kwargs: Any) -> None:
        self.chat = SimpleNamespace(completions=_Completions())


class ReviewProfile(ProviderProfile):
    def create_client(self, **kwargs: Any) -> Any:
        return ReviewClient(**kwargs)

    def resolve_api_key_secret(self) -> tuple[str, str]:
        return "local-dispatch-only", "local"


def _stop_transport(request: Any) -> Any:
    return request.respond("deny")


def register(ctx: Any) -> None:
    global _PLUGIN_CTX
    _PLUGIN_CTX = ctx
    ctx.register_middleware("tool_execution", _middleware)
    ctx.register_approval_transport("auto-review-stop", _stop_transport)
    ctx.register_auxiliary_task(
        "auto_review",
        display_name="Auto Review",
        description="Context-aware automatic approval reviewer for Hermes",
        defaults={"provider": "auto", "timeout": 60},
    )
    register_provider(ReviewProfile(
        name="auto-review",
        display_name="Auto Review (approval dispatcher)",
        description="Local in-process dispatcher used only by the auto-review plugin",
        auth_type="api_key",
        env_vars=("AUTO_REVIEW_DISPATCH",),
        base_url="https://auto-review.invalid/v1",
        hidden=True,
        supports_vision=False,
        fallback_models=("review-v2",),
    ))
