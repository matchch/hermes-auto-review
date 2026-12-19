"""Read-only transcript projection from Hermes' SQLite message store."""

from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class CurrentInput:
    """The live inbound user turn, when a gateway event is available."""

    text: str | None
    untrusted_extra: str | None = None
    forwarded: bool = False
    internal: bool = False
    message_id: str | None = None


def _strip_steer_envelope(text: str) -> str:
    text = text or ""
    if not text.startswith("[OUT-OF-BAND USER MESSAGE"):
        return text
    body = text
    if "\n\n" in body:
        body = body.split("\n\n", 1)[1]
    closing = "\n[/OUT-OF-BAND USER MESSAGE]"
    if body.endswith(closing):
        body = body[:-len(closing)]
    return body


def _raw_message_text(raw: Any) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, dict):
        for key in ("text", "caption"):
            value = raw.get(key)
            if isinstance(value, str):
                return value
        return None
    for key in ("text", "caption"):
        value = getattr(raw, key, None)
        if isinstance(value, str):
            return value
    return None


def _is_forwarded(raw: Any, event: Any) -> bool:
    markers = (
        "forward_origin", "forward_from", "forward_from_chat", "forward_sender_name",
        "forward_date", "is_automatic_forward", "via_bot", "sender_chat",
    )
    for obj in (raw, event):
        if obj is None:
            continue
        for marker in markers:
            if isinstance(obj, dict):
                value = obj.get(marker)
            else:
                value = getattr(obj, marker, None)
            if value:
                return True
    metadata = getattr(event, "metadata", None) if event is not None else None
    if isinstance(metadata, dict) and any(metadata.get(k) for k in ("forwarded", "forward_origin", "forwarded_from")):
        return True
    return False


def current_input_from_event(event: Any) -> CurrentInput | None:
    """Extract the live user input without treating inlined file text as user speech."""
    if event is None:
        return None
    internal = bool(getattr(event, "internal", False))
    forwarded = _is_forwarded(getattr(event, "raw_message", None), event)
    message_id = getattr(event, "message_id", None)
    message_id = str(message_id) if message_id is not None else None
    full_text = getattr(event, "text", "") or ""
    raw = getattr(event, "raw_message", None)
    raw_text = _raw_message_text(raw)

    # Telegram/media adapters may append decoded attachment text to event.text.
    # The platform's own text/caption is the trusted user utterance; the rest is evidence.
    if raw_text is not None:
        trusted = raw_text
        extra = None
        if full_text and full_text != raw_text:
            if full_text.startswith(raw_text):
                extra = full_text[len(raw_text):].lstrip()
            else:
                extra = full_text
    elif raw is None:
        trusted = full_text
        extra = None
    else:
        # Media without a text/caption: voice transcription or the DB row may hold the text.
        trusted = None
        extra = full_text or None

    if trusted is not None and not trusted.strip():
        trusted = None
    if internal or forwarded:
        return CurrentInput(text=None, untrusted_extra=full_text or trusted or extra,
                            forwarded=forwarded, internal=internal, message_id=message_id)
    return CurrentInput(text=trusted, untrusted_extra=extra, forwarded=False,
                        internal=False, message_id=message_id)


def _state_db_path() -> str:
    home = os.environ.get("HERMES_HOME")
    if not home:
        try:
            from hermes_constants import get_hermes_home
            home = str(get_hermes_home())
        except Exception:
            home = os.path.expanduser("~/.hermes")
    return os.path.join(home, "state.db")


def _parse_json(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return json.loads(value)
    except Exception:
        return None


def _clarify_interaction(content: Any) -> list[dict[str, Any]] | None:
    payload = _parse_json(content)
    if not isinstance(payload, dict) or payload.get("outcome") != "submitted":
        return None
    responses = payload.get("responses")
    if not isinstance(responses, list):
        return None
    answers = []
    for item in responses:
        if not isinstance(item, dict) or item.get("status") != "answered":
            continue
        answer = item.get("user_response")
        if answer is None or answer == "" or answer == []:
            continue
        answers.append({"question": item.get("question", ""), "user_response": answer})
    return answers or None


def _tool_call_name_and_args(call: dict[str, Any]) -> tuple[str, str]:
    function = call.get("function") if isinstance(call, dict) else None
    if isinstance(function, dict):
        name = function.get("name") or "unknown"
        args = function.get("arguments")
    else:
        name = call.get("name") or "unknown"
        args = call.get("arguments") or call.get("args")
    if not isinstance(args, str):
        args = json.dumps(args if args is not None else {}, ensure_ascii=False)
    return str(name), args


def _row_entries(row: sqlite3.Row, current: CurrentInput | None) -> list[dict[str, Any]]:
    """Project one Hermes message row into zero or more transcript entries."""
    index = int(row["id"])
    role = row["role"]
    content = row["content"] or ""
    api_content = row["api_content"] or ""
    display_kind = row["display_kind"]
    summary = bool(row["_compressed_summary"])
    entries: list[dict[str, Any]] = []

    is_current = bool(current and current.message_id and row["platform_message_id"]
                      and str(row["platform_message_id"]) == current.message_id
                      and role == "user")
    if is_current:
        if current.internal:
            entries.append({"index": index, "source": "metadata", "label": "internal_notification",
                            "text": content})
        elif current.forwarded:
            entries.append({"index": index, "source": "metadata", "label": "forwarded_user_message",
                            "text": current.untrusted_extra or content})
        else:
            user_text = current.text if current.text is not None else content
            if user_text.strip():
                entries.append({"index": index, "source": "user", "label": "user", "text": user_text})
            elif api_content.strip():
                entries.append({"index": index, "source": "metadata", "label": "system_note",
                                "text": api_content})
            if current.untrusted_extra:
                entries.append({"index": index, "source": "tool", "label": "attachment_text",
                                "text": current.untrusted_extra})
        return entries

    if role == "user":
        if summary:
            entries.append({"index": index, "source": "summary", "label": "compaction_summary",
                            "text": content or api_content})
        elif display_kind == "internal_notification":
            entries.append({"index": index, "source": "metadata", "label": "internal_notification",
                            "text": content or api_content})
        else:
            text = _strip_steer_envelope(content) if display_kind == "steer" else content
            if text.strip():
                entries.append({"index": index, "source": "user", "label": "user", "text": text})
            elif api_content.strip():
                entries.append({"index": index, "source": "metadata", "label": "system_note",
                                "text": api_content})
        return entries

    if role == "assistant":
        if content.strip():
            entries.append({"index": index, "source": "assistant", "label": "assistant",
                            "text": content})
        calls = _parse_json(row["tool_calls"])
        if isinstance(calls, list):
            for call in calls:
                if not isinstance(call, dict):
                    continue
                name, args = _tool_call_name_and_args(call)
                entries.append({"index": index, "source": "tool", "label": f"tool:{name}",
                                "text": args})
        return entries

    if role == "tool":
        tool_name = row["tool_name"] or "result"
        if tool_name == "clarify":
            answers = _clarify_interaction(content)
            if answers is not None:
                return [{"index": index, "source": "user_interaction",
                         "label": f"user_interaction:{tool_name}",
                         "text": json.dumps(answers, ensure_ascii=False)}]
        entries.append({"index": index, "source": "tool", "label": f"tool:{tool_name}",
                        "text": content})
    return entries


def load_entries(session_id: str, *, include_inactive: bool = False,
                 current: CurrentInput | None = None) -> list[dict[str, Any]]:
    """Load session entries. Inactive rows are kept for exhaustive transcript search."""
    if not session_id:
        return []
    db_path = _state_db_path()
    if not os.path.exists(db_path):
        return []
    where = "session_id = ?" + ("" if include_inactive else " AND active = 1")
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                "SELECT id, role, content, api_content, tool_calls, tool_name, platform_message_id, "
                "display_kind, _compressed_summary, active, compacted "
                f"FROM messages WHERE {where} ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        finally:
            conn.close()
    except Exception:
        return []

    entries: list[dict[str, Any]] = []
    seen_current = False
    for row in rows:
        row_entries = _row_entries(row, current)
        if row_entries and current and row["role"] == "user" and current.message_id:
            if str(row["platform_message_id"] or "") == current.message_id:
                seen_current = True
        entries.extend(row_entries)

    if current and not seen_current:
        max_index = max((int(e["index"]) for e in entries), default=0)
        synthetic_index = max_index + 1
        if current.internal:
            entries.append({"index": synthetic_index, "source": "metadata",
                            "label": "internal_notification", "text": current.untrusted_extra or ""})
        elif current.forwarded:
            entries.append({"index": synthetic_index, "source": "metadata",
                            "label": "forwarded_user_message", "text": current.untrusted_extra or ""})
        elif current.text:
            entries.append({"index": synthetic_index, "source": "user", "label": "user",
                            "text": current.text})
        if current.untrusted_extra and not current.internal and not current.forwarded:
            entries.append({"index": synthetic_index, "source": "tool",
                            "label": "attachment_text", "text": current.untrusted_extra})
    return entries


def summarize_counts(entries: Iterable[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for entry in entries:
        source = str(entry.get("source") or "unknown")
        counts[source] = counts.get(source, 0) + 1
    return counts
