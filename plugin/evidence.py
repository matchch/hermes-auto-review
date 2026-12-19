"""Bounded, read-only inspection tools available to the approval reviewer."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

SAFE_ENV_SUFFIXES = (
    ".example", ".sample", ".template", ".dist", ".defaults", ".default",
    ".schema", ".schema.example",
)
MAX_READ_BYTES = 10 * 1024 * 1024


@dataclass
class EvidenceContext:
    session_id: str
    cwd: str | None
    entries: list[dict[str, Any]]
    home: str
    extra_sensitive_paths: list[str] = field(default_factory=list)
    read_file_max_lines: int = 500
    read_file_max_chars: int = 24000
    list_dir_max_entries: int = 200
    local_filesystem: bool = True


def _posix(path: str) -> str:
    return path.replace("\\", "/").rstrip("/")


def _hermes_home() -> str:
    home = os.environ.get("HERMES_HOME")
    if not home:
        try:
            from hermes_constants import get_hermes_home
            home = str(get_hermes_home())
        except Exception:
            home = os.path.expanduser("~/.hermes")
    return os.path.realpath(os.path.expanduser(home))


def match_sensitive_path(path: str, *, direction: str = "read",
                         home: str | None = None,
                         extra_sensitive_paths: list[str] | None = None) -> str | None:
    """Return the matched sensitive-path rule, or None."""
    if not isinstance(path, str) or not path.strip():
        return None
    home = os.path.realpath(os.path.expanduser(home or "~"))
    spellings = []
    for candidate in (os.path.abspath(os.path.expanduser(path)),
                      os.path.realpath(os.path.expanduser(path))):
        normalized = _posix(candidate)
        if normalized not in spellings:
            spellings.append(normalized)
    home_posix = _posix(home)
    lower_home = home_posix.lower()
    hermes_home = _posix(_hermes_home())

    protected = {
        _posix(os.path.join(hermes_home, name)).lower()
        for name in ("config.yaml", "auth.json", "state.db", "state.db-wal", "state.db-shm")
    }
    for spelling in spellings:
        if spelling.lower() in protected:
            return "host-config"

    for raw_spelling in spellings:
        lower = raw_spelling.lower()
        base_name = lower.split("/")[-1] or ""

        if (base_name == ".env" or base_name.startswith(".env.")) and not any(
            base_name == suffix or base_name.endswith(suffix) for suffix in SAFE_ENV_SUFFIXES
        ):
            return "*.env*"

        if (
            lower.startswith(f"{lower_home}/.ssh/") or lower == f"{lower_home}/.ssh"
            or "/.ssh/" in lower
            or re.match(r"^id_(rsa|dsa|ecdsa|ed25519)(\.|$)", base_name)
            or base_name.endswith((".pem", ".key", ".pfx", ".p12", ".kdbx"))
        ):
            return "ssh/private-key"

        if (
            lower.startswith(f"{lower_home}/.aws/") or lower == f"{lower_home}/.aws"
            or lower.startswith(f"{lower_home}/.kube/") or lower == f"{lower_home}/.kube"
            or lower in {
                f"{lower_home}/.npmrc", f"{lower_home}/.pypirc",
                f"{lower_home}/.git-credentials", f"{lower_home}/.netrc",
                f"{lower_home}/.docker/config.json",
            }
            or re.search(
                r"(?:^|/)(?:client_secret|service[-_]?account|credentials)[^/]*\.json$", lower
            )
        ):
            return "credential-store"

        if (
            lower.startswith(f"{lower_home}/.codex/") or lower == f"{lower_home}/.codex"
            or lower.startswith(f"{lower_home}/.gnupg/") or lower == f"{lower_home}/.gnupg"
        ):
            return "local-cli-auth"

        if direction == "write" and (
            "/.git/hooks/" in lower or lower.endswith("/.git/hooks")
            or lower.endswith("/.git/config")
        ):
            return ".git/hooks-or-config"

    for raw_extra in extra_sensitive_paths or []:
        if not isinstance(raw_extra, str) or not raw_extra.strip():
            continue
        expanded = os.path.realpath(os.path.expanduser(raw_extra.strip()))
        for spelling in spellings:
            if spelling == expanded or spelling.startswith(expanded.rstrip("/") + "/"):
                return f"custom:{raw_extra.strip()}"
    return None


def _resolve_target_path(raw_path: Any, context: EvidenceContext) -> tuple[str | None, str | None]:
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None, "Missing required parameter: path"
    expanded = os.path.expanduser(raw_path.strip())
    if not os.path.isabs(expanded):
        if not context.cwd:
            return None, "Relative path cannot be resolved because the action cwd is unknown; use an absolute path."
        expanded = os.path.join(context.cwd, expanded)
    return os.path.abspath(expanded), None


def _binary_sample(path: str) -> bool:
    with open(path, "rb") as handle:
        sample = handle.read(8192)
    return b"\x00" in sample


def run_read_file(args: dict[str, Any], context: EvidenceContext) -> dict[str, Any]:
    if not context.local_filesystem:
        return {"error": "Execution backend is not local; the reviewer cannot inspect remote files."}
    target, error = _resolve_target_path(args.get("path"), context)
    if error or target is None:
        return {"error": error}
    rule = match_sensitive_path(target, home=context.home,
                                extra_sensitive_paths=context.extra_sensitive_paths)
    if rule:
        return {"error": f"Blocked: reading sensitive path ({rule}) is not permitted for the reviewer."}
    if not os.path.exists(target):
        return {"error": f"File not found: {target}"}
    try:
        stat = os.stat(target)
    except OSError as exc:
        return {"error": f"Unable to stat path: {exc}"}
    if os.path.isdir(target):
        return {"error": f"Path is a directory; use list_dir instead: {target}"}
    if not os.path.isfile(target):
        return {"error": f"Path is not a regular file: {target}"}
    if stat.st_size > MAX_READ_BYTES:
        return {"error": f"File exceeds 10MB read limit ({stat.st_size} bytes): {target}"}
    if _binary_sample(target):
        return {"error": f"Binary file is not readable by this tool: {target}"}
    try:
        with open(target, "rb") as handle:
            data = handle.read()
        text = data.decode("utf-8", errors="replace")
    except OSError as exc:
        return {"error": f"Unable to read file: {exc}"}

    lines = text.splitlines()
    total_lines = len(lines)
    try:
        start_line = max(1, int(args.get("start_line") or 1))
    except Exception:
        return {"error": "start_line must be a positive integer"}
    default_end = start_line + min(context.read_file_max_lines, 500) - 1
    try:
        end_line = int(args["end_line"]) if args.get("end_line") is not None else default_end
    except Exception:
        return {"error": "end_line must be a positive integer"}
    max_lines = min(context.read_file_max_lines, 500)
    if end_line < start_line:
        return {"error": "end_line must be greater than or equal to start_line"}
    end_line = min(end_line, start_line + max_lines - 1, total_lines if total_lines else start_line)

    selected = []
    chars = 0
    last_line = start_line - 1
    truncated_by_chars = False
    for line_no in range(start_line, min(end_line, total_lines) + 1):
        formatted = f"{line_no}|{lines[line_no - 1]}"
        if chars + len(formatted) + 1 > context.read_file_max_chars:
            truncated_by_chars = True
            break
        selected.append(formatted)
        chars += len(formatted) + 1
        last_line = line_no

    truncated = truncated_by_chars or last_line < total_lines
    result: dict[str, Any] = {
        "path": target,
        "sizeBytes": stat.st_size,
        "totalLines": total_lines,
        "returnedLines": f"{start_line}-{last_line}" if last_line >= start_line else "",
        "truncated": truncated,
        "content": "\n".join(selected),
    }
    if truncated:
        result["hint"] = f"Use start_line={last_line + 1} to inspect further lines if needed."
    return result


def run_list_dir(args: dict[str, Any], context: EvidenceContext) -> dict[str, Any]:
    if not context.local_filesystem:
        return {"error": "Execution backend is not local; the reviewer cannot inspect remote directories."}
    target, error = _resolve_target_path(args.get("path"), context)
    if error or target is None:
        return {"error": error}
    rule = match_sensitive_path(target, home=context.home,
                                extra_sensitive_paths=context.extra_sensitive_paths)
    if rule:
        return {"error": f"Blocked: listing sensitive directory ({rule}) is not permitted for the reviewer."}
    if not os.path.exists(target):
        return {"error": f"Directory not found: {target}"}
    if not os.path.isdir(target):
        return {"error": f"Path is not a directory: {target}"}
    try:
        dir_entries = list(os.scandir(target))
    except OSError as exc:
        return {"error": f"Failed to list directory: {exc}"}

    configured_max = max(1, min(int(context.list_dir_max_entries or 200), 200))
    requested = args.get("max_entries")
    max_entries = configured_max
    if isinstance(requested, int) and requested >= 1:
        max_entries = min(requested, configured_max)

    def sort_key(entry: os.DirEntry[str]):
        try:
            is_dir = entry.is_dir(follow_symlinks=False)
        except OSError:
            is_dir = False
        return (0 if is_dir else 1, entry.name.lower())

    dir_entries.sort(key=sort_key)
    sliced = dir_entries[:max_entries]
    items = []
    for entry in sliced:
        full = os.path.join(target, entry.name)
        sensitive = bool(match_sensitive_path(
            full, home=context.home, extra_sensitive_paths=context.extra_sensitive_paths
        ))
        try:
            if entry.is_dir(follow_symlinks=False):
                entry_type = "dir"
            elif entry.is_symlink():
                entry_type = "symlink"
            elif entry.is_file(follow_symlinks=False):
                entry_type = "file"
            else:
                entry_type = "other"
        except OSError:
            entry_type = "other"
        item: dict[str, Any] = {"name": entry.name, "type": entry_type}
        if entry_type == "file":
            try:
                item["size"] = entry.stat(follow_symlinks=False).st_size
            except OSError:
                pass
        if sensitive:
            item["sensitive"] = True
        items.append(item)
    result = {
        "path": target,
        "totalEntries": len(dir_entries),
        "returnedEntries": len(items),
        "truncated": len(dir_entries) > len(items),
        "entries": items,
    }
    return result


def _snippet(text: str, needle: str, radius: int = 220) -> str:
    lower = text.lower()
    pos = lower.find(needle.lower())
    if pos < 0:
        return text[:radius * 2]
    start = max(0, pos - radius)
    end = min(len(text), pos + len(needle) + radius)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""
    return prefix + text[start:end] + suffix


def run_search_transcript(args: dict[str, Any], context: EvidenceContext) -> dict[str, Any]:
    query = args.get("query")
    if not isinstance(query, str) or not query.strip():
        return {"error": "Missing required parameter: query"}
    needle = query.strip()
    source_filter = args.get("source")
    if source_filter not in (None, "user", "user_interaction", "assistant", "tool", "metadata", "summary"):
        return {"error": f"Invalid source filter: {source_filter}"}
    try:
        limit = max(1, min(int(args.get("limit") or 10), 20))
    except Exception:
        return {"error": "limit must be an integer from 1 to 20"}

    matches = []
    total = 0
    for entry in context.entries:
        if source_filter and entry.get("source") != source_filter:
            continue
        text = str(entry.get("text") or "")
        if needle.lower() not in text.lower():
            continue
        total += 1
        if len(matches) < limit:
            matches.append({
                "index": entry.get("index"),
                "source": entry.get("source"),
                "label": entry.get("label"),
                "snippet": _snippet(text, needle),
                "chars": len(text),
            })
    return {"query": needle, "totalMatches": total, "returnedMatches": len(matches),
            "matches": matches, "truncated": total > len(matches)}


def run_read_transcript_step(args: dict[str, Any], context: EvidenceContext) -> dict[str, Any]:
    try:
        start_index = int(args.get("start_index"))
    except Exception:
        return {"error": "Missing or invalid required parameter: start_index"}
    try:
        end_index = int(args["end_index"]) if args.get("end_index") is not None else start_index
    except Exception:
        return {"error": "end_index must be an integer"}
    if end_index < start_index:
        return {"error": "end_index must be greater than or equal to start_index"}
    if end_index - start_index > 9:
        return {"error": "Requested span exceeds 10 transcript entries per call."}
    try:
        char_offset = max(0, int(args.get("char_offset") or 0))
    except Exception:
        return {"error": "char_offset must be a non-negative integer"}
    try:
        max_chars = max(1, min(int(args.get("max_chars") or 12000), 24000))
    except Exception:
        return {"error": "max_chars must be an integer from 1 to 24000"}

    selected = [e for e in context.entries if start_index <= int(e.get("index", -1)) <= end_index]
    if not selected:
        return {"error": f"No transcript entries found between {start_index} and {end_index}."}
    selected.sort(key=lambda e: (int(e.get("index", 0)), 0 if e.get("source") == "assistant" else 1))

    out = []
    budget = max_chars
    for entry in selected:
        text = str(entry.get("text") or "")
        sliced = text[char_offset:char_offset + budget] if budget > 0 else ""
        item = {
            "index": entry.get("index"),
            "source": entry.get("source"),
            "label": entry.get("label"),
            "chars": len(text),
            "returnedChars": len(sliced),
            "content": sliced,
            "truncated": char_offset + len(sliced) < len(text),
        }
        if budget > 0:
            budget -= len(sliced)
            out.append(item)
        else:
            break
    return {"entries": out, "returnedEntries": len(out),
            "omittedByBudget": len(selected) - len(out)}


def execute_tool(name: str, arguments: dict[str, Any], context: EvidenceContext) -> str:
    if name == "read_file":
        result = run_read_file(arguments, context)
    elif name == "list_dir":
        result = run_list_dir(arguments, context)
    elif name == "search_transcript":
        result = run_search_transcript(arguments, context)
    elif name == "read_transcript_step":
        result = run_read_transcript_step(arguments, context)
    else:
        result = {"error": f"Unknown reviewer tool: {name}"}
    return json.dumps(result, ensure_ascii=False)


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a local text file (read-only) to inspect scripts, configs, or Makefiles relevant "
                "to judging the planned action. Supports 1-based inclusive line ranges. Sensitive "
                "credential files are blocked."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string",
                             "description": "Absolute path or path relative to the command cwd."},
                    "start_line": {"type": "integer",
                                   "description": "Optional 1-based start line (inclusive). Defaults to 1."},
                    "end_line": {"type": "integer",
                                 "description": "Optional 1-based end line (inclusive). Defaults to start_line + 499 (max 500 lines / 24000 chars per call)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": (
                "List entries in a local directory (read-only) to see what scripts or files exist "
                "before reading them. Sensitive credential directories are blocked."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string",
                             "description": "Absolute path or path relative to the command cwd."},
                    "max_entries": {"type": "integer",
                                    "description": "Optional max number of entries to return (1-200, default 200)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_transcript_step",
            "description": (
                "Read full untruncated content of one or more main-session transcript entries by step "
                "index (read-only). Use when a transcript entry is truncated or omitted and you need exact details."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "start_index": {"type": "integer",
                                    "description": "Start step index (inclusive) as shown in the transcript JSONL index field."},
                    "end_index": {"type": "integer",
                                  "description": "Optional end step index (inclusive, defaults to start_index, max span 10)."},
                    "char_offset": {"type": "integer",
                                    "description": "Optional 0-based character offset within each returned entry for pagination."},
                    "max_chars": {"type": "integer",
                                  "description": "Optional max characters to return in total (defaults to 12000)."},
                },
                "required": ["start_index"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_transcript",
            "description": (
                "Search the full main-session transcript by case-insensitive substring (read-only). Use "
                "to locate earlier user instructions, prohibitions, errors, or omitted tool outputs by keyword."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string",
                              "description": "Case-insensitive substring to search for."},
                    "source": {"type": "string",
                               "enum": ["user", "user_interaction", "assistant", "tool", "metadata", "summary"],
                               "description": "Optional filter by entry source type."},
                    "limit": {"type": "integer",
                              "description": "Optional max matches to return (1-20, default 10)."},
                },
                "required": ["query"],
            },
        },
    },
]
