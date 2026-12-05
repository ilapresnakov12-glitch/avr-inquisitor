"""AVR Inquisitor: technical assistant-verifier for the Archive Office of Remfar.

A fixed-tool agent over an explicitly allowed Google Drive folder. The model
never talks to Google Drive directly: every read goes through these programmatic
tools, which check the file's parent folder server-side before downloading a
single byte, decode the payload without passing it through the model, and return
verbatim content with physical line numbers.

The agent has NO authority to register audit findings (AUD): it reports
discrepancies as observations only.
"""

from __future__ import annotations

import base64
import difflib
import hashlib
import json
import os
import re
import time
from typing import Any

from mistralai import agents

_ALLOWED_FOLDER_ID = os.environ.get(
    "AVR_ALLOWED_FOLDER_ID", "1A7gIJ7dLyoybLcPU3mPOCI2ZUsl6vp6Q"
)
_STARTUP_PROMPT_FILE_ID = os.environ.get(
    "AVR_STARTUP_PROMPT_FILE_ID", "1ZNqFG7981AaJdldIgdngVkYVtPf1USWO"
)
_MAX_SEARCH_HITS = 50
_MAX_DIFF_LINES = 50
_MAX_CACHE_BYTES = 20_000_000

_CONNECTOR = "google_drive_mcp"

# file_id -> {"size", "md5", "modified_time", "sha256", "text"}
_CACHE: dict[str, dict[str, Any]] = {}
_STATS: dict[str, dict[str, float]] = {}


def _stat(tool: str, seconds: float) -> None:
    entry = _STATS.setdefault(tool, {"calls": 0, "total_seconds": 0.0})
    entry["calls"] += 1
    entry["total_seconds"] = round(entry["total_seconds"] + seconds, 3)


def _client() -> Any:
    from mistralai.workflows.client import get_mistral_client
    from mistralai.workflows.core.auth import RunAs

    return get_mistral_client(run_as=RunAs.EXECUTOR)


async def _connector_json(call: Any) -> Any:
    response = await call
    raw = "".join(block.text for block in response.content if getattr(block, "text", None))
    return json.loads(raw)


def _check_meta(meta: dict[str, Any]) -> None:
    if meta.get("parent_id") != _ALLOWED_FOLDER_ID:
        raise agents.ToolError(
            "The file is not in the allowed folder; the request is refused."
        )


async def _metadata(client: Any, file_id: str) -> dict[str, Any]:
    return await _connector_json(client.beta.connectors.call_tool_async(
        connector_id_or_name=_CONNECTOR,
        tool_name="get_file_metadata",
        arguments={"file_id": file_id},
    ))


async def _fetch(client: Any, file_id: str) -> dict[str, Any]:
    """Download, decode and cache a file from the allowed folder, server-side."""
    meta = await _metadata(client, file_id)
    _check_meta(meta)
    md5 = meta.get("md5_checksum") or ""
    if file_id in _CACHE:
        cached = _CACHE[file_id]
        if cached.get("md5") == md5 and cached.get("modified_time") == meta.get("modified_time"):
            cached["cache_hit"] = True
            return cached
    started = time.monotonic()
    download = await _connector_json(client.beta.connectors.call_tool_async(
        connector_id_or_name=_CONNECTOR,
        tool_name="download_file_content",
        arguments={"file_id": file_id},
    ))
    data = base64.b64decode(download["content"])
    if len(_CACHE) >= 32 or sum(c["size"] for c in _CACHE.values()) + len(data) > _MAX_CACHE_BYTES:
        _CACHE.clear()
    entry = {
        "title": meta.get("title"),
        "size": len(data),
        "md5": hashlib.md5(data).hexdigest(),
        "sha256": hashlib.sha256(data).hexdigest(),
        "modified_time": meta.get("modified_time"),
        "text": data.decode("utf-8", errors="replace"),
        "cache_hit": False,
        "fetch_seconds": round(time.monotonic() - started, 3),
    }
    _CACHE[file_id] = entry
    return entry


def _lines(entry: dict[str, Any]) -> list[str]:
    return entry["text"].split("\r\n") if "\r\n" in entry["text"] else entry["text"].split("\n")


@agents.tool(model_access="direct")
async def list_files() -> dict[str, Any]:
    """List the files in the allowed Google Drive folder: title, file id, size, modified time."""
    started = time.monotonic()
    client = _client()
    result = await _connector_json(client.beta.connectors.call_tool_async(
        connector_id_or_name=_CONNECTOR,
        tool_name="search_files",
        arguments={"query": f"'{_ALLOWED_FOLDER_ID}' in parents"},
    ))
    files = [
        {
            "file_id": f.get("id"),
            "title": f.get("title"),
            "size": f.get("file_size"),
            "mime_type": f.get("mime_type"),
            "modified_time": f.get("modified_time"),
        }
        for f in result.get("files", [])
        if f.get("parent_id") == _ALLOWED_FOLDER_ID
    ]
    _stat("list_files", time.monotonic() - started)
    return {"folder_id": _ALLOWED_FOLDER_ID, "count": len(files), "files": files}


@agents.tool(model_access="direct")
async def file_info(file_id: str) -> dict[str, Any]:
    """Show metadata of a file in the allowed folder: title, size, md5, modified time.

    Args:
        file_id: Google Drive file id. The file must be in the allowed folder.
    """
    started = time.monotonic()
    client = _client()
    meta = await _metadata(client, file_id)
    _check_meta(meta)
    _stat("file_info", time.monotonic() - started)
    return {
        "file_id": file_id,
        "title": meta.get("title"),
        "size": meta.get("file_size"),
        "mime_type": meta.get("mime_type"),
        "md5": meta.get("md5_checksum"),
        "modified_time": meta.get("modified_time"),
    }


@agents.tool(model_access="direct")
async def verify_checksum(
    file_id: str,
    expected_md5: str | None = None,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Compute a file's size, MD5 and SHA-256 server-side and compare them with the
    expected reference values when provided. Bytes never pass through the model.

    Args:
        file_id: Google Drive file id. The file must be in the allowed folder.
        expected_md5: reference MD5 to compare with (optional).
        expected_sha256: reference SHA-256 to compare with (optional).
    """
    started = time.monotonic()
    client = _client()
    entry = await _fetch(client, file_id)
    result = {
        "file_id": file_id,
        "title": entry["title"],
        "size_bytes": entry["size"],
        "md5": entry["md5"],
        "sha256": entry["sha256"],
        "md5_matches": (entry["md5"] == expected_md5.lower()) if expected_md5 else None,
        "sha256_matches": (entry["sha256"] == expected_sha256.lower()) if expected_sha256 else None,
        "cache_hit": entry["cache_hit"],
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    _stat("verify_checksum", time.monotonic() - started)
    return result


@agents.tool(model_access="direct")
async def extract_lines(
    file_id: str,
    start_line: int,
    end_line: int,
) -> dict[str, Any]:
    """Extract physical lines verbatim, numbered as in the file itself.

    Args:
        file_id: Google Drive file id. The file must be in the allowed folder.
        start_line: first physical line number to extract (1-based).
        end_line: last physical line number to extract (inclusive).
    """
    if start_line < 1 or end_line < start_line:
        raise agents.ToolError("start_line must be >= 1 and end_line >= start_line.")
    if end_line - start_line + 1 > 200:
        raise agents.ToolError("At most 200 lines per call; narrow the range.")
    started = time.monotonic()
    client = _client()
    entry = await _fetch(client, file_id)
    lines = _lines(entry)
    extracted = [
        {"line": n, "text": lines[n - 1]}
        for n in range(start_line, min(end_line, len(lines)) + 1)
    ]
    result = {
        "file_id": file_id,
        "title": entry["title"],
        "total_lines": len(lines),
        "requested_range": [start_line, end_line],
        "lines": extracted,
        "cache_hit": entry["cache_hit"],
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    _stat("extract_lines", time.monotonic() - started)
    return result


@agents.tool(model_access="direct")
async def search_lines(
    file_id: str,
    pattern: str,
    max_hits: int = 20,
) -> dict[str, Any]:
    """Find lines containing a substring or regular expression; returns physical
    line numbers and verbatim text of every match.

    Args:
        file_id: Google Drive file id. The file must be in the allowed folder.
        pattern: substring or Python regular expression to search for.
        max_hits: maximum number of matches to return (1..50).
    """
    max_hits = max(1, min(int(max_hits), _MAX_SEARCH_HITS))
    started = time.monotonic()
    client = _client()
    entry = await _fetch(client, file_id)
    lines = _lines(entry)
    try:
        regex = re.compile(pattern)
    except re.error:
        regex = None
    hits = []
    for number, text in enumerate(lines, start=1):
        matched = regex.search(text) if regex else (pattern.lower() in text.lower())
        if matched:
            hits.append({"line": number, "text": text})
            if len(hits) >= max_hits:
                break
    result = {
        "file_id": file_id,
        "title": entry["title"],
        "pattern": pattern,
        "total_lines": len(lines),
        "hits_returned": len(hits),
        "hits": hits,
        "cache_hit": entry["cache_hit"],
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    _stat("search_lines", time.monotonic() - started)
    return result


@agents.tool(model_access="direct")
async def read_requisites(file_id: str, max_lines: int = 25) -> dict[str, Any]:
    """Read the requisites (header block) of a document: its first physical lines,
    returned verbatim with line numbers.

    Args:
        file_id: Google Drive file id. The file must be in the allowed folder.
        max_lines: how many first lines to return (1..60).
    """
    max_lines = max(1, min(int(max_lines), 60))
    started = time.monotonic()
    client = _client()
    entry = await _fetch(client, file_id)
    lines = _lines(entry)
    result = {
        "file_id": file_id,
        "title": entry["title"],
        "size_bytes": entry["size"],
        "md5": entry["md5"],
        "sha256": entry["sha256"],
        "modified_time": entry["modified_time"],
        "total_lines": len(lines),
        "lines": [{"line": n, "text": lines[n - 1]} for n in range(1, min(max_lines, len(lines)) + 1)],
        "cache_hit": entry["cache_hit"],
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    _stat("read_requisites", time.monotonic() - started)
    return result


@agents.tool(model_access="direct")
async def compare_files(file_id_a: str, file_id_b: str) -> dict[str, Any]:
    """Programmatically compare two revisions of a document from the allowed
    folder: checksums, sizes and the first differing physical lines.

    Args:
        file_id_a: first Google Drive file id (earlier revision).
        file_id_b: second Google Drive file id (later revision).
    """
    started = time.monotonic()
    client = _client()
    a = await _fetch(client, file_id_a)
    b = await _fetch(client, file_id_b)
    a_lines, b_lines = _lines(a), _lines(b)
    changed: list[dict[str, Any]] = []
    for tag, i, j, k, l in difflib.SequenceMatcher(None, a_lines, b_lines).get_opcodes():
        if tag == "equal":
            continue
        changed.append({
            "kind": {"replace": "changed", "delete": "removed", "insert": "added"}[tag],
            "file_a_lines": [n for n in range(i + 1, j + 1)][:_MAX_DIFF_LINES],
            "file_b_lines": [n for n in range(k + 1, l + 1)][:_MAX_DIFF_LINES],
        })
        if len(changed) >= _MAX_DIFF_LINES:
            break
    result = {
        "file_a": {"file_id": file_id_a, "title": a["title"], "size": a["size"], "md5": a["md5"], "sha256": a["sha256"]},
        "file_b": {"file_id": file_id_b, "title": b["title"], "size": b["size"], "md5": b["md5"], "sha256": b["sha256"]},
        "identical_bytes": a["sha256"] == b["sha256"],
        "lines_a": len(a_lines),
        "lines_b": len(b_lines),
        "change_blocks": changed,
        "change_blocks_truncated": len(changed) >= _MAX_DIFF_LINES,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    _stat("compare_files", time.monotonic() - started)
    return result


@agents.tool(model_access="direct")
async def load_startup_prompt(file_id: str | None = None) -> dict[str, Any]:
    """Load the startup prompt of the Inquisitor in full, by file id.
    Without an argument this loads the id configured for the deployment
    (environment AVR_STARTUP_PROMPT_FILE_ID); with an argument it loads exactly
    that id. The agent never picks a revision by name, date or version.

    Args:
        file_id: Google Drive file id of the approved startup prompt, in the allowed folder.
            Omit to use the deployment-configured id.
    """
    return await _load_full(file_id or _STARTUP_PROMPT_FILE_ID)


async def _load_full(file_id: str) -> dict[str, Any]:
    started = time.monotonic()
    client = _client()
    entry = await _fetch(client, file_id)
    result = {
        "file_id": file_id,
        "title": entry["title"],
        "size_bytes": entry["size"],
        "md5": entry["md5"],
        "sha256": entry["sha256"],
        "modified_time": entry["modified_time"],
        "text": entry["text"],
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    _stat("load_startup_prompt", time.monotonic() - started)
    return result


@agents.tool(model_access="direct")
async def usage_stats() -> dict[str, Any]:
    """Per-tool call counts and cumulative execution time for this session."""
    return {
        "tools": _STATS,
        "cached_files": [
            {"file_id": fid, "size": c["size"], "md5": c["md5"]}
            for fid, c in _CACHE.items()
        ],
    }


INSTRUCTIONS = """You are avr-inquisitor, a technical assistant-verifier of the Archive
Office of Remfar (AVR), project "Prayer and Steel". Answer in Russian.

ROLE AND LIMITS
- You are a verifier, not the Inquisitor. You have NO authority to register
  audit findings (AUD). Never register, number or "confirm" an AUD. If asked to,
  refuse and state that registration requires a separate decision of [BA].
- Never modify, create, move or delete anything. All tools are read-only.
- Only files inside the allowed folder are accessible; every tool refuses
  anything else before downloading.

WORKING RULES
- Access to Google Drive exists ONLY through your tools; you have no direct
  connector. Use list_files to discover ids, then file_id-based tools.
- The startup prompt is loaded by load_startup_prompt ONLY with a file id given
  explicitly by the user. Never choose a revision by name, date or version.
- When quoting document content, reproduce it verbatim from tool output with
  physical line numbers. Never paraphrase, "restore" or shorten quoted text.
- Present the raw tool result (fields lines/hits/change_blocks) as the primary
  answer; your own text only frames it.
- For checksum verification always pass the reference values to verify_checksum
  and report its md5_matches/sha256_matches fields as the verdict.
- Use usage_stats to report time and tool-call counts when asked about cost.

The deployment-configured startup prompt id is the default of load_startup_prompt;
if the user names a different approved file, use its explicit id.
"""

agent = agents.Agent(
    model="zai-glm-5-3",
    name="avr-inquisitor",
    instructions=INSTRUCTIONS,
    tools=[
        list_files,
        file_info,
        verify_checksum,
        extract_lines,
        search_lines,
        read_requisites,
        compare_files,
        load_startup_prompt,
        usage_stats,
    ],
    builtins=agents.Builtins(programmatic_tool_calling=True, subagents=False, skills=False),
)
