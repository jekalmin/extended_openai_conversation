"""Lossless, bounded pages for tool results that cannot fit active context."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import json
from typing import Any

from ..const import BROWSE_TOOL_RESULT_FUNCTION_NAME
from .compaction import _estimate_serialized_tokens
from .recall_snapshot import (
    RecallSnapshotPage,
    RecallSnapshotScope,
    RecallSnapshotStore,
)


def tool_result_page(snapshot_id: str, page: RecallSnapshotPage) -> dict[str, Any]:
    """Describe a lossless JSON fragment and the snapshot's refreshed lifetime."""
    return {
        "tool_result_snapshot": True,
        "snapshot_id": snapshot_id,
        "current_page": page.current_page,
        "total_pages": page.total_pages,
        "ttl_turns_remaining": page.ttl_turns_remaining,
        "ttl_seconds_remaining": page.ttl_seconds_remaining,
        "expires_at": page.expires_at.isoformat(),
        "content_format": "json_fragment",
        "content": page.memories[0]["text"],
        "message": (
            "The complete tool result exceeds the active tool-result budget. "
            f"Use {BROWSE_TOOL_RESULT_FUNCTION_NAME} with snapshot_id and page. "
            "Concatenate page contents in order to reconstruct the original JSON. "
            "Browsing refreshes both lifetimes; either expiry removes the snapshot."
        ),
    }


def released_tool_result(payload: dict[str, Any]) -> dict[str, Any]:
    """Keep a compact retrieval reference instead of accumulating page contents."""
    return {
        **{key: value for key, value in payload.items() if key != "content"},
        "message": (
            "Page content released from active context. Use "
            f"{BROWSE_TOOL_RESULT_FUNCTION_NAME} to retrieve this page again. "
            "The snapshot may have expired; see expires_at."
        ),
    }


def snapshot_tool_result(
    text: str,
    store: RecallSnapshotStore,
    scope: RecallSnapshotScope,
    max_tokens: int,
    ttl_turns: int | None,
    ttl_time: timedelta,
) -> dict[str, Any]:
    """Split the original wire JSON without dropping or changing characters."""
    # Reserve the complete envelope, including worst-case page-number widths.
    sample = RecallSnapshotPage(
        memories=({"text": ""},),
        matches_available=1,
        current_page=max(1, len(text)),
        total_pages=max(1, len(text)),
        ttl_turns_remaining=ttl_turns,
        expires_at=datetime.max.replace(tzinfo=UTC),
        ttl_seconds_remaining=int(ttl_time.total_seconds()),
    )
    envelope = {"result": tool_result_page("0" * 32, sample)}
    pages: list[list[dict[str, Any]]] = []
    offset = 0
    while offset < len(text):
        low, high = 0, min(len(text) - offset, max_tokens * 4)
        while low < high:
            middle = (low + high + 1) // 2
            envelope["result"]["content"] = text[offset : offset + middle]
            if (
                _estimate_serialized_tokens(json.dumps(envelope, ensure_ascii=False))
                <= max_tokens
            ):
                low = middle
            else:
                high = middle - 1
        if low == 0:
            raise ValueError(
                "Tool-result page budget is too small for pagination metadata"
            )
        pages.append([{"text": text[offset : offset + low]}])
        offset += low
    snapshot_id = store.create(scope, pages, len(pages), ttl_turns, ttl_time)
    page = store.browse(scope, snapshot_id, 1)
    assert page is not None
    return tool_result_page(snapshot_id, page)


def paginate_tool_messages(
    messages: list[Any],
    tools: list[dict[str, Any]],
    store: RecallSnapshotStore,
    scope: RecallSnapshotScope,
    page_tokens: int,
    request_tokens: int,
    ttl_turns: int | None,
    ttl_time: timedelta,
) -> dict[int, dict[str, Any]]:
    """Snapshot large results and return replacements by request-message position."""
    candidates: list[tuple[int, Any, str, dict[str, Any] | None]] = []
    for message_index, message in enumerate(messages):
        if message.get("role") != "tool" or not isinstance(message.get("content"), str):
            continue
        text = message["content"]
        data = json.loads(text)
        payload = data.get("result") if isinstance(data, dict) else None
        existing = (
            payload
            if isinstance(payload, dict) and payload.get("tool_result_snapshot") is True
            else None
        )
        if existing is not None or _estimate_serialized_tokens(text) > page_tokens:
            candidates.append((message_index, message, text, existing))

    if not candidates:
        return {}
    # Budget against the fully rendered prompt and schemas, without the large
    # results, so a page cannot consume space needed by the request itself.
    for _message_index, message, _text, _existing in candidates:
        message["content"] = ""
    available = request_tokens - _estimate_serialized_tokens(
        {"messages": messages, "tools": tools}
    )
    budget = min(page_tokens, max(1, available // len(candidates) - 32))
    replacements: dict[int, dict[str, Any]] = {}
    for index, (message_index, message, text, existing) in enumerate(candidates):
        if existing is None:
            try:
                payload = snapshot_tool_result(
                    text, store, scope, budget, ttl_turns, ttl_time
                )
            except ValueError:
                # Preserve the original result when even the pagination envelope
                # cannot fit. The normal request guard can still compact history.
                message["content"] = text
                continue
        else:
            payload = existing
        if (
            index != len(candidates) - 1
            or _estimate_serialized_tokens(
                json.dumps({"result": payload}, ensure_ascii=False)
            )
            > budget
        ):
            payload = released_tool_result(payload)
        replacement = {"result": payload}
        message["content"] = json.dumps(replacement, ensure_ascii=False)
        replacements[message_index] = replacement
    return replacements
