"""
Records every question asked in the live chat, with its answer, so mistakes can be found and fixed (Kevin, 8 December
2026). The chat page and the README's "Data and privacy" section tell visitors: change them together with this file.

One Firestore document per question, in the collection `chat_records` (project's default database, London). Its name
starts with the chat ID, which the visitor sees on the page and quotes to have a chat deleted: in the console, the
documents of one chat sit next to each other. No name or IP address is added. Nothing is deleted automatically: the
records are reviewed every 12 months and deleted when no longer needed.

The output checks (evaluate_output.py) run on each answer only to note what they flag; the visitor's answer never
changes. A record that cannot be saved is lost, never the answer.

Only the deployed chat records (Cloud Run sets K_SERVICE). CHAT_RECORDS=off stops it there; CHAT_RECORDS=on records
from anywhere else. Firestore is called over HTTP with google-auth, so it needs no client library of its own.
"""

from __future__ import annotations

import datetime as dt
import functools
import json
import logging
import os
import uuid

import google.auth
from google.auth.transport.requests import AuthorizedSession

logger = logging.getLogger(__name__)

COLLECTION = "chat_records"
SCOPE = "https://www.googleapis.com/auth/datastore"
TIMEOUT_SECONDS = 4  # the visitor waits for this, so it is short
# Firestore refuses a document over 1 MiB; these caps keep the largest possible record below it.
MAX_TEXT, MAX_RESULT, MAX_TOOL_CALLS = 20_000, 80_000, 10


def enabled() -> bool:
    setting = os.environ.get("CHAT_RECORDS", "").strip().lower()
    return setting == "on" or (setting != "off" and bool(os.environ.get("K_SERVICE")))


def checked_chat_id(chat_id: str | None) -> str:
    """The chat ID sent by the page, or a new one when it is missing or is not a random ID of ours: the ID comes from
    the browser, and no two visitors may end up sharing one by leaving it empty or typing a simple one."""
    try:
        parsed = uuid.UUID(chat_id or "")
    except (ValueError, AttributeError, TypeError):
        parsed = None
    return str(parsed) if parsed and parsed.version == 4 else str(uuid.uuid4())


def _tool_calls(messages: list) -> list[dict]:
    """Each tool used for this answer, its input and what it returned (as JSON text)."""
    results = {m.tool_call_id: m.content for m in messages if m.type == "tool"}
    calls = [c for m in messages for c in (getattr(m, "tool_calls", None) or [])][:MAX_TOOL_CALLS]
    out = []
    for c in calls:
        result = results.get(c["id"], "")
        result = result if isinstance(result, str) else json.dumps(result)
        out.append({"name": c["name"], "input": json.dumps(c["args"])[:1000], "result": result[:MAX_RESULT]})
    return out


def _flags(question: str, reply: str, conversation: list) -> list[str]:
    from src.assistant.evaluate_output import extract_tool_data, run_turn_checks  # it imports the agent, which imports this

    try:
        return run_turn_checks(question, reply, extract_tool_data(conversation))
    except Exception as error:
        return [f"the checks could not run ({type(error).__name__})"]


def build_record(
    chat_id: str, question: str, reply: str, seconds: float, forecast_model: str | None,
    turn: list, conversation: list, error: str | None = None,
) -> dict:
    """`turn` holds this question's messages, `conversation` all of them; both are empty when the agent failed."""
    written_by = [(getattr(m, "response_metadata", None) or {}).get("model_name") for m in turn if m.type == "ai"]
    return {
        "chat_id": chat_id,
        "time": dt.datetime.now(dt.timezone.utc),
        "question": question[:MAX_TEXT],
        "answer": reply[:MAX_TEXT],
        "tools": _tool_calls(turn),
        "language_model": (written_by[-1] if written_by else None) or ("none" if error else "unknown"),
        "forecast_model": forecast_model or "standard",
        "checks_flagged": [] if error else _flags(question, reply, conversation),
        "agent_error": error,
        "seconds": round(seconds, 1),
    }


def _value(value) -> dict:
    """A Python value in the form Firestore's HTTP interface takes."""
    if value is None:
        return {"nullValue": None}
    if isinstance(value, dt.datetime):
        return {"timestampValue": value.isoformat().replace("+00:00", "Z")}
    if isinstance(value, float):
        return {"doubleValue": value}
    if isinstance(value, list):
        return {"arrayValue": {"values": [_value(v) for v in value]}}
    if isinstance(value, dict):
        return {"mapValue": {"fields": {k: _value(v) for k, v in value.items()}}}
    return {"stringValue": str(value)}


@functools.lru_cache(maxsize=1)
def _credentials():
    return google.auth.default(scopes=[SCOPE])


def _write(record: dict) -> None:
    credentials, project = _credentials()
    name = f"{record['chat_id']}_{record['time']:%Y%m%dT%H%M%S}_{uuid.uuid4().hex[:6]}"
    with AuthorizedSession(credentials, max_refresh_attempts=1) as session:
        response = session.post(
            f"https://firestore.googleapis.com/v1/projects/{project}/databases/(default)/documents/{COLLECTION}",
            params={"documentId": name}, json={"fields": _value(record)["mapValue"]["fields"]},
            timeout=TIMEOUT_SECONDS, max_allowed_time=TIMEOUT_SECONDS,
        )
    response.raise_for_status()


def save(**details) -> None:
    """Records one question (see build_record). Never raises: the visitor's answer matters more than the record."""
    if not enabled():
        return
    try:
        _write(build_record(**details))
    except Exception as error:
        # Only the kind of error: its text could repeat what the visitor typed.
        logger.warning("A chat record was not saved (%s)", type(error).__name__)
