"""
The live chat's records (src/assistant/chat_records.py): what is saved, when, and that saving never costs the visitor
the answer. Nothing here reaches Firestore.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

pytest.importorskip("langchain")
pytest.importorskip("langchain_google_genai")

from langchain.agents import create_agent  # noqa: E402
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from src.assistant import agent_forecast, chat_records  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class FakeModel(GenericFakeChatModel):
    def bind_tools(self, *args, **kwargs):
        return self


def get_forecast(date: str) -> dict:
    """A forecast."""
    return {"date": date, "day_of_week": "Saturday", "best_estimate": 16005.4}


def agent_saying(*messages):
    return create_agent(model=FakeModel(messages=iter(messages)), tools=[get_forecast], checkpointer=InMemorySaver())


def forecast_call(call_id: str, date: str = "2026-12-12") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": "get_forecast", "args": {"date": date}, "id": call_id}])


@pytest.fixture
def saved(monkeypatch):
    records = []
    monkeypatch.setenv("CHAT_RECORDS", "on")
    monkeypatch.setattr(chat_records, "_write", records.append)
    return records


def test_a_question_is_recorded_with_its_answer_and_data(saved):
    final = AIMessage(content="£16,005 on Saturday", response_metadata={"model_name": "gemini-3.1-flash-lite"})
    reply = agent_forecast.answer(agent_saying(forecast_call("1"), final), "Saturday?", "chat-1", "v1.14")
    [record] = saved
    assert record["answer"] == reply == "£16,005 on Saturday" and record["question"] == "Saturday?" and record["chat_id"] == "chat-1"
    assert record["language_model"] == "gemini-3.1-flash-lite" and record["forecast_model"] == "v1.14"
    [tool] = record["tools"]
    assert tool["name"] == "get_forecast" and json.loads(tool["input"]) == {"date": "2026-12-12"}
    assert json.loads(tool["result"])["best_estimate"] == 16005.4
    assert record["checks_flagged"] == [] and record["agent_error"] is None


def test_each_record_holds_only_its_own_question(saved):
    agent = agent_saying(forecast_call("1"), AIMessage(content="£16,005"), AIMessage(content="You're welcome"))
    for question in ("Saturday?", "thanks"):
        agent_forecast.answer(agent, question, "chat-1")
    assert [len(r["tools"]) for r in saved] == [1, 0] and [r["question"] for r in saved] == ["Saturday?", "thanks"]


def test_a_flagged_answer_is_noted_but_not_changed(saved):
    reply = agent_forecast.answer(agent_saying(forecast_call("1"), AIMessage(content="£99,999 on Saturday")), "Saturday?", "chat-1")
    assert reply == "£99,999 on Saturday"
    assert len(saved[0]["checks_flagged"]) == 1 and "99999" in saved[0]["checks_flagged"][0]


def test_a_reply_without_an_llm_is_recorded_too(saved, monkeypatch):
    monkeypatch.setattr(agent_forecast, "offline_reply", lambda today, version: "the two weeks")
    assert agent_forecast.answer(agent_saying(), "Saturday?", "chat-1") == "the two weeks"
    assert saved[0]["answer"] == "the two weeks" and saved[0]["language_model"] == "none" and saved[0]["agent_error"]


def test_the_visitor_gets_the_answer_when_saving_fails(monkeypatch, caplog):
    def broken(record):
        raise ConnectionError("what the visitor typed")

    monkeypatch.setenv("CHAT_RECORDS", "on")
    monkeypatch.setattr(chat_records, "_write", broken)
    assert agent_forecast.answer(agent_saying(AIMessage(content="hello")), "hi", "chat-1") == "hello"
    assert "not saved (ConnectionError)" in caplog.text and "typed" not in caplog.text


@pytest.mark.parametrize("service, setting, expected", [
    (None, None, False), ("assistant", None, True), ("assistant", "off", False), (None, "on", True),
])
def test_only_the_deployed_chat_records_unless_told_otherwise(monkeypatch, service, setting, expected):
    for name, value in (("K_SERVICE", service), ("CHAT_RECORDS", setting)):
        monkeypatch.setenv(name, value) if value else monkeypatch.delenv(name, raising=False)
    assert chat_records.enabled() is expected


def test_the_largest_record_fits_in_a_firestore_document():
    from langchain_core.messages import ToolMessage

    turn = [m for i in range(30) for m in (forecast_call(str(i)), ToolMessage(content="x" * 500_000, tool_call_id=str(i)))]
    record = chat_records.build_record("c", "€" * 10**6, "€" * 10**6, 1.0, None, turn, [], error="Huge")
    assert len(json.dumps(chat_records._value(record), ensure_ascii=False).encode()) < 1_048_576


def test_the_page_sends_the_id_it_shows():
    shown = "475d367f-ac41-453d-9da1-00e9d114e638"
    assert chat_records.checked_chat_id(shown) == shown


@pytest.mark.parametrize("bad", [None, "", "a/b", "chat-1", "00000000-0000-0000-0000-000000000000"])
def test_a_missing_or_made_up_id_gets_a_new_one(bad):
    first, second = chat_records.checked_chat_id(bad), chat_records.checked_chat_id(bad)
    assert first != second and bad not in (first, second)


def test_values_take_firestores_form():
    assert chat_records._value({"a": None, "b": [1.5, "x"]}) == {"mapValue": {"fields": {
        "a": {"nullValue": None}, "b": {"arrayValue": {"values": [{"doubleValue": 1.5}, {"stringValue": "x"}]}}}}}


def test_the_privacy_text_says_what_happens():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    # Read as text: importing the page needs gradio, which the CI tests do not install.
    page = (ROOT / "src/assistant/app.py").read_text(encoding="utf-8")
    theme = (ROOT / "src/assistant/theme.py").read_text(encoding="utf-8")
    contact = re.search(r'CONTACT_EMAIL = "(.+)"', theme).group(1)
    assert "Each question asked in the chat is recorded" in readme and "reviewed every 12 months" in readme
    assert f"send its chat ID, shown under the chat, to {contact}" in readme
    assert "Your questions and the answers are recorded to" in theme and "your questions and the answers are recorded" in page
