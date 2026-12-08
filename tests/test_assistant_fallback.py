"""
The chat's LLM and its backups: the next model answers when one fails, and when the agent cannot answer at all the
chat gives the reply that needs no LLM (tests/test_offline_reply.py tests its content). No real LLM: fake models stand
in for Gemini.
"""

from __future__ import annotations

import datetime as dt

import pytest

pytest.importorskip("langchain")
pytest.importorskip("langchain_google_genai")

from langchain.agents import create_agent  # noqa: E402
from langchain.agents.middleware import ModelFallbackMiddleware  # noqa: E402
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from src.assistant import agent_forecast, query_forecast  # noqa: E402


class Overloaded(GenericFakeChatModel):
    """A model that fails like Gemini did: every call raises."""

    def _generate(self, *args, **kwargs):
        raise RuntimeError("503 UNAVAILABLE: This model is currently experiencing high demand.")


def test_the_main_model_and_its_backups():
    assert query_forecast.MODEL == "gemini-3.1-flash-lite"
    assert query_forecast.BACKUP_MODELS == ("gemini-3.5-flash-lite", "gemini-3.6-flash")
    assert 5 <= query_forecast.MODEL_TIMEOUT_SECONDS <= 30


def test_the_backup_answers_when_the_main_model_fails():
    backup = GenericFakeChatModel(messages=iter([AIMessage(content="answer from the backup")]))
    agent = create_agent(model=Overloaded(messages=iter([])), tools=[], middleware=[ModelFallbackMiddleware(backup)])
    result = agent.invoke({"messages": [{"role": "user", "content": "forecast for Saturday?"}]})
    assert result["messages"][-1].content == "answer from the backup"


class FakeModel(GenericFakeChatModel):
    def bind_tools(self, *args, **kwargs):
        return self


def test_the_chat_replies_without_an_llm_when_every_model_fails(monkeypatch):
    seen = {}
    monkeypatch.setattr(agent_forecast, "offline_reply", lambda today, version: seen.update(today=today, version=version) or "the two weeks")
    agent = create_agent(
        model=Overloaded(messages=iter([])), tools=[], checkpointer=InMemorySaver(),
        middleware=[ModelFallbackMiddleware(Overloaded(messages=iter([])))],
    )
    assert agent_forecast.answer(agent, "forecast for Saturday?", "thread-1", "v1.14") == "the two weeks"
    assert seen == {"today": dt.datetime.now(dt.timezone.utc).date(), "version": "v1.14"}


def test_a_normal_answer_passes_through():
    agent = create_agent(model=GenericFakeChatModel(messages=iter([AIMessage(content="£12,000 on Saturday")])), tools=[], checkpointer=InMemorySaver())
    assert agent_forecast.answer(agent, "forecast for Saturday?", "thread-1") == "£12,000 on Saturday"


def test_a_failed_turn_leaves_the_conversation_usable(monkeypatch, caplog):
    """The forecasting API fails in the middle of an answer: the earlier turns stay in memory, the failed one goes."""
    def get_forecast(date: str) -> str:
        """A forecast."""
        raise ConnectionError("secret words the visitor typed")

    monkeypatch.setattr(agent_forecast, "offline_reply", lambda today, version: "usual sales")
    call = {"name": "get_forecast", "args": {"date": "2026-12-12"}, "id": "1"}
    model = FakeModel(messages=iter([AIMessage(content="hello"), AIMessage(content="", tool_calls=[call]), AIMessage(content="back again")]))
    agent = create_agent(model=model, tools=[get_forecast], checkpointer=InMemorySaver())
    replies = [agent_forecast.answer(agent, q, "thread-1") for q in ("hi", "Saturday?", "and now?")]
    assert replies == ["hello", "usual sales", "back again"]

    messages = agent.get_state({"configurable": {"thread_id": "thread-1"}}).values["messages"]
    assert not any(getattr(m, "tool_calls", None) for m in messages)
    assert [m.content for m in messages if m.type != "system"] == ["hi", "hello", "and now?", "back again"]
    assert "ConnectionError" in caplog.text and "secret words" not in caplog.text


def test_the_real_agent_is_built_with_the_fallback(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    seen = {}
    real = agent_forecast.create_agent

    def spy(**kwargs):
        seen.update(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(agent_forecast, "create_agent", spy)
    agent_forecast.build_agent("direct")
    assert seen["model"].model.endswith("gemini-3.1-flash-lite") and seen["model"].timeout == query_forecast.MODEL_TIMEOUT_SECONDS
    fallback = next(m for m in seen["middleware"] if isinstance(m, ModelFallbackMiddleware))
    assert [m.model.split("/")[-1] for m in fallback.models] == ["gemini-3.5-flash-lite", "gemini-3.6-flash"]
    assert all(m.timeout == query_forecast.MODEL_TIMEOUT_SECONDS for m in fallback.models)


def test_without_backups_the_agent_has_no_fallback(monkeypatch):
    """How the evaluation tests one model on its own: no backup may answer in its place."""
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    monkeypatch.setattr(agent_forecast, "BACKUP_MODELS", ())
    seen = {}
    real = agent_forecast.create_agent
    monkeypatch.setattr(agent_forecast, "create_agent", lambda **kw: (seen.update(kw), real(**kw))[1])
    agent_forecast.build_agent("direct")
    assert seen["middleware"] == []
