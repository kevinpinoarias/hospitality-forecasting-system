"""
The chat's LLM and its backup (24 November 2026): gemini-3.5-flash first, gemini-3.1-flash-lite when a call to
it fails, and a plain "busy" message when both fail instead of no answer at all. No real LLM: fake models
stand in for Gemini.
"""

from __future__ import annotations

import pytest

pytest.importorskip("langchain")
pytest.importorskip("langchain_google_genai")

from langchain.agents import create_agent  # noqa: E402
from langchain.agents.middleware import ModelFallbackMiddleware  # noqa: E402
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402

from src.assistant import agent_forecast, query_forecast  # noqa: E402


class Overloaded(GenericFakeChatModel):
    """A model that fails like Gemini did: every call raises."""

    def _generate(self, *args, **kwargs):
        raise RuntimeError("503 UNAVAILABLE: This model is currently experiencing high demand.")


def test_the_main_model_and_its_backups():
    assert query_forecast.MODEL == "gemini-3.1-flash-lite"
    assert query_forecast.BACKUP_MODELS == ("gemini-flash-lite-latest", "gemini-3.5-flash")
    assert 5 <= query_forecast.MODEL_TIMEOUT_SECONDS <= 30


def test_the_backup_answers_when_the_main_model_fails():
    backup = GenericFakeChatModel(messages=iter([AIMessage(content="answer from the backup")]))
    agent = create_agent(model=Overloaded(messages=iter([])), tools=[], middleware=[ModelFallbackMiddleware(backup)])
    result = agent.invoke({"messages": [{"role": "user", "content": "forecast for Saturday?"}]})
    assert result["messages"][-1].content == "answer from the backup"


def test_the_chat_says_it_is_busy_when_every_model_fails():
    agent = create_agent(model=Overloaded(messages=iter([])), tools=[], middleware=[ModelFallbackMiddleware(Overloaded(messages=iter([])))])
    reply = agent_forecast.answer(agent, "forecast for Saturday?", "thread-1")
    assert reply == agent_forecast.BUSY_MESSAGE and "try again in a minute" in reply


def test_a_normal_answer_passes_through():
    agent = create_agent(model=GenericFakeChatModel(messages=iter([AIMessage(content="£12,000 on Saturday")])), tools=[])
    assert agent_forecast.answer(agent, "forecast for Saturday?", "thread-1") == "£12,000 on Saturday"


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
    assert [m.model.split("/")[-1] for m in fallback.models] == ["gemini-flash-lite-latest", "gemini-3.5-flash"]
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
