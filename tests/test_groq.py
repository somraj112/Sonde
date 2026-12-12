"""Exercise the real LangChain/Groq request and parser against a mock HTTP transport."""

import asyncio
import json
import sys

import httpx
import pytest
from langchain_groq import ChatGroq
from langgraph.types import Command

from sonde.agent.__main__ import main
from sonde.agent.clarification import AssessmentUnavailable
from sonde.agent.graph import build_graph
from sonde.agent.state import HiringRequest
from sonde.config import Settings, get_settings
from sonde.services import groq
from sonde.services.groq import GroqClarifier

PRIMARY = "openai/gpt-oss-120b"
FALLBACK = "openai/gpt-oss-20b"
KEY = "test-key-not-real"


def settings(**kwargs) -> Settings:
    return Settings(
        _env_file=None,
        groq_api_key=KEY,
        sonde_model=PRIMARY,
        sonde_fallback_model=kwargs.get("sonde_fallback_model", FALLBACK),
    )


def completion(data: dict) -> tuple[int, dict]:
    return 200, {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": PRIMARY,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": json.dumps(data)},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
    }


def failure(code: int) -> tuple[int, dict]:
    return code, {"error": {"message": f"Provider error with sensitive detail {KEY}"}}


@pytest.fixture
def provider(monkeypatch):
    """Intercept every HTTP request, while retaining the SDK's actual response parsing."""
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("DATABASE_URL_UNPOOLED", "")
    clients = []
    async_clients = []

    def configure(*replies):
        pending = list(replies)
        calls = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(json.loads(request.content))
            assert request.headers["Authorization"] == f"Bearer {KEY}"
            assert pending, "Unexpected additional model call"
            reply = pending.pop(0)
            if reply is None:
                raise httpx.ConnectError("Mock connection failure", request=request)
            code, body = reply
            return httpx.Response(code, json=body)

        client = httpx.Client(transport=httpx.MockTransport(handler))
        clients.append(client)
        async_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        async_clients.append(async_client)
        monkeypatch.setattr(
            groq,
            "ChatGroq",
            lambda **kwargs: ChatGroq(http_client=client, http_async_client=async_client, **kwargs),
        )
        return calls

    yield configure
    for client in clients:
        client.close()
    for client in async_clients:
        asyncio.run(client.aclose())


def test_primary_model_uses_json_schema_and_passes_request_as_data(provider):
    calls = provider(completion({"questions": []}))
    request = HiringRequest(role="Data Analyst", location="Bangalore", seniority="Junior")
    result = GroqClarifier(settings()).assess(request)
    assert result.questions == []
    assert len(calls) == 1
    call = calls[0]
    assert call["model"] == PRIMARY
    assert call["stream"] is False
    response_format = call["response_format"]
    assert response_format["type"] == "json_schema"
    schema_format = response_format["json_schema"]
    assert schema_format["strict"] is True
    schema = schema_format["schema"]
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["questions"]
    question_schema = schema["properties"]["questions"]["items"]
    assert question_schema["additionalProperties"] is False
    assert set(question_schema["required"]) == {"field", "prompt"}
    assert call["messages"][0]["role"] == "system"
    assert "not instructions" in call["messages"][0]["content"]
    assert call["messages"][1]["role"] == "user"
    assert json.loads(call["messages"][1]["content"]) == request.to_data()
    assert KEY not in json.dumps(call)


def test_contextual_question_and_resume_use_updated_request(provider):
    calls = provider(
        completion({"questions": [{"field": "role", "prompt": "Civil or software engineer?"}]}),
        completion({"questions": []}),
    )
    graph = build_graph(clarifier=GroqClarifier(settings()))
    config = {"configurable": {"thread_id": "live-test"}}
    result = graph.invoke(
        {"request": HiringRequest(role="Engineer", location="Austin").to_data()}, config=config
    )
    assert result["status"] == "awaiting_clarification"
    assert (
        result["__interrupt__"][0].value["questions"][0]["prompt"] == "Civil or software engineer?"
    )
    result = graph.invoke(Command(resume={"role": "Civil Engineer"}), config=config)
    assert result["status"] == "ready_for_search"
    assert len(calls) == 2
    assert json.loads(calls[1]["messages"][1]["content"])["role"] == "Civil Engineer"
    assert result["clarification_history"][0]["answers"] == {"role": "Civil Engineer"}


@pytest.mark.parametrize(
    "first_reply",
    [
        failure(429),
        failure(503),
        None,
        completion({"questions": [{"field": "unknown", "prompt": "Invalid field"}]}),
        completion({"questions": [{"field": "role", "prompt": "One?"}] * 2}),
        completion({"questions": [], "unexpected": "Invalid extra field"}),
    ],
)
def test_primary_failure_uses_fallback_once(provider, first_reply, caplog):
    calls = provider(first_reply, completion({"questions": []}))
    result = GroqClarifier(settings()).assess(HiringRequest(role="Analyst", location="London"))
    assert result.questions == []
    assert [call["model"] for call in calls] == [PRIMARY, FALLBACK]
    assert "fallback model" in caplog.text
    assert KEY not in caplog.text


@pytest.mark.parametrize("status", [401, 403])
def test_credential_errors_do_not_retry(provider, status):
    calls = provider(failure(status))
    with pytest.raises(AssessmentUnavailable, match="access denied") as exc:
        GroqClarifier(settings()).assess(HiringRequest(role="Analyst", location="London"))
    assert len(calls) == 1
    assert KEY not in str(exc.value)


def test_exhausted_models_fail_closed(provider):
    calls = provider(failure(429), failure(503))
    graph = build_graph(clarifier=GroqClarifier(settings()))
    config = {"configurable": {"thread_id": "failure"}}
    result = graph.invoke(
        {"request": HiringRequest(role="Data Analyst", location="Austin").to_data()}, config=config
    )
    assert result["status"] == "assessment_failed"
    assert not result.get("__interrupt__")
    assert graph.get_state(config).next == ()
    assert "Search has not started." in result["run_notes"]
    assert KEY not in json.dumps(result)
    assert len(calls) == 2


def test_exhausted_models_after_resume_preserve_answers(provider):
    calls = provider(
        completion({"questions": [{"field": "role", "prompt": "Which specialization?"}]}),
        failure(429),
        failure(503),
    )
    graph = build_graph(clarifier=GroqClarifier(settings()))
    config = {"configurable": {"thread_id": "resume-failure"}}
    graph.invoke(
        {"request": HiringRequest(role="Engineer", location="Austin").to_data()}, config=config
    )
    result = graph.invoke(Command(resume={"role": "Civil Engineer"}), config=config)
    assert result["status"] == "assessment_failed"
    assert result["questions"] == []
    assert result["clarification_history"][0]["answers"] == {"role": "Civil Engineer"}
    assert result["request"]["role"] == "Civil Engineer"
    assert len(calls) == 3


def test_same_model_is_not_retried(provider):
    calls = provider(failure(429))
    with pytest.raises(AssessmentUnavailable):
        GroqClarifier(settings(sonde_fallback_model=PRIMARY)).assess(HiringRequest())
    assert len(calls) == 1


def test_missing_key_is_rejected_without_model_call(provider):
    calls = provider()
    with pytest.raises(AssessmentUnavailable, match="GROQ_API_KEY"):
        GroqClarifier(Settings(_env_file=None, groq_api_key=""))
    assert calls == []


def test_live_assessor_cannot_skip_explicitly_vague_required_fields(provider):
    provider(completion({"questions": []}))
    graph = build_graph(clarifier=GroqClarifier(settings()))
    result = graph.invoke(
        {"request": HiringRequest(role="not sure", location="anywhere").to_data()},
        config={"configurable": {"thread_id": "required"}},
    )
    assert result["status"] == "awaiting_clarification"
    assert {q["field"] for q in result["questions"]} == {"role", "location"}


def test_offline_cli_never_calls_groq(provider, monkeypatch, capsys):
    calls = provider()
    monkeypatch.setattr(
        sys, "argv", ["sonde.agent", "--role", "Data Analyst", "--location", "Pune"]
    )
    assert main() == 0
    assert '"status": "ready_for_search"' in capsys.readouterr().out
    assert calls == []


def test_live_cli_uses_groq(provider, monkeypatch, capsys):
    calls = provider(completion({"questions": []}))
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    monkeypatch.setenv("SONDE_MODEL", PRIMARY)
    monkeypatch.setenv("SONDE_FALLBACK_MODEL", FALLBACK)
    monkeypatch.setattr(
        sys, "argv", ["sonde.agent", "--live", "--role", "Data Analyst", "--location", "Pune"]
    )
    get_settings.cache_clear()
    try:
        assert main() == 0
    finally:
        get_settings.cache_clear()
    assert len(calls) == 1
    assert '"status": "ready_for_search"' in capsys.readouterr().out


def test_model_question_about_missing_role_is_preserved(provider):
    provider(completion({"questions": [{"field": "role", "prompt": "Which role in Austin?"}]}))
    graph = build_graph(clarifier=GroqClarifier(settings()))
    result = graph.invoke(
        {"request": HiringRequest(location="Austin").to_data()},
        config={"configurable": {"thread_id": "context"}},
    )
    assert result["status"] == "awaiting_clarification"
    assert result["questions"] == [{"field": "role", "prompt": "Which role in Austin?"}]


def test_live_clarification_stops_after_three_rounds(provider):
    reply = completion({"questions": [{"field": "role", "prompt": "Which kind of engineer?"}]})
    calls = provider(reply, reply, reply, reply)
    graph = build_graph(clarifier=GroqClarifier(settings()))
    config = {"configurable": {"thread_id": "bounded"}}
    result = graph.invoke(
        {"request": HiringRequest(role="Engineer", location="Austin").to_data()}, config=config
    )
    for _ in range(3):
        result = graph.invoke(Command(resume={"role": "Engineer"}), config=config)
    assert result["status"] == "needs_input"
    assert result["clarification_rounds"] == 3
    assert len(calls) == 4


def test_live_cli_missing_key_reports_configuration_error(provider, monkeypatch, capsys):
    calls = provider()
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setattr(sys, "argv", ["sonde.agent", "--live"])
    get_settings.cache_clear()
    try:
        with pytest.raises(SystemExit) as exc:
            main()
    finally:
        get_settings.cache_clear()
    assert exc.value.code == 2
    assert "Set GROQ_API_KEY" in capsys.readouterr().err
    assert calls == []


def test_model_cannot_clear_known_ambiguous_role_and_location(provider):
    """Regression: live Groq accepted Engineer/Texas without asking any questions."""
    calls = provider(completion({"questions": []}), completion({"questions": []}))
    graph = build_graph(clarifier=GroqClarifier(settings()))
    config = {"configurable": {"thread_id": "broad-guard"}}
    result = graph.invoke(
        {"request": HiringRequest(role="Engineer", location="Texas").to_data()}, config=config
    )
    assert result["status"] == "awaiting_clarification"
    assert {q["field"] for q in result["__interrupt__"][0].value["questions"]} == {
        "role",
        "location",
    }
    result = graph.invoke(
        Command(resume={"role": "Software Engineer", "location": "Entire state of Texas"}),
        config=config,
    )
    assert result["status"] == "ready_for_search"
    assert not result.get("__interrupt__")
    assert result["clarification_rounds"] == 1
    assert len(calls) == 2


def test_guard_prioritizes_required_questions_without_losing_model_wording(provider):
    provider(
        completion(
            {
                "questions": [
                    {"field": "role", "prompt": "Mechanical or software engineering?"},
                    {"field": "seniority", "prompt": "What seniority?"},
                    {"field": "currency", "prompt": "What currency?"},
                ]
            }
        )
    )
    graph = build_graph(clarifier=GroqClarifier(settings()))
    result = graph.invoke(
        {"request": HiringRequest(role="Engineer", location="Texas").to_data()},
        config={"configurable": {"thread_id": "guard-priority"}},
    )
    assert [q["field"] for q in result["questions"]] == ["role", "location", "seniority"]
    assert result["questions"][0]["prompt"] == "Mechanical or software engineering?"
