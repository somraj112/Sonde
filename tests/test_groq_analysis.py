"""Exercise real Groq JSON Schema serialization and parsing with simulated HTTP."""

import asyncio
import json

import httpx
import pytest
from langchain_groq import ChatGroq

from sonde.agent.search_models import JobPosting
from sonde.analytics.models import AnalysisUnavailable
from sonde.config import Settings
from sonde.services import groq_analysis
from sonde.services.groq_analysis import GroqMarketExtractor

KEY = "mock-analysis-key"
PRIMARY = "openai/gpt-oss-120b"
FALLBACK = "openai/gpt-oss-20b"


def settings():
    return Settings(
        _env_file=None, groq_api_key=KEY, sonde_model=PRIMARY, sonde_fallback_model=FALLBACK
    )


def posting():
    return JobPosting(
        id="abc",
        title="Data Analyst",
        description="SQL required. ₹8 LPA.",
        source_url="https://example.com/private-tracking",
        currency="INR",
    ).model_dump(mode="json")


def completion(post_id="abc"):
    return 200, {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": PRIMARY,
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": json.dumps(
                        {"records": [{"id": post_id, "skills": ["SQL"], "salary_quote": "₹8 LPA"}]}
                    ),
                },
            }
        ],
        "usage": {"prompt_tokens": 15, "completion_tokens": 10, "total_tokens": 25},
    }


@pytest.fixture
def provider(monkeypatch):
    clients = []
    async_clients = []

    def setup(*replies):
        pending = list(replies)
        calls = []

        def handler(request):
            assert pending, "Unexpected Groq call"
            calls.append(json.loads(request.content))
            assert request.headers["Authorization"] == f"Bearer {KEY}"
            status, body = pending.pop(0)
            return httpx.Response(status, json=body)

        client = httpx.Client(transport=httpx.MockTransport(handler))
        async_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        clients.append(client)
        async_clients.append(async_client)
        monkeypatch.setattr(
            groq_analysis,
            "ChatGroq",
            lambda **kwargs: ChatGroq(http_client=client, http_async_client=async_client, **kwargs),
        )
        return calls

    yield setup
    for client in clients:
        client.close()
    for client in async_clients:
        asyncio.run(client.aclose())


def test_real_sdk_uses_strict_schema_and_only_minimal_source_data(provider):
    calls = provider(completion())
    result = GroqMarketExtractor(settings()).extract([posting()])
    assert result.records[0].skills == ["SQL"] and result.records[0].salary_quote == "₹8 LPA"
    schema = calls[0]["response_format"]["json_schema"]
    assert schema["strict"] is True and schema["schema"]["additionalProperties"] is False
    payload = json.loads(calls[0]["messages"][1]["content"])
    assert set(payload[0]) == {"id", "title", "description"}
    assert KEY not in json.dumps(calls) and "private-tracking" not in json.dumps(calls)


def test_wrong_id_uses_fallback_model(provider):
    calls = provider(completion("other"), completion())
    result = GroqMarketExtractor(settings()).extract([posting()])
    assert result.records[0].id == "abc"
    assert [c["model"] for c in calls] == [PRIMARY, FALLBACK]


def test_repeated_quota_error_stops_later_batches(provider):
    reply = (429, {"error": {"message": f"Quota exceeded {KEY}"}})
    calls = provider(reply, reply)
    with pytest.raises(AnalysisUnavailable) as exc:
        GroqMarketExtractor(settings()).extract([posting()])
    assert exc.value.stop is True and len(calls) == 2
    assert KEY not in str(exc.value)


def test_auth_error_does_not_retry(provider):
    calls = provider((401, {"error": {"message": f"Bad key {KEY}"}}))
    with pytest.raises(AnalysisUnavailable) as exc:
        GroqMarketExtractor(settings()).extract([posting()])
    assert exc.value.stop is True and len(calls) == 1
    assert KEY not in str(exc.value)
