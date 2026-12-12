"""Verify actual Groq SDK tool-call binding and bounded execution using mock HTTP."""

import asyncio
import json

import httpx
import pytest
from langchain_groq import ChatGroq

from sonde.agent.graph import build_graph
from sonde.agent.search import SearchWorkflow, build_plan, make_jobs_tool
from sonde.agent.search_models import SearchPage, SearchPlanDraft, SearchUnavailable
from sonde.agent.state import HiringRequest
from sonde.config import Settings
from sonde.services import groq_search
from sonde.services.groq_search import GroqSearchController

PRIMARY = "openai/gpt-oss-120b"
FALLBACK = "openai/gpt-oss-20b"
KEY = "mock-groq-key"


def settings() -> Settings:
    return Settings(
        _env_file=None, groq_api_key=KEY, sonde_model=PRIMARY, sonde_fallback_model=FALLBACK
    )


def completion(message, finish="stop"):
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": PRIMARY,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def plan_reply(country="in", variants=None):
    return completion(
        {
            "role": "assistant",
            "content": json.dumps(
                {"country": country, "title_variants": variants or ["Analytics Analyst"]}
            ),
        }
    )


def call(title="Data Analyst", page=1, name="search_jobs", n=1):
    return completion(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": f"test-{i}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps({"title": title, "page": page}),
                    },
                }
                for i in range(n)
            ],
        },
        finish="tool_calls",
    )


@pytest.fixture
def model_provider(monkeypatch):
    sync_clients = []
    async_clients = []

    def setup(*replies):
        pending = list(replies)
        requests = []

        def handle(request: httpx.Request) -> httpx.Response:
            assert pending, "Unexpected model call"
            assert request.headers["Authorization"] == f"Bearer {KEY}"
            requests.append(json.loads(request.content))
            return httpx.Response(200, json=pending.pop(0))

        sync_client = httpx.Client(transport=httpx.MockTransport(handle))
        async_client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        sync_clients.append(sync_client)
        async_clients.append(async_client)
        monkeypatch.setattr(
            groq_search,
            "ChatGroq",
            lambda **kwargs: ChatGroq(
                http_client=sync_client, http_async_client=async_client, **kwargs
            ),
        )
        return requests

    yield setup
    for client in sync_clients:
        client.close()
    for client in async_clients:
        asyncio.run(client.aclose())


class Jobs:
    def __init__(self):
        self.queries = []

    def search(self, query):
        self.queries.append(query)
        return SearchPage(provider_total=0, raw_count=0, malformed_count=0, postings=[])


def test_model_plans_and_calls_bound_local_tool_with_observed_retry_counts(model_provider):
    requests = model_provider(plan_reply(), call(), call("Analytics Analyst"), call(page=2))
    jobs = Jobs()
    graph = build_graph(search=SearchWorkflow(GroqSearchController(settings()), jobs))
    result = graph.invoke(
        {"request": HiringRequest(role="Data Analyst", location="Bangalore").to_data()},
        config={"configurable": {"thread_id": "sdk-tool-loop"}},
    )
    assert result["status"] == "retrieval_partial" and len(jobs.queries) == 3
    assert [q.title for q in jobs.queries] == ["Data Analyst", "Analytics Analyst", "Data Analyst"]
    assert [q.page for q in jobs.queries] == [1, 1, 2]
    assert [q.max_days_old for q in jobs.queries] == [30, 60, 90]
    assert requests[0]["response_format"]["json_schema"]["strict"] is True
    assert json.loads(requests[0]["messages"][1]["content"])["location"] == "Bangalore"
    for i, request in enumerate(requests[1:]):
        assert request["tools"][0]["function"]["name"] == "search_jobs"
        assert request["tool_choice"]["function"]["name"] == "search_jobs"
        assert request["parallel_tool_calls"] is False
        args = request["tools"][0]["function"]["parameters"]
        assert set(args["properties"]) == {"title", "page"}
        context = json.loads(request["messages"][1]["content"])
        assert len(context["previous_attempts"]) == i
    assert KEY not in json.dumps(result) and KEY not in json.dumps(requests)


@pytest.mark.parametrize(
    "bad_reply",
    [
        call("Sales Manager"),
        call(page=4),
        call(name="unknown_tool"),
        call(n=2),
        completion({"role": "assistant", "content": "invented jobs"}),
    ],
)
def test_invalid_model_tool_call_uses_fallback_without_executing_it(model_provider, bad_reply):
    requests = model_provider(bad_reply, call())
    jobs = Jobs()
    plan = build_plan(
        HiringRequest(role="Data Analyst", location="Bangalore"),
        SearchPlanDraft(country="in", title_variants=[]),
    )
    tool = make_jobs_tool(jobs, plan)
    args = GroqSearchController(settings()).choose(plan, [], tool)
    assert args.title == "Data Analyst"
    assert [request["model"] for request in requests] == [PRIMARY, FALLBACK]
    assert jobs.queries == []
    tool.invoke(args.model_dump())
    assert len(jobs.queries) == 1


def test_invalid_tool_calls_exhausted_stop_before_spending_quota(model_provider):
    requests = model_provider(plan_reply(), call("Sales Manager"), call(n=2))
    jobs = Jobs()
    graph = build_graph(search=SearchWorkflow(GroqSearchController(settings()), jobs))
    result = graph.invoke(
        {"request": HiringRequest(role="Data Analyst", location="Bangalore").to_data()},
        config={"configurable": {"thread_id": "bad-tools"}},
    )
    assert result["status"] == "retrieval_failed" and jobs.queries == []
    assert len(requests) == 3 and result["search_attempts"] == []


def test_invalid_plan_country_uses_fallback(model_provider):
    requests = model_provider(plan_reply("jp"), plan_reply("in"))
    draft = GroqSearchController(settings()).plan(
        HiringRequest(role="Data Analyst", location="Bangalore")
    )
    assert draft.country == "in" and len(requests) == 2


def test_missing_groq_key_is_rejected():
    with pytest.raises(SearchUnavailable, match="GROQ_API_KEY"):
        GroqSearchController(Settings(_env_file=None, groq_api_key=""))
