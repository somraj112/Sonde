"""Quota-bounded retrieval, real tool execution and HTTP normalization without live APIs."""

import json
from collections.abc import Iterable

import httpx
import pytest
from langgraph.types import Command

from sonde.agent.graph import build_graph
from sonde.agent.search import SearchWorkflow, build_plan, make_jobs_tool
from sonde.agent.search_models import (
    SearchPlanDraft,
    SearchQuery,
    SearchToolArgs,
    SearchUnavailable,
)
from sonde.agent.state import HiringRequest
from sonde.config import Settings
from sonde.services.adzuna import AdzunaClient

ID = "mock-application-id"
KEY = "mock-application-key"


def settings() -> Settings:
    return Settings(_env_file=None, adzuna_app_id=ID, adzuna_app_key=KEY)


def ad(n: int, **changes) -> dict:
    row = {
        "id": str(n),
        "title": "Senior Data Analyst",
        "company": {"display_name": f"Test Employer {n}"},
        "location": {"display_name": "Bangalore", "area": ["India", "Karnataka", "Bangalore"]},
        "description": f"Analyze data and develop SQL reports for customer team {n}.",
        "redirect_url": f"https://example.com/job/{n}",
        "created": "2026-12-01T10:30:00Z",
        "salary_min": 500000,
        "salary_max": 900000,
        "salary_is_predicted": "0",
    }
    row.update(changes)
    return row


def page(rows: Iterable[dict], count: int = 400) -> dict:
    return {"count": count, "results": list(rows)}


@pytest.fixture
def provider():
    clients = []

    def setup(*replies):
        pending = list(replies)
        calls = []

        def handle(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            assert pending, "Unexpected extra Adzuna request"
            reply = pending.pop(0)
            if reply == "timeout":
                raise httpx.ReadTimeout("Mock timeout with sensitive URL", request=request)
            if isinstance(reply, int):
                return httpx.Response(reply, json={"error": f"Sensitive detail {KEY}"})
            if reply == "invalid-json":
                return httpx.Response(200, text="not JSON")
            return httpx.Response(200, json=reply)

        client = httpx.Client(transport=httpx.MockTransport(handle))
        clients.append(client)
        return AdzunaClient(settings(), client=client), calls

    yield setup
    for client in clients:
        client.close()


class Controller:
    def __init__(self, country="in", choices=None):
        self.country = country
        self.choices = list(choices) if choices else []
        self.plans = []
        self.decisions = []

    def plan(self, request):
        self.plans.append(request)
        return SearchPlanDraft(
            country=self.country, title_variants=["Analytics Analyst", "Analyst"]
        )

    def choose(self, plan, attempts, jobs_tool):
        assert jobs_tool.name == "search_jobs"
        self.decisions.append((plan, list(attempts)))
        return SearchToolArgs(
            title=self.choices.pop(0) if self.choices else plan.title_variants[0], page=1
        )


def query() -> SearchQuery:
    return SearchQuery(
        country="in",
        where="Bangalore",
        scope="local",
        title="Data Analyst",
        page=1,
        max_days_old=30,
        results_per_page=50,
    )


def run(client, controller=None, role="Data Analyst", location="Bangalore", thread="search"):
    graph = build_graph(search=SearchWorkflow(controller or Controller(), client))
    cfg = {"configurable": {"thread_id": thread}}
    result = graph.invoke(
        {"request": HiringRequest(role=role, location=location).to_data()}, config=cfg
    )
    return result, graph, cfg


def test_single_call_budget_stops_before_broadening(provider):
    client, calls = provider(page([ad(1)]))
    graph = build_graph(search=SearchWorkflow(Controller(), client, max_rounds=1))
    result = graph.invoke(
        {"request": HiringRequest(role="Data Analyst", location="Bangalore").to_data()},
        config={"configurable": {"thread_id": "one-call"}},
    )
    assert result["status"] == "retrieval_partial"
    assert result["search_retries"] == 0
    assert len(result["search_attempts"]) == len(calls) == 1


def test_one_call_adapter_and_normalization(provider):
    client, calls = provider(
        page(
            [
                ad(1),
                ad(2, salary_min="bad", salary_max=-10, salary_is_predicted="1", created="bad"),
                ad(3, salary_min=10, salary_max=5, company=None, location=None),
                ad(4, redirect_url="javascript:alert(1)"),
                ad(5, redirect_url="https://example.com/job?app_key=secret"),
                ad(6, id=None),
                "malformed row",
            ]
        )
    )
    result = client.search(query())
    assert len(calls) == 1
    request = calls[0]
    assert request.url.path == "/v1/api/jobs/in/search/1"
    assert request.url.scheme == "https"
    params = request.url.params
    assert params["app_id"] == ID and params["app_key"] == KEY
    assert params["title_only"] == "Data Analyst" and params["where"] == "Bangalore"
    assert params["max_days_old"] == "30" and params["results_per_page"] == "50"
    assert result.provider_total == 400 and result.raw_count == 7 and result.malformed_count == 4
    good, missing, reversed_pay = result.postings
    assert good.currency == "INR" and good.salary_is_predicted is False
    assert good.created == "2026-12-01T10:30:00+00:00"
    assert missing.salary_min is None and missing.salary_max is None and missing.created is None
    assert missing.salary_is_predicted is True
    assert reversed_pay.salary_min is None and reversed_pay.salary_max is None
    assert reversed_pay.company is None and reversed_pay.location is None
    assert ID not in result.model_dump_json() and KEY not in result.model_dump_json()


@pytest.mark.parametrize(
    "reply, expected",
    [
        (401, "access denied"),
        (403, "access denied"),
        (429, "quota"),
        (500, "HTTP 500"),
        ("timeout", "timed out"),
        ("invalid-json", "invalid JSON"),
        ({"error": "bad"}, "listings array"),
    ],
)
def test_provider_error_is_safe_and_never_retried(provider, reply, expected):
    client, calls = provider(reply)
    with pytest.raises(SearchUnavailable, match=expected) as exc:
        client.search(query())
    assert len(calls) == 1
    assert KEY not in str(exc.value) and ID not in str(exc.value)


def test_missing_credentials_rejected():
    with pytest.raises(SearchUnavailable, match="ADZUNA_APP_ID"):
        AdzunaClient(Settings(_env_file=None, adzuna_app_id="", adzuna_app_key=""))


def test_clear_request_stops_after_enough_unique_postings(provider):
    client, calls = provider(page(ad(n) for n in range(25)))
    result, graph, cfg = run(client)
    assert result["status"] == "retrieval_complete"
    assert len(result["postings"]) == 25 and len(calls) == 1
    assert result["search_retries"] == 0
    assert result["search_attempts"][0]["added_count"] == 25
    assert graph.get_state(cfg).next == ()
    json.dumps(graph.get_state(cfg).values)


@pytest.mark.parametrize("location", ["Banglore", "Banglore, India"])
def test_banglore_typo_uses_bangalore_for_adzuna(provider, location):
    client, calls = provider(page(ad(n, title="Software Engineer") for n in range(25)))
    result, _, _ = run(client, Controller(country=None), "Software Engineer", location)

    assert result["status"] == "retrieval_complete"
    assert len(calls) == 1
    assert calls[0].url.path == "/v1/api/jobs/in/search/1"
    assert calls[0].url.params["where"] == "Bangalore"
    assert calls[0].url.params["distance"] == "25"


def test_low_yield_broadens_twice_deduplicates_and_preserves_geography(provider):
    duplicate = ad(1)
    clone = {**duplicate, "id": "different-id", "redirect_url": "https://example.com/clone"}
    client, calls = provider(
        page([duplicate, ad(10, title="Sales Manager"), ad(11, redirect_url="")]),
        page([duplicate, clone, ad(2, title="Analytics Analyst")]),
        page([ad(2, title="Analytics Analyst"), ad(3)]),
    )
    controller = Controller(choices=["Data Analyst", "Analytics Analyst", "Data Analyst"])
    result, graph, cfg = run(client, controller)
    assert result["status"] == "retrieval_partial" and result["search_retries"] == 2
    assert len(calls) == 3 and len(result["postings"]) == 3
    assert [r.url.params["max_days_old"] for r in calls] == ["30", "60", "90"]
    assert all(r.url.params["where"] == "Bangalore" for r in calls)
    attempts = result["search_attempts"]
    assert attempts[0]["irrelevant_count"] == 1 and attempts[0]["malformed_count"] == 1
    assert attempts[1]["duplicate_count"] == 2 and attempts[1]["added_count"] == 1
    assert attempts[2]["duplicate_count"] == 1
    assert [len(attempts) for _, attempts in controller.decisions] == [0, 1, 2]
    assert any("limited evidence" in note for note in result["run_notes"])
    assert graph.get_state(cfg).next == ()


def test_later_api_failure_keeps_collected_evidence(provider):
    client, calls = provider(page([ad(1)]), 429)
    result, _, _ = run(client)
    assert result["status"] == "retrieval_partial"
    assert len(result["postings"]) == 1 and len(calls) == 2
    assert "quota" in result["search_attempts"][1]["error"]
    assert KEY not in json.dumps(result)


def test_initial_failure_stops_without_evidence(provider):
    client, calls = provider(429)
    result, _, _ = run(client)
    assert result["status"] == "retrieval_failed" and result["postings"] == []
    assert len(calls) == 1 and result["search_retries"] == 0


def test_empty_pages_end_with_thin_evidence_note(provider):
    client, calls = provider(page([], 0), page([], 0), page([], 0))
    result, _, _ = run(client)
    assert result["status"] == "retrieval_partial" and result["postings"] == []
    assert len(calls) == 3
    assert any("Only 0 relevant" in note for note in result["run_notes"])


def test_ambiguous_request_blocks_all_search_calls_until_resumed(provider):
    client, calls = provider(
        page(
            ad(
                n,
                title="Software Engineer",
                location={"display_name": "Austin", "area": ["US", "Texas", "Austin"]},
            )
            for n in range(25)
        )
    )
    controller = Controller(country="us")
    result, graph, cfg = run(client, controller, role="Engineer", location="Texas")
    assert result["__interrupt__"] and result["status"] == "awaiting_clarification"
    assert calls == [] and controller.plans == []
    resumed = graph.invoke(
        Command(resume={"role": "Software Engineer", "location": "Austin, Texas"}), config=cfg
    )
    assert resumed["status"] == "retrieval_complete" and len(calls) == 1
    assert calls[0].url.path == "/v1/api/jobs/us/search/1"
    assert calls[0].url.params["where"] == "Austin, Texas"
    assert controller.plans[0].role == "Software Engineer"
    assert resumed["clarification_rounds"] == 1


def test_country_guard_prevents_wrong_market(provider):
    client, calls = provider()
    result, _, _ = run(client, Controller(country="gb"))
    assert result["status"] == "retrieval_failed" and calls == []
    assert "conflicts" in result["run_notes"][-1]


def test_unsupported_market_fails_without_calls(provider):
    client, calls = provider()
    result, _, _ = run(client, Controller(country=None), location="Tokyo, Japan")
    assert result["status"] == "retrieval_failed" and calls == []
    assert "supported Adzuna country" in result["run_notes"][-1]


def test_invalid_title_cannot_trigger_tool(provider):
    client, calls = provider()
    result, _, _ = run(client, Controller(choices=["Sales Manager"]))
    assert result["status"] == "retrieval_failed" and calls == []
    assert "outside" in result["run_notes"][-1]


def test_plan_keeps_origin_role_and_normalizes_location():
    plan = build_plan(
        HiringRequest(role="Software Engineer", location="- Austin, Texas"),
        SearchPlanDraft(
            country="us", title_variants=["Engineer", "Software Developer", "software engineer"]
        ),
    )
    assert plan.where == "Austin, Texas" and plan.country == "us"
    assert plan.title_variants == ["Software Engineer", "Software Developer"]


def test_explicit_region_uses_hierarchy_not_local_radius(provider):
    client, calls = provider(page([]))
    plan = build_plan(
        HiringRequest(role="Civil Engineer", location="Entire state of Texas"),
        SearchPlanDraft(country="us", title_variants=[]),
    )
    make_jobs_tool(client, plan).invoke({"title": "Civil Engineer", "page": 1})
    assert plan.scope == "region"
    assert calls[0].url.params["location0"] == "US"
    assert calls[0].url.params["location1"] == "Texas"
    assert "distance" not in calls[0].url.params


def test_full_country_has_no_local_filter(provider):
    client, calls = provider(page([]))
    plan = build_plan(
        HiringRequest(role="Data Analyst", location="Entire country of India"),
        SearchPlanDraft(country="in", title_variants=[]),
    )
    make_jobs_tool(client, plan).invoke({"title": "Data Analyst", "page": 1})
    assert plan.scope == "country"
    assert "where" not in calls[0].url.params and "location1" not in calls[0].url.params


def test_location_mismatch_and_missing_location_are_not_counted_as_relevant(provider):
    client, calls = provider(
        page(
            [
                ad(1),
                ad(2, location=None),
                ad(3, location={"display_name": "London", "area": ["UK", "London"]}),
            ]
        ),
        page([]),
        page([]),
    )
    result, _, _ = run(client)
    assert len(calls) == 3 and len(result["postings"]) == 1
    assert result["search_attempts"][0]["irrelevant_count"] == 2
