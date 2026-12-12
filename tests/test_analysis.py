"""Grounding, salary normalization, large-batch aggregation and full graph briefs."""

import json
import os
import sys
from datetime import date
from uuid import UUID, uuid4

import pytest
from langgraph.types import Command

from sonde.agent.analysis import AnalysisWorkflow
from sonde.agent.graph import build_graph
from sonde.agent.search import SearchWorkflow
from sonde.agent.search_models import (
    JobPosting,
    SearchPage,
    SearchPlanDraft,
    SearchToolArgs,
    SearchUnavailable,
)
from sonde.agent.state import HiringRequest
from sonde.analytics.brief import MarketBrief, render_markdown
from sonde.analytics.extraction import batch_postings, grounded_extractions
from sonde.analytics.metrics import aggregate, confidence
from sonde.analytics.models import AnalysisUnavailable, BatchExtraction, PostingExtraction
from sonde.analytics.salary import observe_salary

TODAY = date(2026, 12, 12)


def job(n, **changes):
    values = {
        "id": str(n),
        "title": "Data Analyst",
        "company": "Acme",
        "location": "Bangalore",
        "location_area": ["India", "Karnataka", "Bangalore"],
        "description": f"Posting {n}. Python, SQL and Postgres required. Salary ₹6–10 LPA.",
        "source_url": f"https://example.com/jobs/{n}",
        "created": "2026-12-10T10:00:00+00:00",
        "currency": "INR",
        "salary_min": None,
        "salary_max": None,
        "salary_is_predicted": None,
        "salary_period": None,
    }
    return JobPosting.model_validate({**values, **changes}).model_dump(mode="json")


@pytest.mark.parametrize(
    "quote,currency,expected",
    [
        ("₹6–10 LPA", "INR", 800000),
        ("₹50,000/month", "INR", 600000),
        ("INR 10,00,000 per annum", "INR", 1000000),
        ("Rs. 8 lakhs per annum", "INR", 800000),
        ("$30 - $40 per hour", "USD", 72800),
        ("£30-40k per year", "GBP", 35000),
        ("£40k a year", "GBP", 40000),
        ("€4,000 - €5,000 monthly", "EUR", 54000),
        ("£400 per week", "GBP", 20800),
        ("USD 100,000 per year", "INR", None),
        ("from $50 per hour", "USD", None),
        ("₹8 lakh", "INR", None),
        ("£50k-40k annually", "GBP", None),
        ("$30/hour plus $2000/month", "USD", None),
    ],
)
def test_explicit_salary_quotes(quote, currency, expected):
    result = observe_salary(job(1, currency=currency), quote, currency)
    assert result.disclosed
    assert result.annual_midpoint == expected


def test_predicted_unknown_and_incomplete_provider_salary_are_never_invented():
    for prediction in (True, None):
        row = job(
            1,
            salary_min=400000,
            salary_max=800000,
            salary_is_predicted=prediction,
            salary_period="year",
        )
        assert not observe_salary(row, None, "INR").disclosed
        assert observe_salary(row, None, "INR").annual_midpoint is None
    unknown_period = job(2, salary_min=500000, salary_max=800000, salary_is_predicted=False)
    assert observe_salary(unknown_period, None, "INR").disclosed
    assert observe_salary(unknown_period, None, "INR").annual_midpoint is None
    one_bound = job(3, salary_min=500000, salary_is_predicted=False, salary_period="year")
    assert observe_salary(one_bound, None, "INR").disclosed
    assert observe_salary(one_bound, None, "INR").annual_midpoint is None


def test_explicit_provider_period_and_part_time():
    provider = job(
        1, salary_min=40000, salary_max=60000, salary_is_predicted=False, salary_period="month"
    )
    assert observe_salary(provider, None, "INR").annual_midpoint == 600000
    assert (
        observe_salary({**provider, "contract_time": "part_time"}, None, "INR").annual_midpoint
        is None
    )
    # Explicit disclosed text is independent from an API-predicted estimate.
    assert (
        observe_salary({**provider, "salary_is_predicted": True}, "₹7 LPA", "INR").annual_midpoint
        == 700000
    )


def test_grounded_skills_merge_aliases_once_per_post_and_reject_fabrication():
    row = job(
        1,
        description=(
            "Python, SQL, Postgres and PostgreSQL required. Salary ₹6–10 LPA. C++ experience."
        ),
    )
    result = BatchExtraction(
        records=[
            PostingExtraction(
                id="1",
                skills=["Python", "SQL", "Postgres", "PostgreSQL", "Go", "C"],
                salary_quote="₹6–10 LPA",
            )
        ]
    )
    grounded, rejected = grounded_extractions([row], result)
    assert grounded == [
        {"id": "1", "skills": ["Python", "SQL", "PostgreSQL"], "salary_quote": "₹6–10 LPA"}
    ]
    assert rejected == 2
    bogus = BatchExtraction(records=[PostingExtraction(id="1", skills=[], salary_quote="₹999 LPA")])
    grounded, rejected = grounded_extractions([row], bogus)
    assert grounded[0]["salary_quote"] is None and rejected == 1


def test_mismatched_ids_cannot_contaminate_evidence():
    result = BatchExtraction(
        records=[PostingExtraction(id="wrong", skills=["SQL"], salary_quote=None)]
    )
    with pytest.raises(ValueError, match="posting IDs"):
        grounded_extractions([job(1)], result)


def test_metrics_percentiles_counts_and_safe_denominators():
    postings = [
        job(
            1, salary_min=100000, salary_max=100000, salary_is_predicted=False, salary_period="year"
        ),
        job(
            2,
            salary_min=200000,
            salary_max=200000,
            salary_is_predicted=False,
            salary_period="year",
            company="ACME",
        ),
        job(
            3,
            salary_min=300000,
            salary_max=300000,
            salary_is_predicted=False,
            salary_period="year",
            company="Elsewhere",
            created="2026-11-01T00:00:00Z",
        ),
        job(
            4,
            salary_min=400000,
            salary_max=400000,
            salary_is_predicted=False,
            salary_period="year",
            company=None,
            created=None,
        ),
        job(
            5,
            salary_min=999000,
            salary_max=999000,
            salary_is_predicted=True,
            salary_period="year",
            created="2027-01-01T00:00:00Z",
        ),
    ]
    extractions = [
        {"id": "1", "skills": ["SQL", "SQL", "Python"], "salary_quote": None},
        {"id": "2", "skills": ["sql"], "salary_quote": None},
    ]
    result = aggregate(
        postings + [postings[0]], extractions, currency="INR", provider_total=100, as_of=TODAY
    )
    assert result.demand.unique_postings == 5 and result.demand.recent_14_days == 2
    assert result.demand.dated_postings == 3 and result.demand.distinct_employers == 2
    assert result.demand.top_employers[0].posting_count == 3
    assert result.demand.first_query_provider_total == 100
    pay = result.compensation
    assert pay.disclosed_postings == 4 and pay.disclosure_percent == 80
    assert pay.predicted_postings == 1 and pay.comparable_postings == 4
    assert (pay.median, pay.p25, pay.p75) == (250000, 175000, 325000)
    assert result.skills.analysed_postings == 2
    assert (
        result.skills.top_skills[0].name == "SQL" and result.skills.top_skills[0].posting_count == 2
    )


def test_empty_sample_has_no_division_or_made_up_compensation():
    result = aggregate([], [], currency="USD", provider_total=None, as_of=TODAY)
    assert result.compensation.median is None and result.compensation.disclosure_percent is None
    assert result.demand.unique_postings == 0 and not result.skills.top_skills
    assert confidence(25, 0.7) == "High" and confidence(10, 0.35) == "Medium"
    assert confidence(100, 0.2) == "Low" and confidence(5, 1) == "Low"


class Extractor:
    def __init__(self, *, fail_at=None, fatal=False):
        self.calls = []
        self.fail_at = fail_at
        self.fatal = fatal

    def extract(self, postings):
        self.calls.append(postings)
        if len(self.calls) == self.fail_at:
            raise AnalysisUnavailable("Simulated analysis failure", stop=self.fatal)
        return BatchExtraction(
            records=[
                PostingExtraction(
                    id=row["id"], skills=["Python", "SQL", "Postgres"], salary_quote="₹6–10 LPA"
                )
                for row in postings
            ]
        )


class Controller:
    def plan(self, request):
        return SearchPlanDraft(country="in", title_variants=[])

    def choose(self, plan, attempts, jobs_tool):
        return SearchToolArgs(title=plan.title_variants[0], page=1)


class Jobs:
    def __init__(self, rows, fail=False):
        self.rows = rows
        self.calls = []
        self.fail = fail

    def search(self, query):
        self.calls.append(query)
        if self.fail:
            raise SearchUnavailable("Simulated provider error")
        rows = self.rows if len(self.calls) == 1 else []
        return SearchPage(
            provider_total=len(self.rows), raw_count=len(rows), malformed_count=0, postings=rows
        )


def run(rows, extractor=None, *, role="Data Analyst", location="Bangalore", fail=False):
    jobs = Jobs(rows, fail=fail)
    extractor = extractor or Extractor()
    graph = build_graph(
        search=SearchWorkflow(Controller(), jobs), analysis=AnalysisWorkflow(extractor)
    )
    config = {"configurable": {"thread_id": "report-test"}}
    result = graph.invoke(
        {"request": HiringRequest(role=role, location=location).to_data()}, config=config
    )
    return result, graph, config, jobs, extractor


def test_full_report_json_markdown_and_evidence_are_consistent():
    rows = [job(n) for n in range(25)]
    result, graph, config, jobs, extractor = run(rows)
    assert result["status"] == "report_complete" and len(jobs.calls) == 1
    brief = MarketBrief.model_validate(result["report"])
    assert brief.metrics.demand.unique_postings == 25
    assert brief.metrics.skills.analysed_postings == 25
    assert brief.metrics.compensation.median == 800000
    assert brief.recommendations.salary_band.low == 800000
    assert brief.recommendations.salary_band.high == 800000
    assert brief.recommendations.salary_band.confidence == "High"
    assert brief.metrics.skills.top_skills[0].posting_count == 25
    assert len(extractor.calls) == 3
    assert len(brief.evidence) == 25
    ids = {ref.posting_id for ref in brief.evidence}
    for insight in brief.insights:
        assert set(insight.evidence_ids) <= ids
        assert len(set(insight.evidence_ids)) == insight.supporting_postings
    assert result["report_markdown"] == render_markdown(brief)
    assert "INR 800,000" in result["report_markdown"]
    json_text = brief.model_dump_json()
    assert "Salary ₹6–10 LPA" not in json_text
    assert "Python, SQL and Postgres required" not in json_text
    assert graph.get_state(config).next == ()
    json.dumps(graph.get_state(config).values)


def test_larger_than_200_posts_are_batched_and_all_merged_once():
    rows = [
        job(
            n,
            description=(
                "Python, SQL and Postgres required. Salary ₹6–10 LPA. " + str(n) + "x" * 1000
            ),
        )
        for n in range(205)
    ]
    batches = list(batch_postings(rows))
    assert len(batches) > 1 and all(len(batch) <= 12 for batch in batches)
    assert sum(len(batch) for batch in batches) == 205
    extractor = Extractor()
    state = AnalysisWorkflow(extractor).analyse(
        {"postings": rows, "status": "retrieval_complete", "run_notes": []}
    )
    assert len(state["analysis_extractions"]) == 205
    metrics = aggregate(
        rows, state["analysis_extractions"], currency="INR", provider_total=1000, as_of=TODAY
    )
    assert metrics.skills.analysed_postings == 205
    assert metrics.compensation.comparable_postings == 205
    assert metrics.skills.top_skills[0].posting_count == 205


def test_failed_batch_preserves_remaining_batches_and_marks_partial():
    result, _, _, jobs, extractor = run([job(n) for n in range(25)], Extractor(fail_at=2))
    brief = MarketBrief.model_validate(result["report"])
    assert result["status"] == "report_partial" and len(jobs.calls) == 1
    assert len(extractor.calls) == 3 and brief.metrics.skills.analysed_postings == 13
    assert brief.metrics.demand.unique_postings == 25
    assert brief.run_notes.analysis_batches[1]["error"]


def test_fatal_model_failure_skips_remaining_batches_without_more_requests():
    result, _, _, jobs, extractor = run(
        [job(n) for n in range(25)], Extractor(fail_at=1, fatal=True)
    )
    brief = MarketBrief.model_validate(result["report"])
    assert result["status"] == "report_partial" and len(jobs.calls) == 1
    assert len(extractor.calls) == 1 and brief.metrics.skills.analysed_postings == 0
    assert brief.recommendations.salary_band is None and not brief.recommendations.top_skills


def test_zero_postings_report_has_no_llm_calls_and_explicit_low_evidence():
    result, _, _, jobs, extractor = run([])
    brief = MarketBrief.model_validate(result["report"])
    assert result["status"] == "report_partial" and len(jobs.calls) == 3
    assert extractor.calls == [] and brief.metrics.compensation.median is None
    assert all(insight.confidence == "Low" for insight in brief.insights)
    assert (
        brief.hiring_outlook.confidence == "Low" and "insufficient" in brief.hiring_outlook.reason
    )


def test_initial_api_failure_produces_no_report():
    result, _, _, jobs, extractor = run([], fail=True)
    assert result["status"] == "retrieval_failed" and result["report"] is None
    assert len(jobs.calls) == 1 and extractor.calls == []


def test_report_contains_clarification_exchange_after_resume():
    result, graph, config, jobs, extractor = run(
        [job(n) for n in range(25)], role="Analyst", location="Bangalore"
    )
    assert result["__interrupt__"] and jobs.calls == [] and extractor.calls == []
    result = graph.invoke(Command(resume={"role": "Data Analyst"}), config=config)
    brief = MarketBrief.model_validate(result["report"])
    assert brief.run_notes.clarification_rounds == 1
    assert brief.run_notes.clarification_history[0]["answers"] == {"role": "Data Analyst"}
    assert "Round 1" in result["report_markdown"]


def test_cli_exports_matching_json_and_markdown(tmp_path, monkeypatch, capsys):
    from sonde.agent import __main__ as cli
    from sonde.agent import runs
    from sonde.agent.clarification import RuleBasedClarifier
    from sonde.config import Settings

    rows = [job(n) for n in range(25)]
    monkeypatch.setattr(cli, "get_settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(runs, "GroqClarifier", lambda settings: RuleBasedClarifier())
    monkeypatch.setattr(runs, "GroqSearchController", lambda settings: Controller())
    monkeypatch.setattr(runs, "AdzunaClient", lambda settings: Jobs(rows))
    monkeypatch.setattr(runs, "GroqMarketExtractor", lambda settings: Extractor())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sonde.agent",
            "--report",
            "--role",
            "Data Analyst",
            "--location",
            "Bangalore",
            "--output-dir",
            str(tmp_path),
        ],
    )
    assert cli.main() == 0
    data = MarketBrief.model_validate_json((tmp_path / "brief.json").read_text())
    assert (tmp_path / "brief.md").read_text() == render_markdown(data)
    assert "report_complete" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2


def test_validated_brief_rejects_mismatched_support_counts():
    from pydantic import ValidationError

    result, _, _, _, _ = run([job(n) for n in range(25)])
    report = result["report"]
    report["insights"][0]["supporting_postings"] = 900
    with pytest.raises(ValidationError, match="supporting evidence"):
        MarketBrief.model_validate(report)


@pytest.mark.parametrize("prefer_unpooled", [True, False], ids=["unpooled", "direct-fallback"])
def test_postgres_cli_resumes_and_archives_report(prefer_unpooled, monkeypatch, capsys):
    from sonde.agent import __main__ as cli
    from sonde.agent import runs
    from sonde.agent.clarification import RuleBasedClarifier
    from sonde.config import Settings

    database_url = os.getenv("SONDE_TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("Set SONDE_TEST_DATABASE_URL to a disposable PostgreSQL database")
    jobs = Jobs([job(n) for n in range(25)])
    settings = Settings(
        _env_file=None,
        database_url=(
            "host=ep-example-pooler.us-east-2.aws.neon.tech" if prefer_unpooled else database_url
        ),
        database_url_unpooled=database_url if prefer_unpooled else "",
    )
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(runs, "GroqClarifier", lambda settings: RuleBasedClarifier())
    monkeypatch.setattr(runs, "GroqSearchController", lambda settings: Controller())
    monkeypatch.setattr(runs, "AdzunaClient", lambda settings: jobs)
    monkeypatch.setattr(runs, "GroqMarketExtractor", lambda settings: Extractor())

    def invoke(*args):
        monkeypatch.setattr(sys, "argv", ["sonde.agent", *args])
        code = cli.main()
        return code, capsys.readouterr().out

    def stop(prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", stop)
    code, output = invoke("--report", "--role", "Engineer", "--location", "Bangalore")
    assert code == 1
    thread_id = output.splitlines()[0].removeprefix("Run ID: ")
    assert f"--resume {thread_id}" in output
    assert not jobs.calls

    monkeypatch.setattr("builtins.input", lambda prompt: "Data Analyst")
    code, output = invoke("--resume", thread_id)
    assert code == 0
    assert "report_complete" in output
    assert len(jobs.calls) == 1

    code, _ = invoke("--resume", thread_id)
    assert code == 0
    assert len(jobs.calls) == 1
    _, output = invoke("--history")
    rows = [row for row in json.loads(output) if row["thread_id"] == thread_id]
    assert len(rows) == 1
    row = rows[0]
    assert row["request"]["role"] == "Data Analyst"
    assert row["status"] == "report_complete"
    assert row["postings_count"] == 25
    assert row["has_report"]
    assert row["search_attempts"][0]["added_count"] == 25
    _, output = invoke("--show-report", thread_id)
    assert len(jobs.calls) == 1
    with cli.open_store(database_url) as store:
        saved = store.report(UUID(thread_id))
    assert saved is not None
    assert output.rstrip() == render_markdown(MarketBrief.model_validate(saved["report"])).rstrip()


def test_workspace_reopens_and_resumes_only_its_own_run(monkeypatch):
    from sonde.agent import runs
    from sonde.agent.clarification import RuleBasedClarifier
    from sonde.agent.runs import RunUnavailable
    from sonde.config import Settings
    from sonde.services.workspace import Workspace

    database_url = os.getenv("SONDE_TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("Set SONDE_TEST_DATABASE_URL to a disposable PostgreSQL database")
    jobs = Jobs([job(n) for n in range(25)])
    monkeypatch.setattr(runs, "GroqClarifier", lambda settings: RuleBasedClarifier())
    monkeypatch.setattr(runs, "GroqSearchController", lambda settings: Controller())
    monkeypatch.setattr(runs, "AdzunaClient", lambda settings: jobs)
    monkeypatch.setattr(runs, "GroqMarketExtractor", lambda settings: Extractor())

    settings = Settings(_env_file=None, database_url_unpooled=database_url)
    owner, stranger, run_id = uuid4(), uuid4(), uuid4()
    stages = []
    workspace = Workspace(settings, owner)
    paused = workspace.start(
        run_id, HiringRequest(role="Engineer", location="Bangalore"), stages.append
    )
    assert paused.status == "awaiting_clarification"
    assert paused.questions[0]["field"] == "role"
    assert not jobs.calls
    with pytest.raises(RunUnavailable, match="already exists"):
        workspace.start(run_id, HiringRequest(role="Engineer"), stages.append)
    assert not jobs.calls

    other = Workspace(settings, stranger)
    assert other.history() == []
    with pytest.raises(RunUnavailable, match="could not be found"):
        other.open(run_id)
    with pytest.raises(RunUnavailable, match="could not be found"):
        other.resume(run_id, paused.interrupt_id, {"role": "Data Analyst"}, stages.append)

    refreshed = Workspace(settings, owner)
    assert refreshed.open(run_id).questions == paused.questions
    assert refreshed.history()[0]["status"] == "awaiting_clarification"
    finished = refreshed.resume(
        run_id, paused.interrupt_id, {"role": "Data Analyst"}, stages.append
    )
    assert finished.status == "report_complete"
    assert finished.report is not None
    assert finished.markdown == render_markdown(finished.report)
    assert refreshed.history()[0]["id"] == str(run_id)
    assert refreshed.history()[0]["status"] == "report_complete"
    assert refreshed.open(run_id).report == finished.report
    with pytest.raises(RunUnavailable, match="questions have changed"):
        refreshed.resume(run_id, paused.interrupt_id, {"role": "Data Analyst"}, stages.append)
    assert len(jobs.calls) == 1
    assert "Searching job postings" in stages
    assert "Analysing posting evidence" in stages


def test_hosted_action_budget_is_enforced_by_postgres():
    from sonde.agent.persistence import open_store
    from sonde.agent.runs import RunUnavailable
    from sonde.config import Settings
    from sonde.services.workspace import Workspace

    database_url = os.getenv("SONDE_TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("Set SONDE_TEST_DATABASE_URL to a disposable PostgreSQL database")
    settings = Settings(
        _env_file=None,
        database_url_unpooled=database_url,
        sonde_hosted=True,
        sonde_demo_actions_per_day=2,
    )
    first = Workspace(settings, uuid4())
    second = Workspace(settings, uuid4())
    with open_store(database_url) as store, store.connection.transaction(force_rollback=True):
        store.connection.execute("DELETE FROM sonde_demo_usage")
        first._reserve_action(store)
        second._reserve_action(store)
        with pytest.raises(RunUnavailable, match="live run limit"):
            first._reserve_action(store)
