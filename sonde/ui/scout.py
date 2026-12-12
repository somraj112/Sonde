"""Reflex state and presentation data for the Scout Workspace."""

import asyncio
import logging
from collections.abc import Callable
from hmac import compare_digest
from typing import TypedDict
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import reflex as rx
from psycopg import Error as PostgresError
from pydantic import ValidationError
from reflex.config import get_config

from sonde.agent.clarification import AssessmentUnavailable
from sonde.agent.persistence import PooledConnectionError
from sonde.agent.runs import Progress, RunUnavailable
from sonde.agent.search_models import SearchUnavailable
from sonde.agent.state import HiringRequest, QuestionData
from sonde.analytics.brief import MarketBrief
from sonde.analytics.models import AnalysisUnavailable
from sonde.config import get_settings
from sonde.services.workspace import RunView, Workspace

logger = logging.getLogger(__name__)

STATUS_LABELS = {
    "awaiting_clarification": "Awaiting answers",
    "report_complete": "Brief ready",
    "report_partial": "Partial brief",
    "assessment_failed": "Assessment failed",
    "retrieval_failed": "Search failed",
    "needs_input": "More detail needed",
    "interrupted": "Run interrupted",
    "running": "Run in progress",
}


class Metric(TypedDict):
    label: str
    value: str
    detail: str


class EvidenceLink(TypedDict):
    label: str
    url: str


class InsightCard(TypedDict):
    label: str
    finding: str
    support: str
    links: list[EvidenceLink]


def evidence_url(value: str) -> bool:
    try:
        url = urlsplit(value)
        return url.scheme in ("https", "http") and bool(url.hostname) and url.username is None
    except ValueError:
        return False


def error_message(exc: Exception) -> str:
    if isinstance(
        exc,
        (
            RunUnavailable,
            PooledConnectionError,
            AssessmentUnavailable,
            SearchUnavailable,
            AnalysisUnavailable,
        ),
    ):
        return str(exc)
    if isinstance(exc, PostgresError):
        return "Could not reach the run database. Check the PostgreSQL configuration and retry."
    if isinstance(exc, ValidationError):
        return "The request or saved brief could not be validated."
    logger.error("Workspace operation failed (%s)", type(exc).__name__)
    return "Sonde could not finish this operation. Reopen the run from history to check its status."


class ScoutState(rx.State):
    workspace_key: str = rx.LocalStorage(name="sonde-workspace")
    selected_run: str = rx.LocalStorage(name="sonde-active-run")
    busy: bool = False
    initialized: bool = False
    phase: str = ""
    error: str = ""
    status: str = ""
    role: str = ""
    location: str = ""
    round_number: int = 0
    questions: list[QuestionData] = []
    history: list[dict[str, str]] = []
    notes: list[str] = []
    as_of: str = ""
    metrics: list[Metric] = []
    summaries: list[str] = []
    insights: list[InsightCard] = []
    recommendations: list[str] = []
    employers: list[str] = []
    skills: list[str] = []
    attempts: list[str] = []
    assumptions: list[str] = []
    exchanges: list[str] = []
    source: list[EvidenceLink] = []
    _interrupt_id: str = ""
    _report_json: str = ""
    _report_markdown: str = ""
    _unlocked: bool = False
    access_error: str = ""

    @rx.var(cache=False)
    def access_required(self) -> bool:
        # Also lock if the app is launched with a nonlocal public frontend URL.
        config = get_config()
        external_app = any(
            urlsplit(url).hostname not in ("localhost", "127.0.0.1", "::1")
            for url in (config.deploy_url, config.api_url)
            if url
        )
        try:
            protected = get_settings().protected_workspace
        except ValidationError:
            return True
        return (protected or external_app) and not self._unlocked

    @rx.event
    def unlock(self, form: dict[str, str]):
        try:
            passcode = get_settings().sonde_demo_passcode
        except ValidationError:
            self.access_error = "Workspace access is unavailable. Contact the operator."
            return
        expected = passcode.get_secret_value() if passcode is not None else ""
        if len(expected) < 24:
            self.access_error = "Workspace access is unavailable. Contact the operator."
            return
        submitted = form.get("passcode")
        if not isinstance(submitted, str) or not compare_digest(
            submitted.encode(), expected.encode()
        ):
            self.access_error = "That passcode did not match."
            return
        self._unlocked = True
        self.access_error = ""
        return ScoutState.load_workspace

    def _workspace(self) -> Workspace:
        if self.access_required:
            raise RunUnavailable("Unlock the workspace first.")
        return Workspace(get_settings(), UUID(self.workspace_key))

    def _clear_view(self) -> None:
        self._apply(RunView(status="", request=HiringRequest()))

    def _apply(self, view: RunView) -> None:
        self.status = view.status
        self.role = view.request.role
        self.location = view.request.location
        self.questions = view.questions
        self.round_number = view.round_number
        self._interrupt_id = view.interrupt_id
        self.notes = view.notes
        self.metrics = []
        self._report_json = ""
        self._report_markdown = ""
        if view.report is not None:
            self._display_report(view.report)
            self._report_json = view.report.model_dump_json(indent=2) + "\n"
            self._report_markdown = view.markdown

    def _display_report(self, report: MarketBrief) -> None:
        self.as_of = report.as_of.isoformat()
        demand, pay, skills = (
            report.metrics.demand,
            report.metrics.compensation,
            report.metrics.skills,
        )
        median = f"{pay.currency} {pay.median:,.0f}" if pay.median is not None else "Unavailable"
        self.metrics = [
            {
                "label": "Unique postings",
                "value": str(demand.unique_postings),
                "detail": f"{demand.recent_14_days} posted within 14 days",
            },
            {
                "label": "Median annualized pay",
                "value": median,
                "detail": f"{pay.comparable_postings} comparable postings",
            },
            {
                "label": "Named employers",
                "value": str(demand.distinct_employers),
                "detail": f"Named in {demand.named_employer_postings} postings",
            },
            {
                "label": "Hiring outlook",
                "value": report.hiring_outlook.label,
                "detail": f"{report.hiring_outlook.confidence} confidence",
            },
        ]
        self.summaries = [*report.summary, report.hiring_outlook.reason]
        links = {item.posting_id: item.url for item in report.evidence if evidence_url(item.url)}
        self.insights = [
            {
                "label": f"{insight.dimension} · {insight.confidence} confidence",
                "finding": insight.finding,
                "support": f"Supporting postings ({insight.supporting_postings})",
                "links": [
                    {"label": posting_id, "url": links[posting_id]}
                    for posting_id in insight.evidence_ids
                    if posting_id in links
                ],
            }
            for insight in report.insights
        ]
        recommendation = report.recommendations
        band = recommendation.salary_band
        salary = (
            f"{band.currency} {band.low:,.0f}–{band.high:,.0f} annually" if band else "Unavailable"
        )
        self.recommendations = [
            f"Title: {recommendation.suggested_title}. {recommendation.title_reason}",
            f"Salary band: {salary}. {recommendation.salary_reason}",
            f"Skills: {', '.join(recommendation.top_skills) or 'Unavailable'}. "
            f"{recommendation.skills_reason}",
        ]
        self.employers = [f"{item.name} · {item.posting_count}" for item in demand.top_employers]
        self.skills = [f"{item.name} · {item.posting_count}" for item in skills.top_skills]
        self.attempts = [
            f"{item['query']['title']} · {item['query']['max_days_old']} days"
            f" · {item['added_count']} unique added"
            + (f" · {item['error']}" if item["error"] else "")
            for item in report.run_notes.search_attempts
        ]
        self.exchanges = [
            f"Round {turn['round']} · {question['prompt']} "
            f"{turn['answers'].get(question['field'], 'No valid answer')}"
            for turn in report.run_notes.clarification_history
            for question in turn["questions"]
        ]
        self.assumptions = report.run_notes.assumptions
        self.source = (
            [{"label": report.source_name, "url": report.source_url}]
            if evidence_url(report.source_url)
            else []
        )

    @rx.var
    def status_label(self) -> str:
        return STATUS_LABELS.get(self.status, self.status)

    @rx.event(background=True)
    async def load_workspace(self):
        async with self:
            if self.busy or self.access_required:
                return
            try:
                UUID(self.workspace_key)
            except ValueError:
                self.workspace_key = str(uuid4())
                self.selected_run = ""
            workspace = self._workspace_or_error()
            self.initialized = True
            if workspace is None:
                return
            self.busy = True
            self.phase = "Loading workspace"
            selected = self.selected_run
        try:
            history = await asyncio.to_thread(workspace.history)
            async with self:
                self._set_history(history)
            if selected:
                view = await asyncio.to_thread(workspace.open, UUID(selected))
                async with self:
                    self._apply(view)
        except Exception as exc:
            async with self:
                self.error = error_message(exc)
        finally:
            async with self:
                self.busy = False

    def _workspace_or_error(self) -> Workspace | None:
        try:
            return self._workspace()
        except (RunUnavailable, ValidationError, ValueError) as exc:
            self.error = error_message(exc)
            return None

    def _set_history(self, rows: list[dict[str, str]]) -> None:
        self.history = [
            {**row, "status": STATUS_LABELS.get(row["status"], row["status"])} for row in rows
        ]

    async def _perform(self, workspace: Workspace, operation: Callable[[Progress], RunView]):
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def run() -> RunView:
            try:
                return operation(lambda phase: loop.call_soon_threadsafe(queue.put_nowait, phase))
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        task = asyncio.create_task(asyncio.to_thread(run))
        try:
            while (phase := await queue.get()) is not None:
                async with self:
                    self.phase = phase
            view = await task
            async with self:
                self._apply(view)
            history = await asyncio.to_thread(workspace.history)
            async with self:
                self._set_history(history)
        except Exception as exc:
            async with self:
                self.error = error_message(exc)
        finally:
            async with self:
                self.busy = False

    @rx.event(background=True)
    async def start(self, form: dict[str, str]):
        async with self:
            if self.busy or not self.initialized:
                return
            self.error = ""
            workspace = self._workspace_or_error()
            if workspace is None:
                return
            try:
                request = HiringRequest.model_validate(form)
            except ValidationError:
                self.error = "Check the request fields. Each field allows up to 250 characters."
                return
            if not (request.role or request.location):
                self.error = "Enter a role or location to start a scout."
                return
            thread_id = uuid4()
            self.selected_run = str(thread_id)
            self._clear_view()
            self.busy = True
            self.phase = "Assessing your request"
        await self._perform(
            workspace, lambda progress: workspace.start(thread_id, request, progress)
        )

    @rx.event(background=True)
    async def open_run(self, run_id: str):
        async with self:
            if self.busy:
                return
            self.error = ""
            workspace = self._workspace_or_error()
            if workspace is None:
                return
            try:
                thread_id = UUID(run_id)
            except ValueError:
                self.error = "This run ID is invalid."
                return
            self.selected_run = str(thread_id)
            self._clear_view()
            self.busy = True
            self.phase = "Loading run"
        await self._perform(workspace, lambda _progress: workspace.open(thread_id))

    @rx.event(background=True)
    async def answer(self, run_id: str, interrupt_id: str, form: dict[str, str]):
        async with self:
            if self.busy or not self._interrupt_id:
                return
            if run_id != self.selected_run or interrupt_id != self._interrupt_id:
                self.error = "These questions have changed. Reopen the run to continue."
                return
            self.error = ""
            workspace = self._workspace_or_error()
            if workspace is None:
                return
            thread_id = UUID(run_id)
            self.busy = True
            self.phase = "Applying your answers"
        await self._perform(
            workspace, lambda progress: workspace.resume(thread_id, interrupt_id, form, progress)
        )

    @rx.var
    def question_set(self) -> str:
        return self._interrupt_id

    @rx.event
    def download_json(self):
        if not self.access_required and self._report_json:
            return rx.download(
                data=self._report_json, filename="brief.json", mime_type="application/json"
            )

    @rx.event
    def download_markdown(self):
        if not self.access_required and self._report_markdown:
            return rx.download(
                data=self._report_markdown, filename="brief.md", mime_type="text/markdown"
            )
