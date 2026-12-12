"""Server-side operations for a browser's private set of scout runs."""

from dataclasses import dataclass, field
from uuid import UUID

from sonde.agent.persistence import RunStore, open_store
from sonde.agent.runs import Progress, RunUnavailable, ScoutRun, create_graph
from sonde.agent.state import HiringRequest, QuestionData
from sonde.analytics.brief import MarketBrief
from sonde.config import Settings


@dataclass
class RunView:
    status: str
    request: HiringRequest
    questions: list[QuestionData] = field(default_factory=list)
    interrupt_id: str = ""
    round_number: int = 0
    notes: list[str] = field(default_factory=list)
    report: MarketBrief | None = None
    markdown: str = ""


def run_view(result: dict) -> RunView:
    view = RunView(
        status=result["status"],
        request=HiringRequest.model_validate(result["request"]),
        notes=result.get("run_notes", []),
    )
    if result.get("__interrupt__"):
        pending = result["__interrupt__"][0]
        view.interrupt_id = pending.id
        view.questions = pending.value["questions"]
        view.round_number = pending.value["round"]
    if result.get("report") is not None:
        view.report = MarketBrief.model_validate(result["report"])
        view.markdown = result["report_markdown"]
    return view


class Workspace:
    def __init__(self, settings: Settings, workspace_id: UUID) -> None:
        url = settings.checkpoint_url
        if url is None:
            raise RunUnavailable("Configure a direct PostgreSQL connection to use the workspace.")
        self.database_url = url
        self.settings = settings
        self.workspace_id = workspace_id

    def _run(self, thread_id: UUID, store: RunStore) -> ScoutRun:
        return ScoutRun(create_graph(self.settings, "report", store), thread_id, store)

    def _reserve_action(self, store: RunStore) -> None:
        if self.settings.protected_workspace and not store.reserve_demo_action(
            self.settings.sonde_demo_actions_per_day
        ):
            raise RunUnavailable(
                "The demo has reached today's live run limit. Try again after 00:00 UTC."
            )

    def start(self, thread_id: UUID, request: HiringRequest, progress: Progress) -> RunView:
        with (
            open_store(self.database_url.get_secret_value()) as store,
            store.lock_run(thread_id) as acquired,
        ):
            if not acquired or store.mode(thread_id):
                raise RunUnavailable("This run already exists. Reopen it from Run history.")
            workflow = self._run(thread_id, store)
            self._reserve_action(store)
            result = workflow.start(
                request, "report", workspace_id=self.workspace_id, progress=progress
            )
            return run_view(result)

    def resume(
        self, thread_id: UUID, interrupt_id: str, answers: dict[str, str], progress: Progress
    ) -> RunView:
        with (
            open_store(self.database_url.get_secret_value()) as store,
            store.lock_run(thread_id) as acquired,
        ):
            if store.workspace_run(thread_id, self.workspace_id) is None:
                raise RunUnavailable("This run could not be found in your workspace.")
            if not acquired:
                raise RunUnavailable("This run is already in progress. Reopen it to check status.")
            workflow = self._run(thread_id, store)
            current = workflow.saved()
            view = run_view(current)
            if not view.interrupt_id or view.interrupt_id != interrupt_id:
                raise RunUnavailable("These questions have changed. Reopen the run to continue.")
            fields = {question["field"] for question in view.questions}
            if any(not answers.get(field, "").strip() for field in fields):
                raise RunUnavailable("Answer each question to continue.")
            if any(len(answers[field].strip()) > 250 for field in fields):
                raise RunUnavailable("Keep each answer to 250 characters or fewer.")
            self._reserve_action(store)
            return run_view(
                workflow.resume(interrupt_id, {field: answers[field] for field in fields}, progress)
            )

    def open(self, thread_id: UUID) -> RunView:
        with (
            open_store(self.database_url.get_secret_value()) as store,
            store.lock_run(thread_id) as acquired,
        ):
            row = store.workspace_run(thread_id, self.workspace_id)
            if row is None:
                raise RunUnavailable("This run could not be found in your workspace.")
            request = HiringRequest.model_validate(row["request"])
            if not acquired:
                return RunView(status="running", request=request)
            if row["completed_at"] is not None:
                saved = store.report(thread_id)
                if saved is not None:
                    return RunView(
                        status=row["status"],
                        request=request,
                        report=MarketBrief.model_validate(saved["report"]),
                        markdown=saved["report_markdown"],
                    )

            workflow = self._run(thread_id, store)
            try:
                result = workflow.saved()
            except RunUnavailable:
                return RunView(status="interrupted", request=request)
            workflow.archive(result)
            return run_view(result)

    def history(self) -> list[dict[str, str]]:
        with open_store(self.database_url.get_secret_value()) as store:
            rows = store.history(self.workspace_id)
        return [
            {
                "id": str(row["thread_id"]),
                "role": row["request"]["role"] or "Role to confirm",
                "location": row["request"]["location"] or "Location to confirm",
                "date": row["started_at"].strftime("%d %b %Y"),
                "status": row["status"] or "Started",
            }
            for row in rows
        ]
