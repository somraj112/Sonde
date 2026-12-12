"""Run one step of the workflow for the CLI or the web workspace."""

from collections.abc import Callable
from typing import Any
from uuid import UUID

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from sonde.agent.analysis import AnalysisWorkflow
from sonde.agent.graph import build_graph
from sonde.agent.persistence import RunStore
from sonde.agent.search import SearchWorkflow
from sonde.agent.state import HiringRequest
from sonde.config import Settings
from sonde.services.adzuna import AdzunaClient
from sonde.services.groq import GroqClarifier
from sonde.services.groq_analysis import GroqMarketExtractor
from sonde.services.groq_search import GroqSearchController

Progress = Callable[[str], None]
STAGES = {
    "intake": "Assessing your request",
    "assess": "Preparing the search",
    "clarify": "Assessing your answers",
    "plan_search": "Searching job postings",
    "broaden_search": "Searching a wider date range",
    "analyse_postings": "Calculating market metrics",
    "aggregate_market": "Writing the brief",
}


def create_graph(settings: Settings, mode: str, store: RunStore | None) -> CompiledStateGraph:
    search = (
        SearchWorkflow(
            GroqSearchController(settings),
            AdzunaClient(settings),
            max_rounds=settings.sonde_adzuna_calls_per_run,
        )
        if mode in ("search", "report")
        else None
    )
    return build_graph(
        clarifier=GroqClarifier(settings) if mode != "intake" else None,
        search=search,
        analysis=AnalysisWorkflow(GroqMarketExtractor(settings)) if mode == "report" else None,
        checkpointer=store.checkpointer if store else None,
    )


class RunUnavailable(ValueError):
    """A run cannot be opened or advanced in its current state."""


class ScoutRun:
    """The caller owns the connection and holds the run lock for mutations."""

    def __init__(self, graph: CompiledStateGraph, thread_id: UUID, store: RunStore | None) -> None:
        self.graph = graph
        self.thread_id = thread_id
        self.store = store
        self.config = {"configurable": {"thread_id": str(thread_id)}}

    def saved(self) -> dict[str, Any]:
        snapshot = self.graph.get_state(self.config)
        if not snapshot.values or (snapshot.next and not snapshot.interrupts):
            raise RunUnavailable("This run has no saved clarification or terminal result.")
        result = dict(snapshot.values)
        if snapshot.interrupts:
            result["__interrupt__"] = snapshot.interrupts
        return result

    def start(
        self,
        request: HiringRequest,
        mode: str,
        *,
        workspace_id: UUID | None = None,
        progress: Progress | None = None,
    ) -> dict[str, Any]:
        if self.store:
            self.store.start(self.thread_id, mode, request.to_data(), workspace_id=workspace_id)
        return self._advance({"request": request.to_data()}, progress)

    def resume(
        self, interrupt_id: str, answers: dict[str, str], progress: Progress | None = None
    ) -> dict[str, Any]:
        interrupts = self.saved().get("__interrupt__", ())
        if not interrupts or interrupts[0].id != interrupt_id:
            raise RunUnavailable("These questions have changed. Reopen the run to continue.")
        return self._advance(Command(resume=answers), progress)

    def archive(self, result: dict[str, Any]) -> None:
        if not self.store:
            return
        if result.get("__interrupt__"):
            self.store.pause(self.thread_id, result["request"])
        else:
            self.store.complete(self.thread_id, result)

    def _advance(self, value: dict | Command, progress: Progress | None) -> dict[str, Any]:
        if progress is None:
            result = self.graph.invoke(value, config=self.config, durability="sync")
        else:
            for update in self.graph.stream(
                value, config=self.config, stream_mode="updates", durability="sync"
            ):
                for node, output in update.items():
                    if node == "fetch_postings" and output.get("status") in (
                        "retrieval_complete",
                        "retrieval_partial",
                    ):
                        progress("Analysing posting evidence")
                    elif node in STAGES and output.get("status") != "awaiting_clarification":
                        progress(STAGES[node])
            result = self.saved()
        self.archive(result)
        return result
