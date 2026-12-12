"""Intake/clarification subworkflow. Retrieval and reporting follow in later milestones."""

from collections.abc import Mapping
from typing import Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt
from pydantic import ValidationError

from sonde.agent.clarification import (
    AssessmentUnavailable,
    RequestClarifier,
    RuleBasedClarifier,
    required_questions,
)
from sonde.agent.state import (
    ClarificationTurn,
    HiringRequest,
    RequestAssessment,
    ScoutInput,
    ScoutState,
)

MAX_CLARIFICATION_ROUNDS = 3


def intake(state: ScoutState) -> ScoutState:
    """Validate the request and initialize the per-run channels."""
    return {
        "request": HiringRequest.model_validate(state["request"]).to_data(),
        "status": "intake",
        "questions": [],
        "clarification_rounds": 0,
        "clarification_history": [],
        "run_notes": [],
    }


def clarify(state: ScoutState) -> ScoutState:
    """Pause with JSON-serializable questions; record answers only after resumption.

    LangGraph re-enters this node when resuming. Never put API calls, writes or other
    non-idempotent side effects before interrupt().
    """
    round_number = state["clarification_rounds"] + 1
    questions = state["questions"]
    raw_answers = interrupt(
        {
            "kind": "clarification",
            "round": round_number,
            "request": state["request"],
            "questions": questions,
        }
    )
    request = HiringRequest.model_validate(state["request"])
    accepted: dict[str, str] = {}
    issues: list[str] = []
    if not isinstance(raw_answers, Mapping):
        issues.append("Expected answers keyed by the requested fields.")
        raw_answers = {}

    allowed = {question["field"] for question in questions}
    if any(key not in allowed for key in raw_answers):
        issues.append("Unrequested response fields were ignored.")
    for question in questions:
        field = question["field"]
        answer = raw_answers.get(field)
        if not isinstance(answer, str) or not answer.strip():
            issues.append(f"No valid answer supplied for {field}.")
            continue
        answer = " ".join(answer.split())
        try:
            request = HiringRequest.model_validate({**request.model_dump(), field: answer})
        except ValidationError:
            issues.append(f"Invalid answer for {field} (must fit the request schema).")
        else:
            accepted[field] = answer

    turn: ClarificationTurn = {
        "round": round_number,
        "questions": questions,
        "answers": accepted,
        "issues": issues,
    }
    return {
        "request": request.to_data(),
        "clarification_rounds": round_number,
        "clarification_history": [*state["clarification_history"], turn],
        "run_notes": [*state["run_notes"], *issues],
    }


def route_request(
    state: ScoutState,
) -> Literal["clarify", "ready", "needs_input", "assessment_failed"]:
    if state["status"] in ("needs_input", "assessment_failed"):
        return state["status"]
    return "clarify" if state["questions"] else "ready"


def build_graph(
    clarifier: RequestClarifier | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """Compile the graph with injectable assessment and persistence dependencies."""
    assessor = clarifier if clarifier is not None else RuleBasedClarifier()

    def assess(state: ScoutState) -> ScoutState:
        request = HiringRequest.model_validate(state["request"])
        try:
            result = RequestAssessment.model_validate(assessor.assess(request))
        except AssessmentUnavailable as exc:
            return {
                "questions": [],
                "status": "assessment_failed",
                "run_notes": [*state["run_notes"], str(exc), "Search has not started."],
            }
        # Enforce known ambiguity and missing-detail guards regardless of assessor.
        by_field = {question.field: question for question in result.questions}
        required = [by_field.get(q.field, q) for q in required_questions(request)]
        required_fields = {question.field for question in required}
        questions = [
            question.to_data()
            for question in (
                required + [q for q in result.questions if q.field not in required_fields]
            )[:3]
        ]
        if not questions:
            return {"questions": [], "status": "ready_for_search"}
        if state["clarification_rounds"] >= MAX_CLARIFICATION_ROUNDS:
            return {
                "questions": questions,
                "status": "needs_input",
                "run_notes": [
                    *state["run_notes"],
                    "Clarification limit reached; search has not started.",
                ],
            }
        return {"questions": questions, "status": "awaiting_clarification"}

    graph = StateGraph(ScoutState, input_schema=ScoutInput)
    graph.add_node("intake", intake)
    graph.add_node("assess", assess)
    graph.add_node("clarify", clarify)
    graph.add_edge(START, "intake")
    graph.add_edge("intake", "assess")
    graph.add_conditional_edges(
        "assess",
        route_request,
        {"clarify": "clarify", "ready": END, "needs_input": END, "assessment_failed": END},
    )
    graph.add_edge("clarify", "assess")
    return graph.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver())
