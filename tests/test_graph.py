"""Exercise real LangGraph interrupts and checkpoints without external services."""

import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import ValidationError

from sonde.agent.graph import MAX_CLARIFICATION_ROUNDS, build_graph
from sonde.agent.state import HiringRequest, RequestAssessment


def request(**kwargs):
    return HiringRequest(**kwargs).to_data()


def config(thread_id: str = "test-thread") -> dict:
    return {"configurable": {"thread_id": thread_id}}


def test_clear_request_goes_directly_to_search_readiness():
    graph = build_graph()
    result = graph.invoke(
        {"request": request(role="Data Analyst", location="Bangalore")}, config=config()
    )
    assert not result.get("__interrupt__")
    assert result["status"] == "ready_for_search"
    assert result["clarification_rounds"] == 0
    assert result["clarification_history"] == []


def test_ambiguous_request_pauses_and_resumes_same_thread():
    graph = build_graph()
    cfg = config()
    result = graph.invoke({"request": request(role="Engineer", location="Texas")}, config=cfg)
    interrupts = result["__interrupt__"]
    assert len(interrupts) == 1
    assert result["status"] == "awaiting_clarification"
    assert {q["field"] for q in interrupts[0].value["questions"]} == {"role", "location"}
    assert graph.get_state(cfg).next == ("clarify",)
    assert graph.get_state(cfg).values["clarification_rounds"] == 0

    answers = {"role": "Software Engineer", "location": "Austin, Texas"}
    result = graph.invoke(Command(resume=answers), config=cfg)
    assert not result.get("__interrupt__")
    assert result["status"] == "ready_for_search"
    assert result["request"]["role"] == "Software Engineer"
    assert result["request"]["location"] == "Austin, Texas"
    assert result["clarification_history"][0]["answers"] == answers
    assert result["clarification_rounds"] == 1


def test_checkpoint_can_resume_with_recompiled_graph():
    saver = InMemorySaver()
    cfg = config()
    build_graph(checkpointer=saver).invoke(
        {"request": request(role="Engineer", location="Bangalore")}, config=cfg
    )
    resumed = build_graph(checkpointer=saver).invoke(
        Command(resume={"role": "Civil Engineer"}), config=cfg
    )
    assert resumed["request"]["location"] == "Bangalore"
    assert resumed["status"] == "ready_for_search"


def test_partial_answer_can_trigger_another_pause():
    graph = build_graph()
    cfg = config()
    graph.invoke({"request": request(role="Engineer", location="Texas")}, config=cfg)
    result = graph.invoke(Command(resume={"role": "Mechanical Engineer"}), config=cfg)
    assert result["status"] == "awaiting_clarification"
    assert [q["field"] for q in result["__interrupt__"][0].value["questions"]] == ["location"]
    result = graph.invoke(Command(resume={"location": "Entire state of Texas"}), config=cfg)
    assert result["status"] == "ready_for_search"
    assert result["clarification_rounds"] == 2


def test_vague_answers_stop_after_bounded_rounds():
    graph = build_graph()
    cfg = config()
    result = graph.invoke({"request": request()}, config=cfg)
    for _ in range(MAX_CLARIFICATION_ROUNDS):
        assert result.get("__interrupt__")
        result = graph.invoke(
            Command(resume={"role": "not sure", "location": "anywhere"}), config=cfg
        )
    assert result["status"] == "needs_input"
    assert not result.get("__interrupt__")
    assert graph.get_state(cfg).next == ()
    assert len(result["clarification_history"]) == MAX_CLARIFICATION_ROUNDS


@pytest.mark.parametrize("bad_answer", ["not a mapping", {"role": 12}, {"role": "x" * 251}])
def test_malformed_answers_repause_instead_of_crashing(bad_answer):
    graph = build_graph()
    cfg = config()
    graph.invoke({"request": request(role="Engineer", location="Bangalore")}, config=cfg)
    result = graph.invoke(Command(resume=bad_answer), config=cfg)
    assert result["status"] == "awaiting_clarification"
    assert result["request"]["role"] == "Engineer"
    assert result["clarification_history"][0]["issues"]


def test_unrequested_fields_cannot_overwrite_request():
    graph = build_graph()
    cfg = config()
    graph.invoke({"request": request(role="Engineer", location="Bangalore")}, config=cfg)
    result = graph.invoke(
        Command(resume={"role": "Civil Engineer", "location": "Other", "status": "done"}),
        config=cfg,
    )
    assert result["status"] == "ready_for_search"
    assert result["request"]["location"] == "Bangalore"
    assert result["clarification_history"][0]["answers"] == {"role": "Civil Engineer"}


def test_threads_do_not_leak_state():
    graph = build_graph()
    a, b = config("a"), config("b")
    graph.invoke({"request": request(role="Engineer", location="Texas")}, config=a)
    clear = graph.invoke({"request": request(role="Data Analyst", location="Delhi")}, config=b)
    assert clear["status"] == "ready_for_search"
    assert graph.get_state(a).next == ("clarify",)
    assert graph.get_state(a).values["request"]["location"] == "Texas"


def test_injected_assessor_can_clear_a_specific_request():
    class ClearAssessor:
        def assess(self, request: HiringRequest) -> RequestAssessment:
            return RequestAssessment(questions=[])

    graph = build_graph(clarifier=ClearAssessor())
    result = graph.invoke(
        {"request": request(role="Civil Engineer", location="Entire state of Texas")},
        config=config(),
    )
    assert result["status"] == "ready_for_search"


def test_missing_required_details_cannot_be_skipped_by_assessor():
    class ClearAssessor:
        def assess(self, request: HiringRequest) -> RequestAssessment:
            return RequestAssessment(questions=[])

    graph = build_graph(clarifier=ClearAssessor())
    cfg = config()
    result = graph.invoke({"request": request()}, config=cfg)
    assert result["status"] == "awaiting_clarification"
    assert {q["field"] for q in result["questions"]} == {"role", "location"}
    # A checkpoint contains plain JSON-safe data, not custom serialized classes.
    json.dumps(graph.get_state(cfg).values)


def test_assessment_rejects_duplicate_question_fields():
    with pytest.raises(ValidationError):
        RequestAssessment.model_validate(
            {
                "questions": [
                    {"field": "role", "prompt": "Which job title?"},
                    {"field": "role", "prompt": "Which specialization?"},
                ]
            }
        )
