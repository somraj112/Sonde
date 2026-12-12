"""Typed graph state and validated contracts for hiring requests and clarification."""

from typing import Literal, TypedDict, cast

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator

from sonde.agent.search_models import JobPostingData, SearchAttemptData, SearchPlanData
from sonde.analytics.models import BatchAuditData, PostingExtractionData

QuestionField = Literal["role", "location", "seniority", "work_mode", "currency"]
RunStatus = Literal[
    "intake",
    "awaiting_clarification",
    "ready_for_search",
    "needs_input",
    "assessment_failed",
    "search_planned",
    "retrieval_complete",
    "retrieval_partial",
    "retrieval_failed",
    "analysing",
    "report_complete",
    "report_partial",
]


class HiringRequestData(TypedDict):
    """JSON-safe request representation stored in graph checkpoints."""

    role: str
    location: str
    seniority: str | None
    work_mode: str | None
    currency: str | None


class QuestionData(TypedDict):
    """JSON-safe question representation."""

    field: QuestionField
    prompt: str


class HiringRequest(BaseModel):
    """Required search details may initially be blank so the agent can clarify them."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    role: str = Field(default="", max_length=250)
    location: str = Field(default="", max_length=250)
    seniority: str | None = Field(default=None, max_length=250)
    work_mode: str | None = Field(default=None, max_length=250)
    currency: str | None = Field(default=None, max_length=250)

    @field_validator("role", "location", mode="before")
    @classmethod
    def normalize_required(cls, value: object) -> object:
        if value is None:
            return ""
        if isinstance(value, str):
            return " ".join(value.split())
        return value

    @field_validator("seniority", "work_mode", "currency", mode="before")
    @classmethod
    def normalize_optional(cls, value: object) -> object:
        if isinstance(value, str):
            return " ".join(value.split()) or None
        return value

    def to_data(self) -> HiringRequestData:
        return cast(HiringRequestData, self.model_dump(mode="json"))


class ClarifyingQuestion(BaseModel):
    """A targeted question tied to exactly one field of the request."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    field: QuestionField
    prompt: str = Field(min_length=1, max_length=500)

    def to_data(self) -> QuestionData:
        return cast(QuestionData, self.model_dump(mode="json"))


class RequestAssessment(BaseModel):
    """An empty list means the request is clear; otherwise pause with 1–3 questions."""

    model_config = ConfigDict(extra="forbid")

    questions: list[ClarifyingQuestion] = Field(max_length=3)

    @field_validator("questions")
    @classmethod
    def unique_fields(cls, questions: list[ClarifyingQuestion]) -> list[ClarifyingQuestion]:
        if len({question.field for question in questions}) != len(questions):
            raise ValueError("Ask at most one question per field")
        return questions


class ClarificationTurn(TypedDict):
    """Audit record of an answered interrupt; never stores unrelated payload fields."""

    round: int
    questions: list[QuestionData]
    answers: dict[str, str]
    issues: list[str]


class ScoutInput(TypedDict):
    """Only a hiring request may be supplied when starting a new run."""

    request: HiringRequestData


class ScoutState(TypedDict, total=False):
    """Shared state channels persisted by LangGraph's checkpointer."""

    request: HiringRequestData
    status: RunStatus
    questions: list[QuestionData]
    clarification_rounds: int
    clarification_history: list[ClarificationTurn]
    run_notes: list[str]
    search_plan: SearchPlanData | None
    search_attempts: list[SearchAttemptData]
    search_retries: int
    postings: list[JobPostingData]
    retrieval_status: Literal["retrieval_complete", "retrieval_partial"] | None
    analysis_extractions: list[PostingExtractionData]
    analysis_batches: list[BatchAuditData]
    analysis_as_of: str
    market_metrics: dict[str, JsonValue] | None
    report: dict[str, JsonValue] | None
    report_markdown: str | None
