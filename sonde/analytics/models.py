"""Contracts for grounded model extraction and deterministic market statistics."""

from typing import Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Confidence = Literal["High", "Medium", "Low"]
OutlookLabel = Literal["Favourable", "Competitive", "Hard to fill"]


class AnalysisUnavailable(RuntimeError):
    """Sanitized provider failure; stop prevents further calls after quota/auth errors."""

    def __init__(self, message: str, *, stop: bool = False) -> None:
        super().__init__(message)
        self.stop = stop


class PostingExtractionData(TypedDict):
    id: str
    skills: list[str]
    salary_quote: str | None


class PostingExtraction(BaseModel):
    """Exact skill names and optional exact pay text; no model-computed statistics."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    id: str = Field(min_length=1)
    skills: list[str] = Field(max_length=12)
    salary_quote: str | None = Field(max_length=300)

    @field_validator("skills")
    @classmethod
    def validate_skills(cls, values: list[str]) -> list[str]:
        if any(not value.strip() or len(value) > 100 for value in values):
            raise ValueError("Invalid skill name")
        return [" ".join(value.split()) for value in values]


class BatchExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    records: list[PostingExtraction] = Field(max_length=12)

    @field_validator("records")
    @classmethod
    def unique_ids(cls, records: list[PostingExtraction]) -> list[PostingExtraction]:
        if len({row.id for row in records}) != len(records):
            raise ValueError("Duplicate posting IDs")
        return records


class BatchAuditData(TypedDict):
    batch: int
    requested: int
    analysed: int
    rejected_mentions: int
    error: str | None


class Frequency(BaseModel):
    name: str
    posting_count: int = Field(ge=1)
    posting_ids: list[str]

    @model_validator(mode="after")
    def count_matches_evidence(self):
        if (
            len(set(self.posting_ids)) != self.posting_count
            or len(self.posting_ids) != self.posting_count
        ):
            raise ValueError("Frequency must count distinct posting IDs")
        return self


class DemandMetrics(BaseModel):
    unique_postings: int = Field(ge=0)
    dated_postings: int = Field(ge=0)
    recent_14_days: int = Field(ge=0)
    recent_posting_ids: list[str]
    named_employer_postings: int = Field(ge=0)
    distinct_employers: int = Field(ge=0)
    top_employers: list[Frequency]
    top_titles: list[Frequency]
    first_query_provider_total: int | None


class SalaryPoint(BaseModel):
    posting_id: str
    annualized_midpoint: float = Field(gt=0)
    source_period: str
    basis: Literal["explicit_text", "provider_bounds"]


class SalaryMetrics(BaseModel):
    currency: str
    period: Literal["annualized"] = "annualized"
    disclosed_postings: int = Field(ge=0)
    disclosure_percent: float | None
    predicted_postings: int = Field(ge=0)
    comparable_postings: int = Field(ge=0)
    comparable_posting_ids: list[str]
    annualized_values: list[SalaryPoint]
    disclosed_posting_ids: list[str]
    median: float | None
    p25: float | None
    p75: float | None


class SkillsMetrics(BaseModel):
    analysed_postings: int = Field(ge=0)
    postings_with_skills: int = Field(ge=0)
    top_skills: list[Frequency]


class MarketMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")
    demand: DemandMetrics
    compensation: SalaryMetrics
    skills: SkillsMetrics
