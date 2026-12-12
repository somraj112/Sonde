"""Validated search contracts and JSON-safe evidence shared by graph and providers."""

import re
from typing import Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, field_validator

CountryCode = Literal[
    "gb",
    "us",
    "at",
    "au",
    "be",
    "br",
    "ca",
    "ch",
    "de",
    "es",
    "fr",
    "in",
    "it",
    "mx",
    "nl",
    "nz",
    "pl",
    "sg",
    "za",
]
Scope = Literal["local", "region", "country"]

# Supported countries and their local currencies, per the Adzuna search API.
COUNTRIES: dict[str, tuple[str, str]] = {
    "gb": ("UK", "GBP"),
    "us": ("US", "USD"),
    "at": ("Austria", "EUR"),
    "au": ("Australia", "AUD"),
    "be": ("Belgium", "EUR"),
    "br": ("Brazil", "BRL"),
    "ca": ("Canada", "CAD"),
    "ch": ("Switzerland", "CHF"),
    "de": ("Germany", "EUR"),
    "es": ("Spain", "EUR"),
    "fr": ("France", "EUR"),
    "in": ("India", "INR"),
    "it": ("Italy", "EUR"),
    "mx": ("Mexico", "MXN"),
    "nl": ("Netherlands", "EUR"),
    "nz": ("New Zealand", "NZD"),
    "pl": ("Poland", "PLN"),
    "sg": ("Singapore", "SGD"),
    "za": ("South Africa", "ZAR"),
}

MAX_SEARCH_ROUNDS = 3
SEARCH_WINDOWS = (30, 60, 90)
PAGE_SIZE = 50
TARGET_POSTINGS = 25


class SearchUnavailable(RuntimeError):
    """A user-facing search failure. Messages must exclude private provider details."""


class SearchPlanDraft(BaseModel):
    """Model proposal: resolve the country and suggest closely related job titles."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    country: CountryCode | None
    title_variants: list[str] = Field(max_length=3)

    @field_validator("title_variants")
    @classmethod
    def validate_titles(cls, values: list[str]) -> list[str]:
        if any(not value.strip() or len(value) > 250 for value in values):
            raise ValueError("Invalid title variant")
        return [" ".join(value.split()) for value in values]


class SearchPlanData(TypedDict):
    country: CountryCode
    where: str
    scope: Scope
    title_variants: list[str]
    target_postings: int
    results_per_page: int
    max_days_old: int


class SearchPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    country: CountryCode
    where: str = Field(max_length=250)
    scope: Scope
    title_variants: list[str] = Field(min_length=1, max_length=4)
    target_postings: int = Field(default=TARGET_POSTINGS, ge=1, le=150)
    results_per_page: int = Field(default=PAGE_SIZE, ge=1, le=PAGE_SIZE)
    max_days_old: int = Field(default=SEARCH_WINDOWS[0], ge=1, le=90)


class SearchToolArgs(BaseModel):
    """Arguments actually selected by the model's function call."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    title: str = Field(min_length=1, max_length=250, description="One exact planned title variant")
    page: int = Field(ge=1, le=3, description="Page number, normally 1 for a new query")


class SearchQueryData(TypedDict):
    country: CountryCode
    where: str
    scope: Scope
    title: str
    page: int
    max_days_old: int
    results_per_page: int


class SearchQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    country: CountryCode
    where: str = Field(max_length=250)
    scope: Scope
    title: str = Field(min_length=1, max_length=250)
    page: int = Field(ge=1, le=3)
    max_days_old: int = Field(ge=1, le=90)
    results_per_page: int = Field(ge=1, le=PAGE_SIZE)


class JobPostingData(TypedDict):
    id: str
    title: str
    company: str | None
    location: str | None
    location_area: list[str]
    description: str
    source_url: str
    created: str | None
    salary_min: float | None
    salary_max: float | None
    salary_is_predicted: bool | None
    salary_period: str | None
    currency: str
    contract_type: str | None
    contract_time: str | None
    source: Literal["Adzuna"]


class JobPosting(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    company: str | None = None
    location: str | None = None
    location_area: list[str] = Field(default_factory=list)
    description: str = ""
    source_url: str = Field(min_length=1)
    created: str | None = None
    salary_min: FiniteFloat | None = Field(default=None, gt=0)
    salary_max: FiniteFloat | None = Field(default=None, gt=0)
    salary_is_predicted: bool | None = None
    salary_period: str | None = None
    currency: str
    contract_type: str | None = None
    contract_time: str | None = None
    source: Literal["Adzuna"] = "Adzuna"


class SearchPage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider_total: int | None = Field(default=None, ge=0)
    raw_count: int = Field(ge=0)
    malformed_count: int = Field(ge=0)
    postings: list[JobPosting]


class SearchAttemptData(TypedDict):
    round: int
    query: SearchQueryData
    provider_total: int | None
    raw_count: int
    malformed_count: int
    irrelevant_count: int
    duplicate_count: int
    added_count: int
    error: str | None


def title_tokens(value: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", value.casefold()))
