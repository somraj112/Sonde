"""Compute all reported statistics from distinct posting IDs, not LLM estimates."""

from collections import defaultdict
from datetime import UTC, date, datetime
from statistics import median

from sonde.agent.search_models import JobPostingData
from sonde.analytics.models import (
    Confidence,
    DemandMetrics,
    Frequency,
    MarketMetrics,
    PostingExtractionData,
    SalaryMetrics,
    SalaryPoint,
    SkillsMetrics,
)
from sonde.analytics.salary import observe_salary


def confidence(support: int, coverage: float) -> Confidence:
    """Confidence in the observed sample only, not a population-level inference."""
    if support >= 25 and coverage >= 0.7:
        return "High"
    if support >= 10 and coverage >= 0.35:
        return "Medium"
    return "Low"


def share(n: int, total: int) -> float | None:
    return round(100 * n / total, 1) if total else None


def _frequency(entries: list[tuple[str, str]], limit: int) -> list[Frequency]:
    groups: dict[str, set[str]] = defaultdict(set)
    labels: dict[str, str] = {}
    for name, posting_id in entries:
        normalized = " ".join(name.split())
        key = normalized.casefold()
        if not key:
            continue
        labels.setdefault(key, normalized)
        groups[key].add(posting_id)
    ordered = sorted(groups, key=lambda key: (-len(groups[key]), key))
    return [
        Frequency(name=labels[key], posting_count=len(groups[key]), posting_ids=sorted(groups[key]))
        for key in ordered[:limit]
    ]


def _date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
        return parsed.astimezone(UTC).date() if parsed.tzinfo else parsed.date()
    except ValueError:
        return None


def percentile(values: list[float], q: float) -> float | None:
    """Linear interpolation on sorted observed annualized midpoints (inclusive quantiles)."""
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    low = int(index)
    high = min(low + 1, len(ordered) - 1)
    return round(ordered[low] + (ordered[high] - ordered[low]) * (index - low), 2)


def aggregate(
    postings: list[JobPostingData],
    extractions: list[PostingExtractionData],
    *,
    currency: str,
    provider_total: int | None,
    as_of: date,
) -> MarketMetrics:
    """Pure aggregation; preserve individual evidence IDs and never sum provider query totals."""
    jobs = list({job["id"]: job for job in postings}.values())
    by_id = {row["id"]: row for row in extractions}
    dates = {
        job["id"]: d for job in jobs if (d := _date(job["created"])) is not None and d <= as_of
    }
    recent = sorted(job_id for job_id, d in dates.items() if (as_of - d).days <= 14)
    employers = [(job["company"], job["id"]) for job in jobs if job["company"]]
    employer_counts = _frequency(employers, len(employers))
    title_counts = _frequency([(job["title"], job["id"]) for job in jobs], 5)
    disclosed_ids, comparable_ids, midpoints = [], [], []
    salary_points = []
    skill_entries = []
    analysed = with_skills = 0
    for job in jobs:
        extraction = by_id.get(job["id"])
        if extraction is not None:
            analysed += 1
            if extraction["skills"]:
                with_skills += 1
            skill_entries.extend((skill, job["id"]) for skill in extraction["skills"])
        observation = observe_salary(
            job, extraction["salary_quote"] if extraction else None, currency
        )
        if observation.disclosed:
            disclosed_ids.append(job["id"])
        if observation.annual_midpoint is not None:
            comparable_ids.append(job["id"])
            midpoints.append(observation.annual_midpoint)
            assert observation.period and observation.basis
            salary_points.append(
                SalaryPoint(
                    posting_id=job["id"],
                    annualized_midpoint=observation.annual_midpoint,
                    source_period=observation.period,
                    basis=observation.basis,
                )
            )
    return MarketMetrics(
        demand=DemandMetrics(
            unique_postings=len(jobs),
            dated_postings=len(dates),
            recent_14_days=len(recent),
            recent_posting_ids=recent,
            named_employer_postings=len(employers),
            distinct_employers=len(employer_counts),
            top_employers=employer_counts[:5],
            top_titles=title_counts,
            first_query_provider_total=provider_total,
        ),
        compensation=SalaryMetrics(
            currency=currency,
            disclosed_postings=len(disclosed_ids),
            disclosure_percent=share(len(disclosed_ids), len(jobs)),
            predicted_postings=sum(job["salary_is_predicted"] is True for job in jobs),
            comparable_postings=len(midpoints),
            comparable_posting_ids=sorted(comparable_ids),
            annualized_values=salary_points,
            disclosed_posting_ids=sorted(disclosed_ids),
            median=round(median(midpoints), 2) if midpoints else None,
            p25=percentile(midpoints, 0.25),
            p75=percentile(midpoints, 0.75),
        ),
        skills=SkillsMetrics(
            analysed_postings=analysed,
            postings_with_skills=with_skills,
            top_skills=_frequency(skill_entries, 10),
        ),
    )
