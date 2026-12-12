"""Validated client-readable market brief, grounded in computed sample statistics."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from sonde.agent.search_models import SearchAttemptData, SearchPlanData
from sonde.agent.state import ClarificationTurn, HiringRequest
from sonde.analytics.metrics import confidence
from sonde.analytics.models import BatchAuditData, Confidence, MarketMetrics, OutlookLabel

SOURCE_NAME = "The Adzuna API"
SOURCE_URL = "https://www.adzuna.co.uk/"

ASSUMPTIONS = [
    "This is a non-random sample of deduplicated ads, not a census of open jobs or vacancies.",
    "Provider totals describe individual overlapping queries; they are not summed as demand.",
    "Role relevance is lexical; location is provider-filtered and snippets may be truncated.",
    "Skill counts use explicit LLM-extracted mentions checked against source text and merged "
    "by aliases; omissions are possible.",
    "Pay disclosure counts explicit numeric compensation or provider bounds marked not predicted. "
    "Predicted/unknown pay alone is not disclosed pay.",
    "Only comparable explicit-period local-currency amounts enter salary statistics; "
    "range midpoints are annualized. No FX conversion or invented pay periods.",
    "Rate conversion assumes 2,080 hours, 260 work days, 52 weeks or 12 months per year; "
    "part-time postings are excluded from comparable pay.",
    "Confidence tags describe strength of observed sample evidence, not population estimates. "
    "High: >=25 supporting ads and >=70% coverage; Medium: >=10 and >=35%; Low otherwise.",
    "Hiring outlook is a directional demand-pressure heuristic; candidate supply, "
    "time-to-fill and actual application competition are not measured.",
]


class EvidenceReference(BaseModel):
    posting_id: str
    url: str


class Insight(BaseModel):
    dimension: Literal["Demand", "Compensation", "Skills"]
    finding: str
    confidence: Confidence
    supporting_postings: int = Field(ge=0)
    evidence_ids: list[str]


class SalaryBand(BaseModel):
    currency: str
    period: Literal["annualized"] = "annualized"
    low: float
    high: float
    supporting_postings: int
    confidence: Confidence


class Recommendations(BaseModel):
    suggested_title: str
    title_reason: str
    salary_band: SalaryBand | None
    salary_reason: str
    top_skills: list[str]
    skills_reason: str


class HiringOutlook(BaseModel):
    label: OutlookLabel
    reason: str
    confidence: Literal["Low"] = "Low"


class RunNotes(BaseModel):
    retrieval_status: Literal["retrieval_complete", "retrieval_partial"]
    postings_retrieved: int
    postings_analysed: int
    clarification_rounds: int
    clarification_history: list[ClarificationTurn]
    search_plan: SearchPlanData
    search_attempts: list[SearchAttemptData]
    analysis_batches: list[BatchAuditData]
    notes: list[str]
    assumptions: list[str]


class MarketBrief(BaseModel):
    """Canonical JSON schema. Markdown is rendered from exactly this validated object."""

    model_config = ConfigDict(extra="forbid")
    schema_version: Literal["1.0"] = "1.0"
    as_of: date
    request: HiringRequest
    summary: list[str] = Field(min_length=2, max_length=3)
    metrics: MarketMetrics
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    evidence: list[EvidenceReference]
    source_name: str = SOURCE_NAME
    source_url: str = SOURCE_URL

    @model_validator(mode="after")
    def verify_evidence_counts(self):
        ids = {ref.posting_id for ref in self.evidence}
        if len(ids) != len(self.evidence) or len(ids) != self.metrics.demand.unique_postings:
            raise ValueError("Evidence references must match the unique sample")
        for insight in self.insights:
            if (
                len(set(insight.evidence_ids)) != insight.supporting_postings
                or len(insight.evidence_ids) != insight.supporting_postings
                or not set(insight.evidence_ids) <= ids
            ):
                raise ValueError("Insight count does not match its supporting evidence")
        pay = self.metrics.compensation
        if len(pay.annualized_values) != pay.comparable_postings or {
            point.posting_id for point in pay.annualized_values
        } != set(pay.comparable_posting_ids):
            raise ValueError("Comparable pay sample does not match its posting IDs")
        if not set(pay.comparable_posting_ids) <= ids:
            raise ValueError("Comparable pay contains unknown posting IDs")
        return self


def _money(value: float | None, currency: str) -> str:
    return "not available" if value is None else f"{currency} {value:,.0f}"


def _outlook(metrics: MarketMetrics) -> HiringOutlook:
    """Constrained three-label heuristic; no inference about unobserved talent supply."""
    d = metrics.demand
    n = d.unique_postings
    if (
        n >= 40
        and d.distinct_employers >= 10
        and d.dated_postings >= 0.7 * n
        and d.recent_14_days >= 0.6 * d.dated_postings
    ):
        return HiringOutlook(
            label="Hard to fill",
            reason=(
                "High recent employer demand in the sample is a directional pressure signal; "
                "candidate scarcity and time-to-fill are unmeasured."
            ),
        )
    if (
        n >= 15
        and d.named_employer_postings >= 0.7 * n
        and d.distinct_employers <= 3
        and d.first_query_provider_total is not None
        and d.first_query_provider_total <= 25
    ):
        return HiringOutlook(
            label="Favourable",
            reason=(
                "Few named competing employers and a small initial provider count suggest "
                "lower observed demand pressure; talent availability is unknown."
            ),
        )
    if n < 10:
        return HiringOutlook(
            label="Competitive",
            reason=(
                "Neutral default: insufficient posting evidence to distinguish hiring pressure; "
                "candidate supply is unknown."
            ),
        )
    return HiringOutlook(
        label="Competitive",
        reason=(
            "Observed postings provide a demand signal but do not establish lower or "
            "extreme hiring pressure; candidate supply is unknown."
        ),
    )


def build_brief(
    *,
    request: HiringRequest,
    metrics: MarketMetrics,
    run_notes: RunNotes,
    evidence: list[EvidenceReference],
    as_of: date,
) -> MarketBrief:
    d, pay, skills = metrics.demand, metrics.compensation, metrics.skills
    n = d.unique_postings

    def coverage(count: int) -> float:
        return count / n if n else 0.0

    all_ids = sorted(ref.posting_id for ref in evidence)
    pay_conf = confidence(pay.comparable_postings, coverage(pay.comparable_postings))
    demand_conf = confidence(n, coverage(n))
    skill_leader = skills.top_skills[0] if skills.top_skills else None
    leader = d.top_employers[0] if d.top_employers else None
    skill_finding = (
        f"{skill_leader.name} led explicit skill mentions in {skill_leader.posting_count} "
        f"of {skills.analysed_postings} successfully analysed postings."
        if skill_leader
        else "No verified skills were extracted; this does not establish absence of demand."
    )
    salary_finding = (
        f"Annualized median midpoint: {_money(pay.median, pay.currency)}; middle 50%: "
        f"{_money(pay.p25, pay.currency)}–{_money(pay.p75, pay.currency)} "
        f"across {pay.comparable_postings} comparable postings."
        if pay.comparable_postings
        else "No comparable disclosed pay with a known period and matching currency; "
        "median and middle 50% are unavailable."
    )
    disclosure = f"{pay.disclosed_postings}/{n} sampled postings disclosed numeric pay" + (
        f" ({pay.disclosure_percent:g}%)." if pay.disclosure_percent is not None else "."
    )
    demand_text = (
        f"{n} relevant unique postings retrieved; {d.recent_14_days} of "
        f"{d.dated_postings} dated postings were published in the last 14 days."
    )
    if d.first_query_provider_total is not None:
        demand_text += (
            f" The initial query's provider count was {d.first_query_provider_total} "
            "(not verified market-wide vacancies)."
        )
    insights = [
        Insight(
            dimension="Demand",
            finding=demand_text,
            confidence=demand_conf,
            supporting_postings=n,
            evidence_ids=all_ids,
        ),
        Insight(
            dimension="Demand",
            finding=(
                f"{leader.name} had {leader.posting_count} sampled postings, the highest "
                f"named employer count; {d.distinct_employers} distinct employers were observed."
                if leader
                else "No named hiring employers were available."
            ),
            confidence=confidence(
                leader.posting_count if leader else 0, coverage(d.named_employer_postings)
            ),
            supporting_postings=leader.posting_count if leader else 0,
            evidence_ids=leader.posting_ids if leader else [],
        ),
        Insight(
            dimension="Compensation",
            finding=disclosure,
            confidence=confidence(pay.disclosed_postings, coverage(pay.disclosed_postings)),
            supporting_postings=pay.disclosed_postings,
            evidence_ids=pay.disclosed_posting_ids,
        ),
        Insight(
            dimension="Compensation",
            finding=salary_finding,
            confidence=pay_conf,
            supporting_postings=pay.comparable_postings,
            evidence_ids=pay.comparable_posting_ids,
        ),
        Insight(
            dimension="Skills",
            finding=skill_finding,
            confidence=confidence(
                skill_leader.posting_count if skill_leader else 0,
                coverage(skills.analysed_postings),
            ),
            supporting_postings=skill_leader.posting_count if skill_leader else 0,
            evidence_ids=skill_leader.posting_ids if skill_leader else [],
        ),
    ]
    band = (
        SalaryBand(
            currency=pay.currency,
            low=pay.p25,
            high=pay.p75,
            supporting_postings=pay.comparable_postings,
            confidence=pay_conf,
        )
        if pay.comparable_postings >= 5 and pay.p25 is not None and pay.p75 is not None
        else None
    )
    top_skills = [item.name for item in skills.top_skills[:5] if item.posting_count >= 2]
    top_title = d.top_titles[0] if d.top_titles else None
    recommendations = Recommendations(
        suggested_title=request.role,
        title_reason=(
            f"Retain the clarified role; the most frequent title was {top_title.name} "
            f"({top_title.posting_count} postings)."
            if top_title
            else "Retain the clarified role; no title-frequency evidence was available."
        ),
        salary_band=band,
        salary_reason=(
            "Use the observed middle 50% as a starting band, not a guaranteed market rate."
            if band
            else "Insufficient comparable pay (five observations required); collect "
            "verified compensation before suggesting a band."
        ),
        top_skills=top_skills,
        skills_reason=(
            "Lead with verified skills mentioned in at least two analysed postings, "
            "subject to actual role requirements."
            if top_skills
            else "Insufficient repeated skill evidence; specify actual requirements instead."
        ),
    )
    outlook = _outlook(metrics)
    summary = [
        f"Sonde retrieved {n} deduplicated postings for {request.role} in {request.location}; "
        "this is observed demand, not a census.",
        (
            f"{skills.analysed_postings} postings were analysed for skills; "
            f"{pay.comparable_postings} contained comparable pay."
        ),
        f"Directional hiring outlook is {outlook.label.lower()}, based on observed demand "
        "rather than measured talent supply.",
    ]
    return MarketBrief(
        as_of=as_of,
        request=request,
        summary=summary,
        metrics=metrics,
        insights=insights,
        recommendations=recommendations,
        hiring_outlook=outlook,
        run_notes=run_notes,
        evidence=evidence,
    )


def _md(text: str) -> str:
    """Escape data that may contain Markdown markup, especially untrusted job titles."""
    return (
        str(text)
        .replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("\n", " ")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def render_markdown(brief: MarketBrief) -> str:
    d, pay, skills = brief.metrics.demand, brief.metrics.compensation, brief.metrics.skills
    rec, notes = brief.recommendations, brief.run_notes
    disclosure_percent = (
        f"{pay.disclosure_percent:g}%" if pay.disclosure_percent is not None else "n/a"
    )
    salary_band = "not available"
    if rec.salary_band:
        salary_band = (
            f"{_money(rec.salary_band.low, rec.salary_band.currency)} – "
            f"{_money(rec.salary_band.high, rec.salary_band.currency)} annualized"
        )
    failed_batches = sum(batch["error"] is not None for batch in notes.analysis_batches)
    lines = [
        "# Sonde — Talent Market Brief",
        "",
        f"**Role:** {_md(brief.request.role)}  ",
        f"**Location:** {_md(brief.request.location)}  ",
        f"**As of:** {brief.as_of.isoformat()} (UTC)",
        "",
        "## Summary",
        "",
        *[_md(line) for line in brief.summary],
        "",
        "## Evidence & insights",
        "",
    ]
    for insight in brief.insights:
        lines.extend(
            [
                f"- **{insight.dimension} · {insight.confidence} confidence "
                f"({insight.supporting_postings} supporting ads):** {_md(insight.finding)}",
                f"  Evidence IDs: {', '.join(_md(x) for x in insight.evidence_ids) or 'none'}",
            ]
        )
    lines.extend(
        [
            "",
            "## Top hiring employers",
            "",
            "| Employer | Postings |",
            "|---|---:|",
            *[f"| {_md(item.name)} | {item.posting_count} |" for item in d.top_employers],
        ]
    )
    if not d.top_employers:
        lines.append("| Not available | 0 |")
    lines.extend(
        [
            "",
            "## Compensation",
            "",
            f"- Disclosed numeric pay: {pay.disclosed_postings}/{d.unique_postings} "
            f"({disclosure_percent})",
            f"- Provider-predicted pay: {pay.predicted_postings} ads (not disclosed by itself)",
            f"- Comparable annualized sample: {pay.comparable_postings}",
            f"- Median: {_money(pay.median, pay.currency)}",
            f"- Middle 50%: {_money(pay.p25, pay.currency)} – {_money(pay.p75, pay.currency)}",
            "",
            "## Most requested skills",
            "",
            f"Analysed {skills.analysed_postings}/{d.unique_postings} postings.",
            "The JSON brief includes per-skill, employer and salary evidence IDs.",
            "",
            "| Skill | Distinct postings |",
            "|---|---:|",
            *[f"| {_md(item.name)} | {item.posting_count} |" for item in skills.top_skills],
        ]
    )
    if not skills.top_skills:
        lines.append("| Not available | 0 |")
    lines.extend(
        [
            "",
            "## Recommendations",
            "",
            f"- **Title:** {_md(rec.suggested_title)} — {_md(rec.title_reason)}",
            f"- **Salary band:** {salary_band} — {_md(rec.salary_reason)}",
            f"- **Top skills:** {', '.join(_md(x) for x in rec.top_skills) or 'not available'} "
            f"— {_md(rec.skills_reason)}",
            "",
            "## Hiring outlook",
            "",
            f"**{brief.hiring_outlook.label}** (Low confidence) "
            f"— {_md(brief.hiring_outlook.reason)}",
            "",
            "## Run notes",
            "",
            f"- Retrieval status: {notes.retrieval_status}",
            f"- Retrieved {notes.postings_retrieved}; analysed {notes.postings_analysed}.",
            f"- Clarification rounds: {notes.clarification_rounds}",
        ]
    )
    for turn in notes.clarification_history:
        for question in turn["questions"]:
            lines.append(
                f"  - Round {turn['round']}: {_md(question['prompt'])} "
                f"— {_md(turn['answers'].get(question['field'], 'No accepted answer'))}"
            )
        for issue in turn["issues"]:
            lines.append(f"  - {_md(issue)}")
    lines.extend(
        [
            "",
            "| Search call | Title | Lookback | Retrieved | Unique added | Error |",
            "|---|---|---:|---:|---:|---|",
            *[
                f"| {a['round']} | {_md(a['query']['title'])} | "
                f"{a['query']['max_days_old']} days | {a['raw_count']} | "
                f"{a['added_count']} | {_md(a['error'] or '—')} |"
                for a in notes.search_attempts
            ],
            "",
            f"Analysis batches: {len(notes.analysis_batches)} ({failed_batches} incomplete).",
            "",
            *[f"- {_md(note)}" for note in notes.notes],
            "",
            "### Assumptions and limits",
            "",
            *[f"- {_md(note)}" for note in notes.assumptions],
            "",
            f"Source: [{brief.source_name}]({brief.source_url}).",
            "",
            "### Evidence references",
            "",
            *[f"- {_md(ref.posting_id)}: <{ref.url}>" for ref in brief.evidence],
        ]
    )
    return "\n".join(lines) + "\n"
