"""Search planning, bounded LangChain tool execution and evidence filtering."""

import re
from typing import Literal, Protocol, cast

from langchain_core.tools import BaseTool, tool
from pydantic import ValidationError

from sonde.agent.search_models import (
    COUNTRIES,
    MAX_SEARCH_ROUNDS,
    SEARCH_WINDOWS,
    CountryCode,
    JobPostingData,
    SearchAttemptData,
    SearchPage,
    SearchPlan,
    SearchPlanData,
    SearchPlanDraft,
    SearchQuery,
    SearchQueryData,
    SearchToolArgs,
    SearchUnavailable,
    title_tokens,
)
from sonde.agent.state import HiringRequest, ScoutState

# Country hints are deliberately limited; the model resolves other locations.
_COUNTRY_NAMES = {
    **{name.casefold(): code for code, (name, _) in COUNTRIES.items()},
    "united states": "us",
    "united states of america": "us",
    "usa": "us",
    "united kingdom": "gb",
    "great britain": "gb",
}
_LOCATION_HINTS = {"bangalore": "in", "bengaluru": "in", "texas": "us", "england": "gb"}
_KNOWN_REGIONS = {"england", "texas"}
_SCOPE_PREFIX = re.compile(
    r"^(?:entire|whole|all of)\s+(?:(?:state|region|province|country)\s+of\s+)?", re.I
)


class SearchController(Protocol):
    def plan(self, request: HiringRequest) -> SearchPlanDraft: ...

    def choose(
        self, plan: SearchPlan, attempts: list[SearchAttemptData], jobs_tool: BaseTool
    ) -> SearchToolArgs: ...


class JobsClient(Protocol):
    def search(self, query: SearchQuery) -> SearchPage: ...


def build_plan(request: HiringRequest, draft: SearchPlanDraft) -> SearchPlan:
    """Keep the human's geographic scope; accept only supported markets and useful variants."""
    location = request.location.lstrip("-• ").strip()
    explicit_region = bool(_SCOPE_PREFIX.match(location))
    location = _SCOPE_PREFIX.sub("", location).strip()
    parts = [part.strip().casefold() for part in location.split(",")]
    if not explicit_region and parts in (["banglore"], ["banglore", "india"]):
        location = "Bangalore"
        parts = [location.casefold()]
    known = next(
        (
            _COUNTRY_NAMES.get(part) or _LOCATION_HINTS[part]
            for part in reversed(parts)
            if part in _COUNTRY_NAMES or part in _LOCATION_HINTS
        ),
        None,
    )
    country = cast(CountryCode | None, known or draft.country)
    if country is None:
        raise SearchUnavailable(
            "Could not resolve a supported Adzuna country. Specify a country and rerun."
        )
    if known and draft.country and known != draft.country:
        raise SearchUnavailable(
            "Search country conflicts with the requested location. Specify a country and rerun."
        )
    scope: Literal["local", "region", "country"] = "local"
    if location.casefold() in _COUNTRY_NAMES:
        scope = "country"
        location = ""
    elif explicit_region or location.casefold() in _KNOWN_REGIONS:
        scope = "region"
    if not location and scope != "country":
        raise SearchUnavailable("Search location is empty; provide a city or region.")
    variants = [request.role]
    seen = {request.role.casefold()}
    for variant in draft.title_variants:
        # Do not collapse a specific multi-word title into a generic single-word title.
        tokens = title_tokens(variant)
        if not tokens or (len(title_tokens(request.role)) > 1 and len(tokens) == 1):
            continue
        if variant.casefold() not in seen:
            variants.append(variant)
            seen.add(variant.casefold())
    return SearchPlan(country=country, where=location, scope=scope, title_variants=variants)


def query_for(plan: SearchPlan, args: SearchToolArgs) -> SearchQuery:
    if args.title not in plan.title_variants:
        raise SearchUnavailable("Model chose a title outside the approved search plan.")
    return SearchQuery(
        country=plan.country,
        where=plan.where,
        scope=plan.scope,
        title=args.title,
        page=args.page,
        max_days_old=plan.max_days_old,
        results_per_page=plan.results_per_page,
    )


def make_jobs_tool(client: JobsClient, plan: SearchPlan) -> BaseTool:
    """Expose the real jobs API as a LangChain tool, with geography and quota controlled in code."""

    @tool(args_schema=SearchToolArgs)
    def search_jobs(title: str, page: int) -> dict:
        """Fetch one page of real Adzuna job postings for a planned title and page number."""
        args = SearchToolArgs(title=title, page=page)
        return client.search(query_for(plan, args)).model_dump(mode="json")

    return search_jobs


def _fingerprint(job: JobPostingData) -> tuple[str, ...] | None:
    if not job["company"] or not job["location"] or len(job["description"]) < 30:
        return None
    return tuple(
        value.casefold().strip()
        for value in (job["title"], job["company"], job["location"], job["description"])
    )


def merge_postings(
    existing: list[JobPostingData], page: SearchPage, plan: SearchPlan
) -> tuple[list[JobPostingData], int, int]:
    """Retain plausible title/location matches and dedupe IDs, URLs and identical content."""
    merged = list(existing)
    ids = {job["id"] for job in existing}
    urls = {job["source_url"] for job in existing}
    fingerprints = {fp for job in existing if (fp := _fingerprint(job)) is not None}
    variants = [title_tokens(title) for title in plan.title_variants]
    irrelevant = duplicates = 0
    for posting in page.postings:
        job = cast(JobPostingData, posting.model_dump(mode="json"))
        title_matches = any(tokens and tokens <= title_tokens(job["title"]) for tokens in variants)
        country_hint = (
            _COUNTRY_NAMES.get(job["location_area"][0].casefold()) if job["location_area"] else None
        )
        location_matches = (not country_hint or country_hint == plan.country) and (
            plan.scope == "country" or bool(job["location"] or job["location_area"])
        )
        if not title_matches or not location_matches:
            irrelevant += 1
            continue
        fp = _fingerprint(job)
        if job["id"] in ids or job["source_url"] in urls or (fp and fp in fingerprints):
            duplicates += 1
            continue
        merged.append(job)
        ids.add(job["id"])
        urls.add(job["source_url"])
        if fp:
            fingerprints.add(fp)
    return merged, irrelevant, duplicates


def route_after_fetch(state: ScoutState) -> Literal["broaden", "done"]:
    if state["status"] in ("retrieval_failed", "retrieval_partial", "retrieval_complete"):
        return "done"
    return "broaden"


class SearchWorkflow:
    """Graph nodes for planning, one model-selected tool call, and at most two broadenings."""

    def __init__(
        self,
        controller: SearchController,
        client: JobsClient,
        *,
        max_rounds: int = MAX_SEARCH_ROUNDS,
    ) -> None:
        self.controller = controller
        self.client = client
        self.max_rounds = max_rounds

    def plan(self, state: ScoutState) -> ScoutState:
        request = HiringRequest.model_validate(state["request"])
        try:
            draft = SearchPlanDraft.model_validate(self.controller.plan(request))
            plan = build_plan(request, draft)
        except (SearchUnavailable, ValidationError) as exc:
            note = str(exc) if isinstance(exc, SearchUnavailable) else "Invalid search plan."
            return {"status": "retrieval_failed", "run_notes": [*state["run_notes"], note]}
        notes = [
            *state["run_notes"],
            "Relevance uses planned title tokens and provider location filters; "
            "not semantic verification.",
        ]
        if plan.scope == "local":
            notes.append("Local Adzuna searches use a 25 km radius.")
        elif plan.scope == "region":
            notes.append(
                "Region query uses Adzuna's location hierarchy; provider coverage may vary."
            )
        if request.seniority or request.work_mode:
            notes.append(
                "Seniority/work mode retained in request but not enforced as hard filters yet."
            )
        if request.currency and request.currency.upper() != COUNTRIES[plan.country][1]:
            notes.append(
                "Retrieved salary fields use the market's local currency; no conversion performed."
            )
        return {
            "status": "search_planned",
            "search_plan": cast(SearchPlanData, plan.model_dump(mode="json")),
            "run_notes": notes,
        }

    def fetch(self, state: ScoutState) -> ScoutState:
        plan = SearchPlan.model_validate(state["search_plan"])
        attempts = state["search_attempts"]
        existing = state["postings"]
        if len(attempts) >= self.max_rounds:
            return {
                "status": "retrieval_partial",
                "run_notes": [*state["run_notes"], "Search call limit reached."],
            }
        jobs_tool = make_jobs_tool(self.client, plan)
        try:
            args = SearchToolArgs.model_validate(self.controller.choose(plan, attempts, jobs_tool))
            query = query_for(plan, args)
            query_data = cast(SearchQueryData, query.model_dump(mode="json"))
            if any(attempt["query"] == query_data for attempt in attempts):
                raise SearchUnavailable("Duplicate search request blocked to conserve quota.")
        except (SearchUnavailable, ValidationError) as exc:
            note = (
                str(exc) if isinstance(exc, SearchUnavailable) else "Invalid model tool arguments."
            )
            return {
                "status": "retrieval_partial" if existing else "retrieval_failed",
                "run_notes": [*state["run_notes"], note],
            }
        attempt: SearchAttemptData = {
            "round": len(attempts) + 1,
            "query": query_data,
            "provider_total": None,
            "raw_count": 0,
            "malformed_count": 0,
            "irrelevant_count": 0,
            "duplicate_count": 0,
            "added_count": 0,
            "error": None,
        }
        try:
            # Exactly one authorized invocation of the tool requested by the model.
            page = SearchPage.model_validate(jobs_tool.invoke(args.model_dump()))
        except (SearchUnavailable, ValidationError) as exc:
            note = str(exc) if isinstance(exc, SearchUnavailable) else "Invalid provider page."
            attempt["error"] = note
            return {
                "status": "retrieval_partial" if existing else "retrieval_failed",
                "search_attempts": [*attempts, attempt],
                "run_notes": [*state["run_notes"], note],
            }
        merged, irrelevant, duplicates = merge_postings(existing, page, plan)
        attempt.update(
            provider_total=page.provider_total,
            raw_count=page.raw_count,
            malformed_count=page.malformed_count,
            irrelevant_count=irrelevant,
            duplicate_count=duplicates,
            added_count=len(merged) - len(existing),
        )
        attempts = [*attempts, attempt]
        notes = list(state["run_notes"])
        if len(merged) >= plan.target_postings:
            status = "retrieval_complete"
        elif len(attempts) >= self.max_rounds:
            status = "retrieval_partial"
            notes.append(
                f"Only {len(merged)} relevant unique postings after {len(attempts)} calls; "
                f"target was {plan.target_postings}. Continue with limited evidence."
            )
        else:
            status = "search_planned"
        return {
            "postings": merged,
            "search_attempts": attempts,
            "status": status,
            "run_notes": notes,
        }

    def broaden(self, state: ScoutState) -> ScoutState:
        plan = SearchPlan.model_validate(state["search_plan"])
        next_days = SEARCH_WINDOWS[len(state["search_attempts"])]
        plan.max_days_old = next_days
        return {
            "search_plan": cast(SearchPlanData, plan.model_dump(mode="json")),
            "search_retries": state["search_retries"] + 1,
            "run_notes": [
                *state["run_notes"],
                f"Broadened lookback to {next_days} days; geographic scope unchanged.",
            ],
        }
