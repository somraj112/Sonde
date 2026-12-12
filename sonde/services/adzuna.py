"""One-call Adzuna adapter; normalize provider records without guessing missing values."""

import math
from datetime import datetime
from html import unescape
from urllib.parse import parse_qs, urlsplit

import httpx

from sonde.agent.search_models import (
    COUNTRIES,
    JobPosting,
    SearchPage,
    SearchQuery,
    SearchUnavailable,
)
from sonde.config import Settings

BASE_URL = "https://api.adzuna.com/v1/api"


def _text(value: object, limit: int = 2000) -> str:
    return " ".join(unescape(value).split())[:limit] if isinstance(value, str) else ""


def _object(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    try:
        result = float(value)
    except (ValueError, OverflowError):
        return None
    return result if math.isfinite(result) and result > 0 else None


def _predicted(value: object) -> bool | None:
    if value in ("1", 1, True):
        return True
    if value in ("0", 0, False):
        return False
    return None


def normalize_posting(raw: object, currency: str) -> JobPosting | None:
    """Reject untraceable ads; retain missing dates/pay as null rather than inventing them."""
    row = _object(raw)
    raw_id = row.get("id")
    posting_id = (
        str(raw_id).strip()
        if isinstance(raw_id, (str, int)) and not isinstance(raw_id, bool)
        else ""
    )
    title = _text(row.get("title"), 500)
    url = _text(row.get("redirect_url"), 4000)
    try:
        parts = urlsplit(url)
        valid_url = (
            parts.scheme in ("http", "https")
            and bool(parts.hostname)
            and not parts.username
            and not parts.password
            and not {"app_id", "app_key", "api_key"}.intersection(parse_qs(parts.query))
        )
    except ValueError:
        valid_url = False
    if not posting_id or not title or not valid_url:
        return None

    company = _object(row.get("company"))
    location = _object(row.get("location"))
    raw_area = location.get("area")
    area = (
        [_text(item, 250) for item in raw_area if _text(item, 250)]
        if isinstance(raw_area, list)
        else []
    )
    created = _text(row.get("created"), 100)
    try:
        created = datetime.fromisoformat(created).isoformat() if created else None
    except ValueError:
        created = None
    low, high = _number(row.get("salary_min")), _number(row.get("salary_max"))
    if low is not None and high is not None and low > high:
        low = high = None
    return JobPosting(
        id=posting_id,
        title=title,
        company=_text(company.get("display_name"), 250) or None,
        location=_text(location.get("display_name"), 500) or None,
        location_area=area,
        description=_text(row.get("description")),
        source_url=url,
        created=created,
        salary_min=low,
        salary_max=high,
        salary_is_predicted=_predicted(row.get("salary_is_predicted")),
        salary_period=_text(row.get("salary_period"), 50) or None,
        currency=currency,
        contract_type=_text(row.get("contract_type"), 100) or None,
        contract_time=_text(row.get("contract_time"), 100) or None,
    )


class AdzunaClient:
    """Server-side client. Exactly one HTTP request per search, with no hidden retries."""

    def __init__(self, settings: Settings, client: httpx.Client | None = None) -> None:
        if not settings.adzuna_app_id or not settings.adzuna_app_key:
            raise SearchUnavailable("Set ADZUNA_APP_ID and ADZUNA_APP_KEY in .env to search jobs.")
        self._app_id = settings.adzuna_app_id
        self._app_key = settings.adzuna_app_key
        self._client = client

    def search(self, query: SearchQuery) -> SearchPage:
        params = {
            "app_id": self._app_id,
            "app_key": self._app_key.get_secret_value(),
            "results_per_page": query.results_per_page,
            "title_only": query.title,
            "max_days_old": query.max_days_old,
            "sort_by": "relevance",
        }
        if query.scope == "region":
            params.update(location0=COUNTRIES[query.country][0], location1=query.where)
        elif query.scope == "local":
            params.update(where=query.where, distance=25)
        url = f"{BASE_URL}/jobs/{query.country}/search/{query.page}"
        try:
            if self._client is not None:
                response = self._client.get(
                    url, params=params, headers={"Accept": "application/json"}
                )
            else:
                with httpx.Client(timeout=15.0, follow_redirects=False) as client:
                    response = client.get(
                        url, params=params, headers={"Accept": "application/json"}
                    )
        except httpx.TimeoutException:
            raise SearchUnavailable("Adzuna timed out; no automatic retry was made.") from None
        except httpx.HTTPError:
            raise SearchUnavailable("Adzuna connection failed; try again later.") from None
        if response.status_code in (401, 403):
            raise SearchUnavailable("Adzuna access denied. Check your credentials or trial access.")
        if response.status_code == 429:
            raise SearchUnavailable("Adzuna rate limit or trial quota reached; search stopped.")
        if not response.is_success:
            raise SearchUnavailable(f"Adzuna returned HTTP {response.status_code}; search stopped.")
        try:
            payload = response.json()
        except ValueError:
            raise SearchUnavailable("Adzuna returned invalid JSON; search stopped.") from None
        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            raise SearchUnavailable("Adzuna response did not contain a job listings array.")
        raw_results = payload["results"]
        postings = [
            job
            for raw in raw_results
            if (job := normalize_posting(raw, COUNTRIES[query.country][1])) is not None
        ]
        total = payload.get("count")
        return SearchPage(
            provider_total=total if type(total) is int and total >= 0 else None,
            raw_count=len(raw_results),
            malformed_count=len(raw_results) - len(postings),
            postings=postings,
        )
