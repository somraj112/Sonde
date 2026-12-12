"""Bounded batching and deterministic checks on model-proposed evidence."""

import re
from collections.abc import Iterator
from typing import Protocol, cast

from sonde.agent.search_models import JobPostingData
from sonde.analytics.models import BatchExtraction, PostingExtractionData

MAX_BATCH_POSTINGS = 12
MAX_BATCH_CHARS = 12_000
_SKILL_ALIASES = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "postgre sql": "PostgreSQL",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "excel": "Excel",
    "sql": "SQL",
    "python": "Python",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "ms power bi": "Power BI",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "Google Cloud",
    "google cloud platform": "Google Cloud",
}


class MarketExtractor(Protocol):
    def extract(self, postings: list[JobPostingData]) -> BatchExtraction: ...


def batch_postings(postings: list[JobPostingData]) -> Iterator[list[JobPostingData]]:
    """Keep prompts bounded by both ad count and source text, including for >200 ads."""
    batch: list[JobPostingData] = []
    chars = 0
    for job in postings:
        cost = len(job["id"]) + len(job["title"]) + len(job["description"]) + 120
        if batch and (len(batch) >= MAX_BATCH_POSTINGS or chars + cost > MAX_BATCH_CHARS):
            yield batch
            batch, chars = [], 0
        batch.append(job)
        chars += cost
    if batch:
        yield batch


def _present(phrase: str, text: str) -> bool:
    return bool(re.search(rf"(?<![\w+#]){re.escape(phrase)}(?![\w+#])", text, re.I))


def grounded_extractions(
    batch: list[JobPostingData], result: BatchExtraction
) -> tuple[list[PostingExtractionData], int]:
    """Require exact IDs and literal skill/pay evidence. Discard unsupported mentions."""
    by_id = {record.id: record for record in result.records}
    if set(by_id) != {job["id"] for job in batch}:
        raise ValueError("Model did not return exactly the requested posting IDs")
    rows: list[PostingExtractionData] = []
    rejected = 0
    for job in batch:
        record = by_id[job["id"]]
        text = f"{job['title']} {job['description']}"
        skills = []
        seen = set()
        for skill in record.skills:
            if not _present(skill, text):
                rejected += 1
                continue
            canonical = _SKILL_ALIASES.get(skill.casefold(), skill)
            if canonical.casefold() not in seen:
                skills.append(canonical)
                seen.add(canonical.casefold())
        quote = record.salary_quote
        if quote and quote not in job["description"] and quote not in job["title"]:
            rejected += 1
            quote = None
        rows.append(
            cast(PostingExtractionData, {"id": job["id"], "skills": skills, "salary_quote": quote})
        )
    return rows, rejected
