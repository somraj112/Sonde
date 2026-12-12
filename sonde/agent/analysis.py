"""LangGraph nodes for batched extraction, deterministic aggregation and report writing."""

from datetime import UTC, date, datetime
from typing import Literal, cast

from pydantic import JsonValue, ValidationError

from sonde.agent.search_models import COUNTRIES
from sonde.agent.state import HiringRequest, ScoutState
from sonde.analytics.brief import (
    ASSUMPTIONS,
    EvidenceReference,
    RunNotes,
    build_brief,
    render_markdown,
)
from sonde.analytics.extraction import MarketExtractor, batch_postings, grounded_extractions
from sonde.analytics.metrics import aggregate
from sonde.analytics.models import (
    AnalysisUnavailable,
    BatchAuditData,
    BatchExtraction,
    MarketMetrics,
    PostingExtractionData,
)


class AnalysisWorkflow:
    """In-memory graph nodes; incomplete batches leave honest partial reports."""

    def __init__(self, extractor: MarketExtractor) -> None:
        self.extractor = extractor

    def analyse(self, state: ScoutState) -> ScoutState:
        rows: list[PostingExtractionData] = []
        audits: list[BatchAuditData] = []
        notes = list(state["run_notes"])
        stop = False
        # Dedup defensively before batching; retrieval already deduplicates by ID, URL and text.
        postings = list({job["id"]: job for job in state["postings"]}.values())
        for index, batch in enumerate(batch_postings(postings), 1):
            audit: BatchAuditData = {
                "batch": index,
                "requested": len(batch),
                "analysed": 0,
                "rejected_mentions": 0,
                "error": None,
            }
            if stop:
                audit["error"] = "Skipped after model access/quota failure."
            else:
                try:
                    proposed = BatchExtraction.model_validate(self.extractor.extract(batch))
                    grounded, rejected = grounded_extractions(batch, proposed)
                    rows.extend(grounded)
                    audit["analysed"] = len(grounded)
                    audit["rejected_mentions"] = rejected
                except AnalysisUnavailable as exc:
                    audit["error"] = str(exc)
                    stop = exc.stop
                except (ValidationError, ValueError):
                    audit["error"] = "Invalid extraction response; this batch was omitted."
            audits.append(audit)
        if any(audit["error"] for audit in audits):
            notes.append(
                "One or more extraction batches failed or were skipped; "
                "skills/pay-text coverage is incomplete."
            )
        rejected = sum(audit["rejected_mentions"] for audit in audits)
        if rejected:
            notes.append(
                f"Discarded {rejected} model-proposed skill/pay mentions "
                "not present verbatim in supplied snippets."
            )
        if not postings:
            notes.append("No relevant postings were retrieved. No LLM extraction calls were made.")
        return {
            "retrieval_status": cast(
                Literal["retrieval_complete", "retrieval_partial"], state["status"]
            ),
            "status": "analysing",
            "analysis_extractions": rows,
            "analysis_batches": audits,
            "analysis_as_of": datetime.now(UTC).date().isoformat(),
            "run_notes": notes,
        }

    def aggregate(self, state: ScoutState) -> ScoutState:
        plan = state["search_plan"]
        assert plan is not None
        attempts = state["search_attempts"]
        metrics = aggregate(
            state["postings"],
            state["analysis_extractions"],
            currency=COUNTRIES[plan["country"]][1],
            provider_total=attempts[0]["provider_total"] if attempts else None,
            as_of=date.fromisoformat(state["analysis_as_of"]),
        )
        return {"market_metrics": cast(dict[str, JsonValue], metrics.model_dump(mode="json"))}

    def write(self, state: ScoutState) -> ScoutState:
        metrics = MarketMetrics.model_validate(state["market_metrics"])
        plan = state["search_plan"]
        retrieval = state["retrieval_status"]
        assert plan is not None and retrieval is not None
        request = HiringRequest.model_validate(state["request"])
        evidence = [
            EvidenceReference(posting_id=job["id"], url=job["source_url"])
            for job in {job["id"]: job for job in state["postings"]}.values()
        ]
        notes = RunNotes(
            retrieval_status=retrieval,
            postings_retrieved=metrics.demand.unique_postings,
            postings_analysed=metrics.skills.analysed_postings,
            clarification_rounds=state["clarification_rounds"],
            clarification_history=state["clarification_history"],
            search_plan=plan,
            search_attempts=state["search_attempts"],
            analysis_batches=state["analysis_batches"],
            notes=state["run_notes"],
            assumptions=ASSUMPTIONS,
        )
        brief = build_brief(
            request=request,
            metrics=metrics,
            run_notes=notes,
            evidence=evidence,
            as_of=date.fromisoformat(state["analysis_as_of"]),
        )
        complete = (
            retrieval == "retrieval_complete"
            and metrics.demand.unique_postings > 0
            and metrics.skills.analysed_postings == metrics.demand.unique_postings
            and not any(batch["error"] for batch in state["analysis_batches"])
        )
        return {
            "status": "report_complete" if complete else "report_partial",
            "report": cast(dict[str, JsonValue], brief.model_dump(mode="json")),
            "report_markdown": render_markdown(brief),
        }
