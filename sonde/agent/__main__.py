"""Run Sonde intake, retrieval or a full market brief."""

import argparse
import json
from pathlib import Path
from uuid import uuid4

from langgraph.types import Command
from pydantic import ValidationError

from sonde.agent.analysis import AnalysisWorkflow
from sonde.agent.clarification import AssessmentUnavailable
from sonde.agent.graph import build_graph
from sonde.agent.search import SearchWorkflow
from sonde.agent.search_models import SearchUnavailable
from sonde.agent.state import HiringRequest
from sonde.analytics.models import AnalysisUnavailable
from sonde.config import get_settings
from sonde.services.adzuna import AdzunaClient
from sonde.services.groq import GroqClarifier
from sonde.services.groq_analysis import GroqMarketExtractor
from sonde.services.groq_search import GroqSearchController


def main() -> int:
    parser = argparse.ArgumentParser(description="Sonde intake and clarification demo.")
    for field in ("role", "location", "seniority", "work-mode", "currency"):
        parser.add_argument(f"--{field}", default=None)
    parser.add_argument("--live", action="store_true", help="Use Groq instead of offline rules.")
    parser.add_argument(
        "--search",
        action="store_true",
        help="Fetch real Adzuna jobs (up to 3 calls). Implies --live.",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Generate a market brief. Implies --search and --live.",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Save brief.json and brief.md (requires --report)."
    )
    args = parser.parse_args()
    report_enabled = vars(args).pop("report")
    output_dir = vars(args).pop("output_dir")
    if output_dir is not None:
        if not report_enabled:
            parser.error("--output-dir requires --report.")
        if (output_dir / "brief.json").exists() or (output_dir / "brief.md").exists():
            parser.error("The output directory already contains a brief; choose a new directory.")
        if output_dir.exists() and not output_dir.is_dir():
            parser.error("Output path is not a directory.")
    search_enabled = vars(args).pop("search") or report_enabled
    live = vars(args).pop("live") or search_enabled
    try:
        request = HiringRequest.model_validate(vars(args))
    except ValidationError:
        parser.error("Invalid hiring request. Check the field values and lengths.")
    try:
        settings = get_settings() if live else None
        clarifier = GroqClarifier(settings) if settings is not None else None
        search = (
            SearchWorkflow(GroqSearchController(settings), AdzunaClient(settings))
            if search_enabled and settings is not None
            else None
        )
        analysis = (
            AnalysisWorkflow(GroqMarketExtractor(settings))
            if report_enabled and settings is not None
            else None
        )
    except (AssessmentUnavailable, SearchUnavailable, AnalysisUnavailable) as exc:
        parser.error(str(exc))
    except ValidationError:
        parser.error("Invalid Sonde environment configuration. Check .env.")
    graph = build_graph(clarifier=clarifier, search=search, analysis=analysis)
    config = {"configurable": {"thread_id": str(uuid4())}}
    result = graph.invoke({"request": request.to_data()}, config=config)
    while result.get("__interrupt__"):
        payload = result["__interrupt__"][0].value
        print(f"\nClarification round {payload['round']}")
        try:
            answers = {
                question["field"]: input(f"{question['prompt']} ")
                for question in payload["questions"]
            }
        except (EOFError, KeyboardInterrupt):
            print("\nStopped before retrieval; no market report generated.")
            return 1
        result = graph.invoke(Command(resume=answers), config=config)
    if report_enabled and result.get("report") is not None:
        print(f"\nMarket brief status: {result['status']}\n")
        print(result["report_markdown"])
        if output_dir is not None:
            try:
                output_dir.mkdir(parents=True, exist_ok=True)
                with (output_dir / "brief.json").open("x", encoding="utf-8") as handle:
                    handle.write(json.dumps(result["report"], indent=2, ensure_ascii=False) + "\n")
                with (output_dir / "brief.md").open("x", encoding="utf-8") as handle:
                    handle.write(result["report_markdown"])
            except OSError:
                print("Could not save both report files. Choose a new writable directory.")
                return 1
            print(f"Saved {output_dir / 'brief.json'} and {output_dir / 'brief.md'}")
    elif search_enabled:
        print("\nRetrieval result (no market report generated):")
        display = dict(result)
        postings = display.pop("postings", [])
        display["retrieved_postings_count"] = len(postings)
        display["postings_preview"] = [
            {
                key: job[key]
                for key in ("id", "title", "company", "location", "source_url", "source")
            }
            for job in postings[:5]
        ]
        print(json.dumps(display, indent=2))
    else:
        print("\nIntake result (no live search performed):")
        print(json.dumps(result, indent=2))
    return 1 if result["status"] in ("assessment_failed", "retrieval_failed") else 0


if __name__ == "__main__":
    raise SystemExit(main())
