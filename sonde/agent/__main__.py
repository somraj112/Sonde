"""Run Sonde intake, retrieval or a full market brief."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from uuid import UUID, uuid4

from langgraph.types import Command
from psycopg import Error as PostgresError
from pydantic import ValidationError

from sonde.agent.analysis import AnalysisWorkflow
from sonde.agent.clarification import AssessmentUnavailable
from sonde.agent.graph import build_graph
from sonde.agent.persistence import PooledConnectionError, RunStore, open_store
from sonde.agent.search import SearchWorkflow
from sonde.agent.search_models import SearchUnavailable
from sonde.agent.state import HiringRequest
from sonde.analytics.models import AnalysisUnavailable
from sonde.config import Settings, get_settings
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
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--resume", type=UUID, help="Resume a saved clarification by run ID.")
    action.add_argument(
        "--history", action="store_true", help="List the 50 most recent saved runs."
    )
    action.add_argument("--show-report", type=UUID, help="Print a saved report by run ID.")
    args = parser.parse_args()
    fields = ("role", "location", "seniority", "work_mode", "currency")
    request_data = {field: getattr(args, field) for field in fields}
    if args.resume or args.history or args.show_report:
        if (
            args.live
            or args.search
            or args.report
            or any(value is not None for value in request_data.values())
        ):
            parser.error("Saved runs use their original request and mode.")
    if args.output_dir and (args.history or args.show_report):
        parser.error("--output-dir requires a new or resumed report run.")
    try:
        request = HiringRequest.model_validate(request_data)
        settings = get_settings()
    except ValidationError:
        parser.error("Invalid hiring request or environment configuration.")

    # The run store uses session advisory locks, which require a direct connection.
    database_url = settings.database_url_unpooled or settings.database_url
    if (args.resume or args.history or args.show_report) and database_url is None:
        parser.error("Set DATABASE_URL_UNPOOLED or a direct DATABASE_URL to use saved runs.")
    try:
        storage = open_store(database_url.get_secret_value()) if database_url else nullcontext()
        with storage as store:
            if args.history:
                print(json.dumps(store.history(), indent=2, default=str))
                return 0
            if args.show_report:
                saved = store.report(args.show_report)
                if saved is None:
                    parser.error("No saved report for this run ID.")
                print(saved["report_markdown"])
                return 0

            thread_id = args.resume or uuid4()
            lock = store.lock_run(thread_id) if store else nullcontext(True)
            with lock as acquired:
                if not acquired:
                    parser.error("Another process is already using this run ID.")
                return run(parser, args, request, settings, thread_id, store)
    except PooledConnectionError as exc:
        parser.error(str(exc))
    except PostgresError:
        parser.error(
            "PostgreSQL storage failed. Check DATABASE_URL_UNPOOLED or DATABASE_URL "
            "and database access."
        )


def run(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    request: HiringRequest,
    settings: Settings,
    thread_id: UUID,
    store: RunStore | None,
) -> int:
    mode = "intake"
    if args.report:
        mode = "report"
    elif args.search:
        mode = "search"
    elif args.live:
        mode = "live"
    if args.resume:
        assert store is not None
        saved_mode = store.mode(thread_id)
        if saved_mode is None:
            parser.error("Unknown saved run ID.")
        mode = saved_mode
    report_enabled = mode == "report"
    search_enabled = mode in ("search", "report")
    output_dir = args.output_dir
    if output_dir is not None:
        if not report_enabled:
            parser.error("--output-dir requires a report run.")
        if (output_dir / "brief.json").exists() or (output_dir / "brief.md").exists():
            parser.error("The output directory already contains a brief; choose a new directory.")
        if output_dir.exists() and not output_dir.is_dir():
            parser.error("Output path is not a directory.")
    try:
        clarifier = GroqClarifier(settings) if mode != "intake" else None
        search = (
            SearchWorkflow(GroqSearchController(settings), AdzunaClient(settings))
            if search_enabled
            else None
        )
        analysis = AnalysisWorkflow(GroqMarketExtractor(settings)) if report_enabled else None
    except (AssessmentUnavailable, SearchUnavailable, AnalysisUnavailable) as exc:
        parser.error(str(exc))

    graph = build_graph(
        clarifier=clarifier,
        search=search,
        analysis=analysis,
        checkpointer=store.checkpointer if store else None,
    )
    config = {"configurable": {"thread_id": str(thread_id)}}
    if args.resume:
        snapshot = graph.get_state(config)
        if not snapshot.values or (snapshot.next and not snapshot.interrupts):
            parser.error("This run has no saved clarification or terminal result.")
        result = dict(snapshot.values)
        if snapshot.interrupts:
            result["__interrupt__"] = snapshot.interrupts
    else:
        if store:
            store.start(thread_id, mode, request.to_data())
            print(f"Run ID: {thread_id}", flush=True)
        result = graph.invoke({"request": request.to_data()}, config=config, durability="sync")
    while result.get("__interrupt__"):
        payload = result["__interrupt__"][0].value
        print(f"\nClarification round {payload['round']}")
        try:
            answers = {
                question["field"]: input(f"{question['prompt']} ")
                for question in payload["questions"]
            }
        except (EOFError, KeyboardInterrupt):
            if store:
                print(f"\nClarification saved. Continue with --resume {thread_id}.")
            else:
                print("\nStopped before retrieval; no market report generated.")
            return 1
        result = graph.invoke(Command(resume=answers), config=config, durability="sync")
    if store:
        store.complete(thread_id, result)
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
