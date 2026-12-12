"""Run the offline intake demo or opt into live Groq request assessment."""

import argparse
import json
from uuid import uuid4

from langgraph.types import Command
from pydantic import ValidationError

from sonde.agent.clarification import AssessmentUnavailable
from sonde.agent.graph import build_graph
from sonde.agent.state import HiringRequest
from sonde.config import get_settings
from sonde.services.groq import GroqClarifier


def main() -> int:
    parser = argparse.ArgumentParser(description="Sonde intake and clarification demo.")
    for field in ("role", "location", "seniority", "work-mode", "currency"):
        parser.add_argument(f"--{field}", default=None)
    parser.add_argument("--live", action="store_true", help="Use Groq instead of offline rules.")
    args = parser.parse_args()
    live = vars(args).pop("live")
    try:
        request = HiringRequest.model_validate(vars(args))
    except ValidationError:
        parser.error("Invalid hiring request. Check the field values and lengths.")
    try:
        clarifier = GroqClarifier(get_settings()) if live else None
    except AssessmentUnavailable as exc:
        parser.error(str(exc))
    except ValidationError:
        parser.error("Invalid Sonde environment configuration. Check .env.")
    graph = build_graph(clarifier=clarifier)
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
    print("\nIntake result (no live search performed):")
    print(json.dumps(result, indent=2))
    return 1 if result["status"] == "assessment_failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
