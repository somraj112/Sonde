"""Offline smoke demo: python -m sonde.agent --role Engineer --location Texas."""

import argparse
import json
from uuid import uuid4

from langgraph.types import Command

from sonde.agent.graph import build_graph
from sonde.agent.state import HiringRequest


def main() -> None:
    parser = argparse.ArgumentParser(description="Sonde intake and clarification demo (offline).")
    for field in ("role", "location", "seniority", "work-mode", "currency"):
        parser.add_argument(f"--{field}", default=None)
    args = parser.parse_args()
    request = HiringRequest.model_validate(vars(args))
    graph = build_graph()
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
            return
        result = graph.invoke(Command(resume=answers), config=config)
    print("\nIntake result (no live search performed):")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
