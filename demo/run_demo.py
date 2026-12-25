"""Run the scripted demo personas end-to-end through the agent graph.

python -m demo.run_demo                     # uses LLM_PROVIDER from .env (also warms the LLM cache)
python -m demo.run_demo --provider offline  # heuristics + templates only, no network
python -m demo.run_demo --persona farmer -q
"""
from __future__ import annotations

import argparse
import os
import sys
import uuid


def main() -> int:
    parser = argparse.ArgumentParser(description="Scheme Saathi scripted demo personas")
    parser.add_argument("--provider", help="override LLM_PROVIDER (gemini | groq | ollama | offline)")
    parser.add_argument("--persona", help="run only this persona key (farmer | widow | family)")
    parser.add_argument("-q", "--quiet", action="store_true", help="hide the conversation transcript")
    args = parser.parse_args()
    if args.provider:
        os.environ["LLM_PROVIDER"] = args.provider
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    from agent.graph import run_turn
    from config import setup_logging
    from demo.personas import PERSONAS
    from eligibility.rules import check_all

    setup_logging()
    failures = 0
    for persona in PERSONAS:
        if args.persona and persona.key != args.persona:
            continue
        print(f"\n=== {persona.title} ===")
        thread = f"demo-{persona.key}-{uuid.uuid4().hex[:6]}"
        state: dict = {}
        for turn in persona.turns:
            state = run_turn(thread, turn)
            if not args.quiet:
                print(f"\n> {turn}\n{state.get('reply', '')}")
        results = {r["scheme_id"]: r for r in check_all(state.get("profile") or {})}
        problems = [
            f"{sid}: expected {exp}, got {results[sid]['status']}"
            for sid, exp in persona.expected_status.items()
            if results[sid]["status"] != exp
        ]
        problems += [
            f"{sid}: expected missing {docs}, got {results[sid]['missing_document_ids']}"
            for sid, docs in persona.expected_missing.items()
            if results[sid]["missing_document_ids"] != docs
        ]
        pack = state.get("pack") or {}
        if persona.expect_pack and not pack:
            problems.append("readiness pack was not generated")
        print("\nProfile:", state.get("profile"))
        print("Statuses:", {sid: r["status"] for sid, r in results.items()})
        print("Pack: eligible =", [s["scheme_id"] for s in pack.get("eligible", [])],
              "| missing docs =", pack.get("missing_document_ids"))
        if problems:
            failures += 1
            print("X FAIL:\n  " + "\n  ".join(problems))
        else:
            print("PASS")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
