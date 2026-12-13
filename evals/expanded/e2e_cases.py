"""Freeze source case IDs and load evaluation data without offline socket patches."""

from __future__ import annotations

import json
from pathlib import Path

from evals.expanded.challenge_fixture import build_fixture

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]

# The final list keeps four single-page, three multi-page and three cross-document cases.
REPORT_IDS = ("D032", "D037", "D065", "D096", "D116", "D118", "D119", "D122", "D123", "D124")
CONTEXT_IDS = (
    "handoff-010", "handoff-012", "handoff-014",
    "tool_tail-020", "tool_tail-022", "conflict-010",
)
MEMORY_IDS = (
    "ML-01-question_paraphrase", "ML-02-temporary_override", "ML-03-temporary_history",
    "ML-04-revision", "ML-05-withdrawal", "ML-06-user_isolation",
)
INSUFFICIENT_IDS = ("missing-QF-731", "missing-MC-459", "missing-VR-562", "missing-GN-675")
PILOT_ID = "D033"


def read_cases(filename):
    with (ROOT / filename).open(encoding="utf-8") as source:
        return {row["id"]: row for row in map(json.loads, source)}


def load_suite():
    reports = read_cases("retrieval_cases.jsonl")
    context = read_cases("context_continuation_cases.jsonl")
    memory = read_cases("memory_lifecycle_cases.jsonl")
    _, challenge = build_fixture(expanded=True)
    insufficient = {case["id"]: case for case in challenge}
    return {
        "reports": [reports[case_id] for case_id in REPORT_IDS],
        "context": [context[case_id] for case_id in CONTEXT_IDS],
        "memory": [memory[case_id] for case_id in MEMORY_IDS],
        "insufficient": [insufficient[case_id] for case_id in INSUFFICIENT_IDS],
    }


if __name__ == "__main__":
    for track, rows in load_suite().items():
        print(f"{track}: {len(rows)} [{', '.join(row['id'] for row in rows)}]")
