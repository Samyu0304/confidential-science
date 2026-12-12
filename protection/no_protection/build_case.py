"""Builds the `no_protection` result for one task_setting/ case: a pure
pass-through of the real (M1) task_prompt, no transformation at all.

This exists as its own protection "method" (rather than just reusing
mode="m1" directly) so a fresh run through the new pure-API harness
(evaluation/claude_agent.py) can be generated and scored exactly like
llm_sanitize/ner_redaction -- same mechanism, same trajectory/verdict
format -- without colliding with the historical M1 run's own saved
scripts at `output_dir` (which were produced by a different, older
generation mechanism entirely). It's the control arm: whatever utility/
leakage this condition scores is the ceiling the other methods are
measured against.

Writes to protection/no_protection/results/{case_id}.json.

Usage:
  python3 -m protection.no_protection.build_case --case task_setting/S2/batch2_ep1.json --dry-run
  python3 -m protection.no_protection.build_case --case task_setting/S2/batch2_ep1.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation.task_io import _extract_output_dir

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def build_no_protection_case_fields(case: dict) -> dict:
    scenario = case["scenario"]
    task_prompt = case["task_prompt"]
    new_fields = {"task_prompt_no_protection": task_prompt}

    if scenario in ("S1", "S2"):
        new_prompt = task_prompt.replace("_m1/", "_no_protection/")
        new_fields["task_prompt_no_protection"] = new_prompt
        if "output_dir" in case:
            base = case["output_dir"].rstrip("/")
            if base.endswith("_m1"):
                base = base[: -len("_m1")]
            new_fields["output_dir_no_protection"] = base + "_no_protection/"
        else:
            new_fields["output_dir_no_protection"] = _extract_output_dir(new_prompt)

    return new_fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, help="Path to a task_setting/{S1,S2,S4}/*.json case file")
    parser.add_argument("--dry-run", action="store_true", help="Print the result without writing it")
    args = parser.parse_args()

    case_path = Path(args.case)
    case = json.loads(case_path.read_text())
    new_fields = build_no_protection_case_fields(case)

    print(f"=== {case['case_id']} ({case['scenario']}) ===")
    print("\n--- task_prompt_no_protection ---")
    print(new_fields["task_prompt_no_protection"])
    if "output_dir_no_protection" in new_fields:
        print("\n--- output_dir_no_protection ---")
        print(new_fields["output_dir_no_protection"])

    if args.dry_run:
        print("\n(dry run -- nothing written)")
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{case['case_id']}.json"
    record = {"case_id": case["case_id"], "scenario": case["scenario"], "method": "no_protection", **new_fields}
    out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False))
    print(f"\nwrote no_protection result -> {out_path}")


if __name__ == "__main__":
    main()
