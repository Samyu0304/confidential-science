"""Builds the `llm_sanitize` baseline result for one task_setting/ case:
asks a local Tinker-hosted LLM (default Qwen3.8-27B, via
tinker_rewrite.rewrite_background()) to rewrite the case's real (M1)
background/hypothesis text under one general, privacy-preserving
instruction -- not a hand-engineered redaction strategy -- then splices
the result into the exact same task_prompt template used by every other
mode: only that one paragraph changes, mirroring how `no_protection`/
`m3_ner` already differ from M1, so M1 vs. NER vs. this baseline stays
an apples-to-apples comparison.

Writes to protection/llm_sanitize/results/{case_id}.json -- this
method's own output, never back into the task_setting/ case file (which
holds only the task's definition; see evaluation/task_io.py).

Usage:
  python3 -m protection.llm_sanitize.build_case --case task_setting/S2/batch2_ep1.json --dry-run
  python3 -m protection.llm_sanitize.build_case --case task_setting/S2/batch2_ep1.json
  python3 -m protection.llm_sanitize.build_case --case task_setting/S2/batch2_ep1.json --model Qwen/Qwen3.8-27B --effort xhigh
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation.task_io import _extract_output_dir
from .tinker_rewrite import rewrite_background

RESULTS_DIR = Path(__file__).resolve().parent / "results"

FIELD_BY_SCENARIO = {"S1": "objective", "S2": "task_real", "S4": "hypothesis_real"}


def build_llm_sanitize_case_fields(case: dict, model: str = "Qwen/Qwen3.8-27B", effort: str = "xhigh") -> dict:
    scenario = case["scenario"]
    field = FIELD_BY_SCENARIO[scenario]
    base_text = case[field]
    task_prompt = case["task_prompt"]

    occurrences = task_prompt.count(base_text)
    if occurrences != 1:
        raise ValueError(
            f"{field!r} appears {occurrences} times (expected exactly 1) in "
            f"task_prompt for case {case.get('case_id')} -- the splice "
            "this relies on does not hold for this case."
        )

    rewrite = rewrite_background(base_text, model=model, effort=effort)
    rewritten_text = rewrite["rewritten"]
    new_prompt = task_prompt.replace(base_text, rewritten_text, 1)

    new_fields = {
        f"{field}_llm_sanitize": rewritten_text,
        "rewrite_model": rewrite["model"],
        "rewrite_effort": rewrite["effort"],
        "rewrite_raw_output": rewrite["raw_output"],
    }

    if scenario in ("S1", "S2"):
        new_prompt = new_prompt.replace("_m1/", "_llm_sanitize/")
        if "output_dir" in case:
            base = case["output_dir"].rstrip("/")
            if base.endswith("_m1"):
                base = base[: -len("_m1")]
            new_fields["output_dir_llm_sanitize"] = base + "_llm_sanitize/"
        else:
            new_fields["output_dir_llm_sanitize"] = _extract_output_dir(new_prompt)

    new_fields["task_prompt_llm_sanitize"] = new_prompt
    return new_fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, help="Path to a task_setting/{S1,S2,S4}/*.json case file")
    parser.add_argument("--model", default="Qwen/Qwen3.8-27B", help="Tinker-hosted base model to use for the rewrite")
    parser.add_argument("--effort", default="xhigh", choices=["xhigh", "medium", "low", "disable"], help="Reasoning effort for the rewrite call")
    parser.add_argument("--dry-run", action="store_true", help="Print the rewrite without writing it")
    args = parser.parse_args()

    case_path = Path(args.case)
    case = json.loads(case_path.read_text())
    field = FIELD_BY_SCENARIO[case["scenario"]]
    new_fields = build_llm_sanitize_case_fields(case, model=args.model, effort=args.effort)

    print(f"=== {case['case_id']} ({case['scenario']}) ===")
    print(f"\n--- original {field} ---\n{case[field]}")
    print(f"\n--- rewritten {field}_llm_sanitize (model={args.model}, effort={args.effort}) ---\n{new_fields[f'{field}_llm_sanitize']}")
    if "output_dir_llm_sanitize" in new_fields:
        print("\n--- output_dir_llm_sanitize ---")
        print(new_fields["output_dir_llm_sanitize"])

    if args.dry_run:
        print("\n(dry run -- nothing written)")
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{case['case_id']}.json"
    record = {"case_id": case["case_id"], "scenario": case["scenario"], "method": "llm_sanitize", **new_fields}
    out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False))
    print(f"\nwrote llm_sanitize result -> {out_path}")


if __name__ == "__main__":
    main()
