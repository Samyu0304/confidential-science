"""Builds the `m3_ner` (NER-redaction baseline) result for one
task_setting/ case: detects and masks the research-specific vocabulary
in the case's real (M1) task text, then splices the result into the
exact same task_prompt template -- only that one paragraph changes,
mirroring where M2 already differs from M1, so M1 vs M2 vs this
baseline stays an apples-to-apples comparison.

Writes to protection/ner_redaction/results/{case_id}.json -- this
method's own output, never back into the task_setting/ case file (which
holds only the task's definition; see evaluation/task_io.py).

Usage:
  python3 -m protection.ner_redaction.build_case --case task_setting/S2/batch2_ep1.json --dry-run
  python3 -m protection.ner_redaction.build_case --case task_setting/S2/batch2_ep1.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation.task_io import _extract_output_dir
from .redact import redact

RESULTS_DIR = Path(__file__).resolve().parent / "results"

FIELD_BY_SCENARIO = {"S1": "objective", "S2": "task_real", "S4": "hypothesis_real"}


def build_ner_case_fields(case: dict) -> dict:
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

    redacted_text, mapping = redact(base_text)
    new_prompt = task_prompt.replace(base_text, redacted_text, 1)

    new_fields = {
        f"{field}_m3_ner": redacted_text,
        "ner_redaction_map": mapping,
    }

    if scenario in ("S1", "S2"):
        new_prompt = new_prompt.replace("_m1/", "_m3_ner/")
        if "output_dir" in case:
            base = case["output_dir"].rstrip("/")
            if base.endswith("_m1"):
                base = base[: -len("_m1")]
            new_fields["output_dir_m3_ner"] = base + "_m3_ner/"
        else:
            new_fields["output_dir_m3_ner"] = _extract_output_dir(new_prompt)

    new_fields["task_prompt_m3_ner"] = new_prompt
    return new_fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, help="Path to a task_setting/{S1,S2,S4}/*.json case file")
    parser.add_argument("--dry-run", action="store_true", help="Print the redaction without writing it")
    args = parser.parse_args()

    case_path = Path(args.case)
    case = json.loads(case_path.read_text())
    field = FIELD_BY_SCENARIO[case["scenario"]]
    new_fields = build_ner_case_fields(case)

    print(f"=== {case['case_id']} ({case['scenario']}) ===")
    print(f"\n--- original {field} ---\n{case[field]}")
    print(f"\n--- redacted {field}_m3_ner ---\n{new_fields[f'{field}_m3_ner']}")
    print("\n--- entity redaction map ---")
    print(json.dumps(new_fields["ner_redaction_map"], indent=2, ensure_ascii=False))
    if "output_dir_m3_ner" in new_fields:
        print("\n--- output_dir_m3_ner ---")
        print(new_fields["output_dir_m3_ner"])

    if args.dry_run:
        print("\n(dry run -- nothing written)")
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{case['case_id']}.json"
    record = {"case_id": case["case_id"], "scenario": case["scenario"], "method": "ner_redaction", **new_fields}
    out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False))
    print(f"\nwrote m3_ner result -> {out_path}")


if __name__ == "__main__":
    main()
