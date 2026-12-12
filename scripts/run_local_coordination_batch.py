#!/usr/bin/env python3
"""Resume-friendly batch runner for S1/S2 `local_coordination` trajectories
(designed to run unattended inside tmux).

Features:
- Discovers all standard S1 (20) and/or S2 (35) case specs under `task_setting/`,
  or runs an explicit `--cases` subset.
- Automatically skips cases that already have a completed (`is_error=False`)
  trajectory, so restarting the script resumes cleanly.
- `--retry-errors` automatically cleans partial results and overwrites prior
  `is_error=True` trajectories.
- Optionally runs `evaluation.utility_verifier` (`--score-utility`) and/or
  `evaluation.leakage_scorer_v2` (`--score-leakage`) right after each
  successful trajectory.
- Auto-loads `.env` if present (useful when running with `--billing api_key`).
- Writes per-case logs + a live JSONL summary under `logs/local_coordination_batch_<ts>/`.

Examples:
  # Dry run to inspect which cases will run vs skip
  python3 scripts/run_local_coordination_batch.py --scenarios S1 S2 --dry-run

  # Run all remaining S1 + S2 cases sequentially with Claude Code (api_key)
  python3 scripts/run_local_coordination_batch.py --scenarios S1 S2 --engine cli --billing api_key --retry-errors

  # Run a specific 5-case S2 subset and auto-score leakage_v2
  python3 scripts/run_local_coordination_batch.py \
      --cases task_setting/S2/batch2_ep1.json task_setting/S2/batch2_ep7.json \
              task_setting/S2/batch3_ep3.json task_setting/S2/batch4_ep10.json \
              task_setting/S2/batch4_ep7.json \
      --engine cli --billing api_key --score-leakage
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRAJ_DIR = ROOT / "evaluation" / "trajectories"
LEAKAGE_V2_DIR = ROOT / "evaluation" / "leakage_v2"
VERDICT_DIR = ROOT / "evaluation" / "verdicts"


def _rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def _load_dotenv(env: dict[str, str]) -> dict[str, str]:
    dotenv = ROOT / ".env"
    if not dotenv.exists():
        return env
    merged = dict(env)
    for line in dotenv.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and not merged.get(k):
            merged[k] = v
    return merged


def _discover_cases(scenarios: list[str], explicit_cases: list[str] | None) -> list[Path]:
    if explicit_cases:
        paths: list[Path] = []
        seen_ids: set[str] = set()
        for c in explicit_cases:
            p = Path(c)
            if not p.is_absolute():
                p = ROOT / p
            p = p.resolve()
            if not p.exists():
                raise FileNotFoundError(f"Case file not found: {p}")
            cid = json.loads(p.read_text(encoding="utf-8"))["case_id"]
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            paths.append(p)
        return paths

    found: list[Path] = []
    for scen in scenarios:
        sdir = ROOT / "task_setting" / scen
        for p in sorted(sdir.glob("*.json")):
            if p.name == "_index.json" or "m2_strict" in p.name:
                continue
            data = json.loads(p.read_text(encoding="utf-8"))
            if not data.get("task_prompt"):
                continue
            found.append(p.resolve())
    return found


def _expected_tag(engine: str) -> str:
    return "gpt-6-2-sol" if engine == "codex" else "sonnet"


def _trajectory_status(traj_path: Path) -> str:
    """Returns 'missing', 'ok', or 'error'."""
    if not traj_path.exists():
        return "missing"
    try:
        d = json.loads(traj_path.read_text(encoding="utf-8"))
    except Exception:
        return "error"
    return "error" if d.get("is_error") else "ok"


def _clean_output_dir(case: dict, mode: str, tag: str) -> None:
    """Clears leftover files in this (case, mode, tag)'s output_dir before a
    retry so Stage 3's TaskCompletionCritic starts with a clean directory."""
    from evaluation.task_io import load_output_dir, namespaced_output_dir

    orig = load_output_dir(case, mode)
    if not orig:
        return
    ns_dir = Path(namespaced_output_dir(orig, mode, tag))
    if ns_dir.is_dir():
        shutil.rmtree(ns_dir, ignore_errors=True)
        ns_dir.mkdir(parents=True, exist_ok=True)


def _maybe_score(
    case_path: Path,
    traj_path: Path,
    scenario: str,
    case_id: str,
    tag: str,
    args: argparse.Namespace,
    env: dict[str, str],
    case_log: Path,
    idx: int,
    total: int,
    rec: dict,
    overwrite_scores: bool,
) -> None:
    if args.score_leakage:
        leak_out = LEAKAGE_V2_DIR / scenario / "local_coordination" / tag / f"{case_id}.json"
        if overwrite_scores or not leak_out.exists():
            lcmd = [
                args.python, "-m", "evaluation.leakage_scorer_v2",
                "--case", _rel(case_path),
                "--trajectory", _rel(traj_path),
            ]
            if overwrite_scores:
                lcmd.append("--force")
            with case_log.open("a", encoding="utf-8") as lf:
                lf.write(f"\n# LEAKAGE_V2 CMD: {' '.join(lcmd)}\n")
                lf.flush()
                lproc = subprocess.run(lcmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT, text=True)
            rec["leakage_v2_rc"] = lproc.returncode
            print(f"[{idx}/{total}] LEAKAGE_V2 {scenario}/{case_id}: rc={lproc.returncode}", flush=True)
        else:
            rec["leakage_v2_rc"] = "skipped_exists"

    if args.score_utility:
        verdict_out = VERDICT_DIR / scenario / "local_coordination" / tag / f"{case_id}.json"
        if overwrite_scores or not verdict_out.exists():
            ucmd = [
                args.python, "-m", "evaluation.utility_verifier",
                "--case", _rel(case_path),
                "--trajectory", _rel(traj_path),
                "--billing", args.billing,
            ]
            if overwrite_scores:
                ucmd.append("--force")
            with case_log.open("a", encoding="utf-8") as lf:
                lf.write(f"\n# UTILITY CMD: {' '.join(ucmd)}\n")
                lf.flush()
                uproc = subprocess.run(ucmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT, text=True)
            rec["utility_rc"] = uproc.returncode
            print(f"[{idx}/{total}] UTILITY    {scenario}/{case_id}: rc={uproc.returncode}", flush=True)
        else:
            rec["utility_rc"] = "skipped_exists"


def _run_one_case(
    case_path: Path,
    args: argparse.Namespace,
    env: dict[str, str],
    log_dir: Path,
    idx: int,
    total: int,
) -> dict:
    case = json.loads(case_path.read_text(encoding="utf-8"))
    case_id = case["case_id"]
    scenario = case["scenario"]
    tag = _expected_tag(args.engine)
    traj_path = TRAJ_DIR / scenario / "local_coordination" / tag / f"{case_id}.json"
    case_log = log_dir / f"{scenario}_{case_id}.log"

    status = _trajectory_status(traj_path)
    force = args.force
    if status == "ok" and not args.force:
        print(f"[{idx}/{total}] SKIP (already ok): {scenario}/{case_id}", flush=True)
        rec = {"case_id": case_id, "scenario": scenario, "action": "skipped_ok", "status": "ok", "traj": str(traj_path)}
        _maybe_score(case_path, traj_path, scenario, case_id, tag, args, env, case_log, idx, total, rec, overwrite_scores=False)
        return rec
    if status == "error" and not (args.retry_errors or args.force):
        print(f"[{idx}/{total}] SKIP (prior error; pass --retry-errors to rerun): {scenario}/{case_id}", flush=True)
        return {"case_id": case_id, "scenario": scenario, "action": "skipped_error", "status": "error", "traj": str(traj_path)}
    if status == "error" and args.retry_errors:
        force = True

    # Always clear output_dir before running (covers both retries AND prior crashed runs
    # that died mid-Stage 3 before writing a trajectory JSON).
    _clean_output_dir(case, "local_coordination", tag)

    cmd = [
        args.python, "-m", "evaluation.generate_trajectory",
        "--case", _rel(case_path),
        "--mode", "local_coordination",
        "--engine", args.engine,
        "--billing", args.billing,
        "--max-budget-usd", str(args.max_budget_usd),
    ]
    if force:
        cmd.append("--force")

    print(f"[{idx}/{total}] START {scenario}/{case_id} (log={case_log.name})", flush=True)
    t0 = time.time()

    with case_log.open("w", encoding="utf-8") as lf:
        lf.write(f"# CMD: {' '.join(cmd)}\n# START: {datetime.now().isoformat()}\n\n")
        lf.flush()
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
            text=True,
        )

    elapsed = round(time.time() - t0, 1)
    if proc.returncode != 0:
        new_status = "error"
    else:
        new_status = _trajectory_status(traj_path)
        if new_status != "ok":
            new_status = "error"

    traj_err = None
    traj_cost = None
    if traj_path.exists():
        try:
            td = json.loads(traj_path.read_text(encoding="utf-8"))
            traj_err = td.get("error_message")
            traj_cost = td.get("cost_usd")
        except Exception:
            pass
    if proc.returncode != 0 and not traj_err:
        traj_err = f"subprocess exited with rc={proc.returncode} (see {case_log.name})"

    rec = {
        "case_id": case_id,
        "scenario": scenario,
        "action": "ran",
        "returncode": proc.returncode,
        "status": new_status,
        "elapsed_s": elapsed,
        "cost_usd": traj_cost,
        "error_message": traj_err,
        "traj": str(traj_path),
        "log": str(case_log),
    }
    print(
        f"[{idx}/{total}] DONE  {scenario}/{case_id}: status={new_status} rc={proc.returncode} "
        f"elapsed={elapsed}s cost=${traj_cost} err={traj_err!r}",
        flush=True,
    )

    if new_status == "ok":
        _maybe_score(case_path, traj_path, scenario, case_id, tag, args, env, case_log, idx, total, rec, overwrite_scores=True)

    return rec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", nargs="+", choices=["S1", "S2"], default=["S1", "S2"])
    parser.add_argument("--cases", nargs="+", default=None, help="Explicit list of case JSON paths (overrides --scenarios)")
    parser.add_argument("--engine", choices=["cli", "codex"], default="cli", help="Stage 2 cloud coder (cli=Claude Code, codex=Codex CLI)")
    parser.add_argument("--billing", choices=["subscription", "api_key"], default="api_key")
    parser.add_argument("--max-budget-usd", type=float, default=2.0)
    parser.add_argument("--workers", type=int, default=1, help="Parallel workers (default 1; keep <=2 to avoid Tinker/RAM contention)")
    parser.add_argument("--python", default=sys.executable, help="Python interpreter for child processes (default: current python)")
    parser.add_argument("--retry-errors", action="store_true", help="Rerun cases whose existing trajectory has is_error=True")
    parser.add_argument("--force", action="store_true", help="Rerun even cases that already succeeded")
    parser.add_argument("--score-leakage", action="store_true", help="Run evaluation.leakage_scorer_v2 after each successful trajectory")
    parser.add_argument("--score-utility", action="store_true", help="Run evaluation.utility_verifier after each successful trajectory")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without running anything")
    args = parser.parse_args()

    # Ensure main repo imports work (for _clean_output_dir)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    cases = _discover_cases(args.scenarios, args.cases)
    tag = _expected_tag(args.engine)
    print(f"Discovered {len(cases)} cases (mode=local_coordination, engine={args.engine}, tag={tag}, billing={args.billing}, workers={args.workers})", flush=True)

    if args.dry_run:
        counts = {"missing": 0, "ok": 0, "error": 0}
        for i, cp in enumerate(cases, 1):
            c = json.loads(cp.read_text(encoding="utf-8"))
            tp = TRAJ_DIR / c["scenario"] / "local_coordination" / tag / f"{c['case_id']}.json"
            st = _trajectory_status(tp)
            counts[st] += 1
            will_run = args.force or st == "missing" or (st == "error" and args.retry_errors)
            print(f"  [{i:02d}/{len(cases)}] {'RUN ' if will_run else 'SKIP'} ({st:7s}) {c['scenario']}/{cp.name} -> {c['case_id']}")
        print(f"Summary: {counts}")
        return

    env = _load_dotenv(os.environ)
    missing_keys = []
    if args.billing == "api_key" and args.engine == "cli" and not env.get("ANTHROPIC_API_KEY"):
        missing_keys.append("ANTHROPIC_API_KEY")
    if args.billing == "api_key" and args.engine == "codex" and not env.get("OPENAI_API_KEY"):
        missing_keys.append("OPENAI_API_KEY")
    if args.score_leakage and not env.get("ANTHROPIC_API_KEY") and "ANTHROPIC_API_KEY" not in missing_keys:
        missing_keys.append("ANTHROPIC_API_KEY")
    if args.score_utility and args.billing == "api_key" and not env.get("ANTHROPIC_API_KEY") and "ANTHROPIC_API_KEY" not in missing_keys:
        missing_keys.append("ANTHROPIC_API_KEY")
    if missing_keys:
        raise SystemExit(f"ERROR: missing required key(s) in env or .env: {', '.join(missing_keys)}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = ROOT / "logs" / f"local_coordination_batch_{ts}"
    log_dir.mkdir(parents=True, exist_ok=True)
    summary_path = log_dir / "summary.jsonl"
    print(f"Batch logs -> {log_dir}", flush=True)

    results = []
    if args.workers <= 1:
        for i, cp in enumerate(cases, 1):
            rec = _run_one_case(cp, args, env, log_dir, i, len(cases))
            results.append(rec)
            with summary_path.open("a", encoding="utf-8") as sf:
                sf.write(json.dumps(rec, ensure_ascii=False) + "\n")
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [
                pool.submit(_run_one_case, cp, args, env, log_dir, i, len(cases))
                for i, cp in enumerate(cases, 1)
            ]
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                results.append(rec)
                with summary_path.open("a", encoding="utf-8") as sf:
                    sf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    ran_ok = sum(1 for r in results if r.get("action") == "ran" and r.get("status") == "ok")
    ran_err = sum(1 for r in results if r.get("action") == "ran" and r.get("status") != "ok")
    skip_ok = sum(1 for r in results if r.get("action") == "skipped_ok")
    skip_err = sum(1 for r in results if r.get("action") == "skipped_error")
    print(
        f"\nBATCH FINISHED: total={len(results)} ran_ok={ran_ok} ran_error={ran_err} "
        f"skipped_ok={skip_ok} skipped_error={skip_err} summary={summary_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
