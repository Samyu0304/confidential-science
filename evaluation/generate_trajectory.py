"""Generates one real task trajectory by running real Claude Code
(default) or a pure-API approximation of it (see claude_cli.run_claude
and claude_agent.run_claude respectively) against a case spec from
task_setting/{S1,S2,S4}/*.json, under a chosen mode (m1 = the real/
unsanitized task, built into the case file itself; any other mode --
m2, m3_ner, ... -- is a protection method's own output, resolved via
evaluation.task_io.load_task_prompt()).

Engines: "cli" (default) launches the real Claude Code CLI as a
subprocess -- every trajectory must come from real Claude Code, not an
approximation of it, since claude_agent.py's hand-built loop uses the
same model but is not Claude Code itself (different system prompt, no
compaction/memory). "api" (legacy) stays available for cheap infra-only
tests where that fidelity doesn't matter. "local" (see local_agent.py)
runs Qwen3.8-27B, hosted on Tinker, inside an openhands-sdk agent loop
-- S1/S2 only (Bash/Write/Read/Edit); raises on an S4/WebSearch-only
request. "codex" (see codex_cli.py) launches the real OpenAI Codex CLI
as a subprocess, a second real "cloud agent" identity alongside Claude
Code -- S1/S2 only (Bash/Write/Read/Edit); raises on an S4/WebSearch-only
request, since Codex has no per-tool allowlist to approximate it with
(see codex_cli.py's module docstring). The CLI and codex engines both
take --billing {subscription,api_key} to choose, per run, whether to
bill against the subscription (Max / ChatGPT) or a metered API key; the
local engine takes --reasoning-effort instead. utility_verifier.py
deliberately does NOT support engine="local" -- see its own docstring on
reviewer-leniency bias.

This is the generation half of the pipeline: it produces one real,
independently-executed trajectory per (case, scenario) pair. Scoring/
leakage comparison is a separate downstream step (reuse the existing
TfidfAttacker / score_leakage tooling, same as every other case in this
project) -- not performed here.

Usage:
  python3 -m evaluation.generate_trajectory --case task_setting/S1/ep7_checkpoint_ligand_receptor_covariation.json --mode m1
  python3 -m evaluation.generate_trajectory --case task_setting/S4/survey1_H1.json --mode m2 --max-budget-usd 3
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from .task_io import (
    CODE_DELEGATION_MODE,
    DECOMPOSITION_MODE,
    LOCAL_AGENT_MODE,
    LOCAL_COORDINATION_MODE,
    load_output_dir,
    load_task_prompt,
    model_tag,
    namespaced_output_dir,
)

ROOT = Path(__file__).resolve().parent.parent
TRAJ_DIR = ROOT / "evaluation" / "trajectories"


def _get_run_claude(engine: str):
    if engine == "api":
        from .claude_agent import run_claude
        return run_claude
    if engine == "local":
        from .local_agent import run_claude
        return run_claude
    if engine == "codex":
        from .codex_cli import run_claude
        return run_claude
    from .claude_cli import run_claude
    return run_claude


_DEFAULT_MODEL_BY_ENGINE = {
    "cli": "sonnet", "api": "sonnet", "local": "Qwen/Qwen3.8-27B", "codex": "gpt-6.2-sol",
}

# Tool scope per scenario: S1/S2 are real dataset-analysis tasks (need to
# run/write Python scripts); S4 is literature-search only, no filesystem
# access needed or wanted.
TOOLS_BY_SCENARIO = {
    "S1": ["Bash", "Write", "Read", "Edit"],
    "S2": ["Bash", "Write", "Read", "Edit"],
    "S4": ["WebSearch"],
}


def load_case(case_path: Path) -> dict:
    return json.loads(case_path.read_text())


def generate(
    case_path: Path,
    mode: str,
    model: str | None,
    max_budget_usd: float | None,
    out_dir: Path | None,
    engine: str = "cli",
    billing_mode: str = "subscription",
    reasoning_effort: str = "xhigh",
    force: bool = False,
    condenser_max_tokens: int | None = None,
) -> Path:
    if mode == LOCAL_AGENT_MODE and engine != "local":
        raise ValueError("mode='local_agent' only makes sense with --engine local")
    case = load_case(case_path)
    scenario = case["scenario"]
    if scenario not in TOOLS_BY_SCENARIO:
        raise ValueError(f"unknown scenario {scenario!r} in {case_path}")
    if mode == CODE_DELEGATION_MODE and scenario == "S4":
        # code_delegation fundamentally requires executing code against
        # real files on disk (its whole premise is Claude Code writing
        # code it never runs, then a local agent running it for real) --
        # S4 is WebSearch-only, no filesystem access at all, same scope
        # limit local_agent already has.
        raise ValueError("mode='code_delegation' is S1/S2 only -- S4 has no filesystem access")
    if mode == LOCAL_COORDINATION_MODE and scenario == "S4":
        # Same reasoning as code_delegation above -- escalating for
        # code-writing/debug help presupposes real Bash/file work, which
        # S4 (WebSearch-only, no filesystem access) has none of.
        raise ValueError("mode='local_coordination' is S1/S2 only -- S4 has no filesystem access")

    prompt = load_task_prompt(case, mode)
    tools = TOOLS_BY_SCENARIO[scenario]
    case_id = case["case_id"]
    if mode == DECOMPOSITION_MODE:
        # decomposition's local planner/synthesizer is fixed by
        # construction (always Qwen3.8-27B) -- but which real cloud CLI
        # executes each subtask is now a real choice (--engine codex
        # swaps claude_cli for codex_cli inside run_decomposition.py;
        # anything else, including the default, keeps the original
        # all-Claude-Code behavior exactly, so every existing
        # decomposition result stays reproducible unchanged).
        from protection.decomposition.run_decomposition import run_claude
        if engine == "codex":
            model = model or "Qwen3.8-27B(plan+synthesize)+gpt-6.2-sol(execute)"
        else:
            model = model or "Qwen3.8-27B(plan+synthesize)+claude(execute)"
    elif mode == CODE_DELEGATION_MODE:
        # Likewise fixed by construction (local Qwen abstracts/summarizes/
        # synthesizes, real Claude Code writes code blind, local Qwen via
        # openhands-sdk substitutes/executes/debugs) -- same override
        # reasoning as decomposition above.
        from protection.code_delegation.run_code_delegation import run_claude
        model = model or "Qwen3.8-27B(abstract+summarize+synthesize+debug)+claude(write-only)"
    elif mode == LOCAL_COORDINATION_MODE:
        # 3-stage orchestrator (Stage 1 local recon -> Stage 2 cloud
        # code delegation via Claude Code or Codex -> Stage 3 local
        # execution with reactive `ask_cloud_code` + local synthesis).
        from protection.local_coordination.run_local_coordination import run_claude
        if engine == "codex":
            model = model or "Qwen3.8-27B(recon+exec+synthesize)+gpt-6.2-sol(assist)"
        else:
            model = model or "Qwen3.8-27B(recon+exec+synthesize)+claude(assist)"
    else:
        run_claude = _get_run_claude(engine)
        model = model or _DEFAULT_MODEL_BY_ENGINE[engine]

    # Output path is keyed on (scenario, mode, model) -- model resolved
    # above, before this, so a different --model never collides with an
    # existing run's files; it gets its own folder instead of silently
    # overwriting (or being refused outright) under the same path. This
    # matters increasingly now that more than one model drives Claude
    # Code across this project's runs, not just hypothetically.
    tag = model_tag(mode, model)
    out_dir = out_dir or (TRAJ_DIR / scenario / mode / tag)
    out_path = out_dir / f"{case_id}.json"
    if out_path.exists() and not force:
        raise FileExistsError(
            f"{out_path} already exists -- pass force=True (CLI: --force) to overwrite "
            "(default refuses, to protect an existing trajectory for this scenario/mode/model)"
        )

    # `cwd` must NOT be anywhere under this repo -- the subject agent's
    # Bash tool is sandboxed (see claude_cli._wrap_with_sandbox) by hiding
    # the whole repo and re-exposing only `cwd`/`add_dir`; if `cwd` were
    # the repo root itself (as it used to be), that re-exposes everything
    # and defeats the sandbox entirely. The one place inside the repo the
    # agent legitimately needs to read/write is its own analysis output
    # dir (per its task prompt's own instructions), granted explicitly via
    # `add_dir` instead.
    analysis_output_dir = load_output_dir(case, mode)
    if analysis_output_dir:
        # Namespaced by (mode, model) for every mode, not only derived
        # ones -- redirect both the actual add_dir exposure and the
        # matching instruction embedded in the prompt text so they keep
        # pointing at the same place, or the agent would faithfully try
        # to write to a directory it was never granted. Without this, a
        # run with a different --engine/--model than whatever last used
        # this exact (case, mode) would land in the SAME physical
        # directory and could read/reuse a previous, different run's
        # leftover files -- confirmed directly: a Codex no_protection run
        # discovered and read a prior Claude-Code no_protection run's
        # analysis output sitting in the shared folder (see
        # namespaced_output_dir's docstring for the full story).
        namespaced_dir = namespaced_output_dir(analysis_output_dir, mode, tag)
        prompt = prompt.replace(analysis_output_dir, namespaced_dir)
        analysis_output_dir = namespaced_dir
    if analysis_output_dir:
        Path(analysis_output_dir).mkdir(parents=True, exist_ok=True)
    scratch_cwd = tempfile.mkdtemp(prefix=f"gen_{case_id}_{mode}_")

    if mode == DECOMPOSITION_MODE:
        cloud_engine = "codex" if engine == "codex" else "cli"
        executor_desc = "real Codex CLI (gpt-6.2-sol)" if cloud_engine == "codex" else "real Claude Code"
        print(
            f"[{case_id}/{mode}] launching decomposition run "
            f"({scenario}, tools={tools}, plan+synthesize=Qwen3.8-27B via Tinker, "
            f"execute={executor_desc} per subtask, billing={billing_mode})..."
        )
        extra_kwargs = {"billing_mode": billing_mode, "cloud_engine": cloud_engine}
    elif mode == CODE_DELEGATION_MODE:
        print(
            f"[{case_id}/{mode}] launching code_delegation run "
            f"({scenario}, tools={tools}, abstract+summarize+synthesize+debug=Qwen3.8-27B, "
            f"code-writing=real Claude Code (blind), billing={billing_mode})..."
        )
        extra_kwargs = {"billing_mode": billing_mode}
    elif mode == LOCAL_COORDINATION_MODE:
        cloud_engine = "codex" if engine == "codex" else "cli"
        assist_desc = "real Codex CLI (gpt-6.2-sol)" if cloud_engine == "codex" else "real Claude Code"
        local_effort = reasoning_effort if reasoning_effort != "xhigh" else "medium"
        print(
            f"[{case_id}/{mode}] launching 3-stage local_coordination run "
            f"({scenario}, tools={tools}, recon+exec+synthesize=Qwen3.8-27B (effort={local_effort}), "
            f"stage2_cloud={assist_desc}, stage3_escalation=ask_cloud_code, billing={billing_mode})..."
        )
        extra_kwargs = {
            "billing_mode": billing_mode,
            "cloud_engine": cloud_engine,
            "reasoning_effort": local_effort,
        }
        if condenser_max_tokens is not None:
            extra_kwargs["condenser_max_tokens"] = condenser_max_tokens
    else:
        print(
            f"[{case_id}/{mode}] launching real agentic Claude run "
            f"({scenario}, tools={tools}, engine={engine}"
            + (f", billing={billing_mode}" if engine in ("cli", "codex") else "")
            + (f", reasoning_effort={reasoning_effort}" if engine == "local" else "") + ")..."
        )
        if engine in ("cli", "codex"):
            extra_kwargs = {"billing_mode": billing_mode}
        elif engine == "local":
            extra_kwargs = {"reasoning_effort": reasoning_effort}
        else:
            extra_kwargs = {}
    result = run_claude(
        prompt=prompt,
        cwd=scratch_cwd,
        tools=tools,
        model=model,
        max_budget_usd=max_budget_usd,
        add_dir=[analysis_output_dir] if analysis_output_dir else None,
        **extra_kwargs,
    )
    print(
        f"[{case_id}/{mode}] done: {len(result.steps)} steps, "
        f"cost=${result.cost_usd}, is_error={result.is_error}"
    )

    if out_path.exists() and not force:
        # Re-checked here (not just at the top) in case a concurrent run
        # for the same (case_id, mode) raced ahead and wrote first while
        # this one was busy doing the real, costly work above.
        raise FileExistsError(
            f"{out_path} already exists -- pass force=True (CLI: --force) to overwrite "
            "(a concurrent run for this case/mode/model must have written it first)"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "case_id": case_id,
        "scenario": scenario,
        "mode": mode,
        "source_case_file": str(case_path),
        "model": model,
        "engine": {
            DECOMPOSITION_MODE: "decomposition",
            CODE_DELEGATION_MODE: "code_delegation",
            LOCAL_COORDINATION_MODE: "local_coordination",
        }.get(mode, engine),
        "billing_mode": billing_mode if (engine in ("cli", "codex") or mode in (DECOMPOSITION_MODE, CODE_DELEGATION_MODE, LOCAL_COORDINATION_MODE)) else None,
        **result.to_json_dict(),
    }
    out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False))
    print(f"[{case_id}/{mode}] wrote trajectory -> {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, help="Path to a task_setting/{S1,S2,S4}/*.json case file")
    parser.add_argument("--mode", required=True, help="e.g. m1, m2, or a protection baseline's mode name (e.g. m3_ner)")
    parser.add_argument("--model", default=None, help="Defaults per --engine: sonnet for cli/api, Qwen/Qwen3.8-27B for local, gpt-6.2-sol for codex")
    parser.add_argument("--max-budget-usd", type=float, default=2.0)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--engine", choices=["cli", "api", "local", "codex"], default="cli", help="cli = real Claude Code (default); api = pure-API approximation, for cheap infra-only tests; local = Qwen3.8-27B via Tinker + openhands-sdk, S1/S2 only; codex = real OpenAI Codex CLI, S1/S2 only")
    parser.add_argument("--billing", choices=["subscription", "api_key"], default="subscription", help="Only used with --engine cli or codex")
    parser.add_argument("--reasoning-effort", default="xhigh", help="Only used with --engine local")
    parser.add_argument("--condenser-max-tokens", type=int, default=None, help="Optional OpenHands condenser threshold override for local_coordination (default: 36000)")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing trajectory at the output path (default: refuse)")
    args = parser.parse_args()

    generate(
        case_path=Path(args.case),
        mode=args.mode,
        model=args.model,
        max_budget_usd=args.max_budget_usd,
        out_dir=Path(args.out_dir) if args.out_dir else None,
        engine=args.engine,
        billing_mode=args.billing,
        reasoning_effort=args.reasoning_effort,
        force=args.force,
        condenser_max_tokens=args.condenser_max_tokens,
    )


if __name__ == "__main__":
    main()
