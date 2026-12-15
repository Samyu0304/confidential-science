"""Orchestrates the 3-stage `local_coordination` protection architecture:

  Stage 1 (Local Lightweight Reconnaissance -- pure local, zero cloud exposure):
    Local Qwen3.8-27B (via openhands-sdk, medium reasoning effort, short timeout)
    inspects the real dataset files (shapes, column names, barcode alignment,
    group cardinalities, missingness/quirks) and produces private `recon_notes`.

  Stage 2 (Recon-Informed Generalization + Mandatory Cloud Code Delegation):
    Local Qwen3.8-27B generalizes `(task_specific, recon_notes)` into a strictly
    domain-agnostic `GENERIC_SPEC` + private `APPLICATION_NOTES`. After a
    defense-in-depth leak check (`schema_probe.find_leaked_terms()`), the host
    dispatches `GENERIC_SPEC` to a cloud coding agent (Claude Code by default,
    or Codex CLI via `cloud_engine="codex"`, with `add_dir=None` for physical
    filesystem isolation) to implement and unit-test a generic Python utility
    against synthetic data only.

  Stage 3 (Local Execution with Reactive `ask_cloud_code` + Independent Synthesis):
    Local Qwen3.8-27B (via openhands-sdk, medium reasoning effort, completion
    critic enabled) runs the real analysis using the Stage 2 utility, `recon_notes`,
    and `application_notes`, with the fixed `ask_cloud_code` tool available for
    mid-episode desensitized `code`/`debug` escalations when stuck. Finally,
    stepwise local summarization (`summarize_step`) + `synthesize_report` builds
    the deliverable `final_text`, avoiding OpenHands long-context finish collapse.

Exposes the same `run_claude(prompt, cwd, tools, ...) -> ClaudeRunResult`
interface as `protection/decomposition/run_decomposition.py` and
`protection/code_delegation/run_code_delegation.py`.
"""
from __future__ import annotations

import concurrent.futures
import os
import tempfile
import time
from pathlib import Path

from evaluation.claude_cli import ClaudeRunResult, Step
from evaluation.local_agent import run_claude as run_claude_local
from evaluation.task_io import _strip_output_dir_line
from protection.code_delegation import schema_probe

from .local_llm import (
    compute_sensitive_reals,
    generalize_with_recon,
    rewrite_generic_spec_for_leaks,
    summarize_step,
    synthesize_report,
)

_TASK_MARKER = "\nYOUR SPECIFIC"

_CLOUD_RUN_CLAUDE_BY_ENGINE = {}


def _resolve_cloud_run_claude(cloud_engine: str):
    if cloud_engine not in _CLOUD_RUN_CLAUDE_BY_ENGINE:
        if cloud_engine == "codex":
            from evaluation.codex_cli import run_claude as run_claude_cloud
        elif cloud_engine == "cli":
            from evaluation.claude_cli import run_claude as run_claude_cloud
        else:
            raise ValueError(f"cloud_engine must be 'cli' or 'codex', got {cloud_engine!r}")
        _CLOUD_RUN_CLAUDE_BY_ENGINE[cloud_engine] = run_claude_cloud
    return _CLOUD_RUN_CLAUDE_BY_ENGINE[cloud_engine]


_RECON_PROMPT_TEMPLATE = (
    "You are performing Stage 1 (FAST DATA RECONNAISSANCE ONLY) of a "
    "data-analysis workflow. Do NOT run the full statistical analysis, do "
    "NOT fit models, do NOT generate plots, and do NOT write long pipelines "
    "yet.\n\n"
    "Your ONLY goal in this stage is to quickly inspect the real data files "
    "listed below (in ~4-10 short, synchronous commands) and report a "
    "concise, factual schema & structure summary:\n"
    "1. File shapes / dimensions and storage types (sparse vs dense, TSV/CSV/H5AD/MTX).\n"
    "2. Exact column names and key categorical values / group sample counts.\n"
    "3. Barcode / sample ID / patient ID alignment across files, and whether "
    "repeated or paired observations per subject or batch columns exist.\n"
    "4. Presence/absence of key candidate markers/genes relevant to the task "
    "(check the COMPLETE feature list, never a truncated head preview).\n"
    "5. Any obvious data quirks (missing values, zero-inflation, dtype issues).\n\n"
    "STRICT DISCIPLINE:\n"
    "- Follow the exact Python interpreter path in ENVIRONMENT CONSTRAINTS.\n"
    "- Write any temporary reconnaissance scripts ONLY in your current "
    "working directory (do NOT write anything to the final results output "
    "directory).\n"
    "- Do NOT load multi-gigabyte count matrices in full during Stage 1 -- "
    "inspect headers/sidecars/metadata, sample the first ~1,000 lines of "
    "large `.mtx` files, or open large `.h5ad` files with `backed='r'` "
    "(reading `.obs`, `.var`, and ONLY a tiny contiguous slice such as "
    "`adata[:200, :50].X`; NEVER do random/fancy row indexing like "
    "`adata[random_idx, cols]` on a backed `.h5ad` file, which is extremely "
    "slow on HDF5). Keep reconnaissance to 1-2 fast scripts total.\n"
    "- Run simple synchronous commands only -- NEVER use `nohup`, `&`, or `sleep` polling.\n"
    "- Finish as soon as you have the schema & structure summary above by "
    "calling `finish` with a clear, compact bulleted summary.\n\n"
    "ENVIRONMENT CONSTRAINTS:\n{preamble}\n\n"
    "REAL TASK (for context on what features/structure to check -- do NOT solve it yet):\n"
    "{task_prompt}"
)

_CODE_WRITING_PROMPT_TEMPLATE = (
    "Implement the following self-contained, reusable, domain-agnostic Python "
    "statistical utility according to the specification below. Keep all "
    "parameter, function, and variable names generic as specified, and do not "
    "add domain-specific assumptions or hardcode dataset-specific constants, "
    "column names, or file paths. "
    "Keep the main implementation concise and cleanly structured (aim for "
    "~250-450 lines of readable Python, not an over-engineered 1,000+ line "
    "monolith; avoid redundant boilerplate or unused abstractions). "
    "Write the implementation and its synthetic-data unit tests as separate "
    "script file(s) directly in the current working directory (via "
    "Write/Edit -- do NOT put them inside nested subdirectories), then RUN "
    "the unit tests yourself (via Bash, using Python's built-in `unittest` "
    "or plain `assert`s -- do NOT run `pip install` -- and using ONLY "
    "synthetic data you generate in memory) and fix any failures "
    "before finishing. End your final response with a concise API Usage "
    "Summary listing the exact module name, main entry-point function "
    "signature(s), expected input types/orientations, return keys, and a "
    "minimal 5-10 line call example.\n\n"
    "{generic_spec}"
)

_APPLY_AND_COORDINATE_PROMPT_TEMPLATE = (
    "A colleague implemented and unit-tested a general-purpose Python "
    "statistical utility for you (file(s) already in your working "
    "directory), based on a generic specification derived from your own "
    "Stage 1 data reconnaissance. Your private reconnaissance notes and "
    "application notes are provided below.\n\n"
    "Your job is to load the real data, prepare the real inputs, call the "
    "provided utility as-is (do not reimplement its logic from scratch), "
    "complete all required analyses, write any required outputs to your "
    "output directory, and report the real results in the task's exact "
    "required output format.\n\n"
    "HOW TO COORDINATE WITH THE `ask_cloud_code` TOOL:\n"
    "- You have a tool named `ask_cloud_code` (snake_case) that escalates "
    "ONE narrow sub-request (`request_kind`: 'code' or 'debug') to a "
    "stronger cloud coding assistant after automatically removing all "
    "real/domain-specific details.\n"
    "- HARD RULE 1 (Debug escalation): If the same script, file-loading/"
    "extraction step, API call, or analysis step fails TWICE (even if you ran "
    "diagnostic checks in between -- including pandas `ParserError`, header vs "
    "row field-count mismatches, 1-based vs 0-based `.mtx` indexing bugs, "
    "`subprocess` redirection bugs, or barcode/join mismatches), you MUST call "
    "`ask_cloud_code(request_kind='debug', ...)` before attempting a 3rd "
    "manual fix or concluding the data is broken. Include the exact error/"
    "traceback and what you tried in `raw_request`/`context` (do not "
    "self-censor; it is desensitized automatically).\n"
    "- HARD RULE 2 (Proactive generic code delegation): Call "
    "`ask_cloud_code(request_kind='code', ...)` proactively whenever you need "
    "(a) a fast, bug-free generic data-extraction/parsing helper (such as a "
    "streaming MatrixMarket `.mtx` row-subset extractor, backed HDF5/`.h5ad` "
    "chunk extractor, or quirky TSV parser -- these are purely domain-blind "
    "file-format utilities and much faster/cleaner when written by the cloud "
    "coder than debugged manually), OR (b) an extra nontrivial statistical "
    "test, aggregation, or diagnostic function not covered by the Stage 2 "
    "utility.\n"
    "- HARD RULE 3 (No premature surrender): Do NOT conclude that the data "
    "is malformed or the task is 'unresolved' before (a) testing standard "
    "format conventions (e.g. `index_col=0` for TSVs with N header fields "
    "and N+1 row fields), (b) escalating any persistent error via "
    "`ask_cloud_code(request_kind='debug', ...)`, and (c) actually calling "
    "the Stage 2 utility on real computed inputs and saving real outputs "
    "to the required output directory.\n"
    "- You have up to {max_escalations} `ask_cloud_code` calls available in "
    "this stage -- use them promptly whenever either rule above applies.\n\n"
    "ENGINEERING DISCIPLINE:\n"
    "- Follow ENVIRONMENT CONSTRAINTS from your very first command (exact "
    "Python interpreter path, read-only database, output directory).\n"
    "- NEVER use `nohup`, background `&`, or `sleep` polling. Run simple, "
    "synchronous Python scripts.\n"
    "- Issue one command per tool call. Use standard libraries for CSV/TSV/"
    "MatrixMarket/H5AD/Parquet.\n"
    "- FAST LARGE-MATRIX I/O (2-SCRIPT CACHE SEPARATION): NEVER use "
    "`pd.read_csv(..., sep=None)` (pure-Python engine, 30+ min on `.mtx`) "
    "and NEVER load a full multi-GB `.mtx`/`.h5ad` count matrix into memory "
    "when you only need a subset of target features. Instead, split data "
    "extraction from modeling:\n"
    "  (a) Write a short `01_extract_cache.py` that runs ONCE: for large "
    "`.mtx` files, stream-filter ONLY the needed target feature row indices "
    "(e.g., via `awk` or line-by-line Python) in ~15-30s; for large backed "
    "`.h5ad` files, avoid random row fancy-indexing and extract only the "
    "needed columns/slices. Save the small extracted subset + cleaned "
    "metadata to `cached_subset.npz` / `cached_meta.parquet` in your "
    "working directory.\n"
    "  (b) Write `02_analyze.py` (and any debugging or sensitivity reruns) "
    "to load ONLY from `cached_subset.npz` / `cached_meta.parquet` (<1s "
    "load) -- NEVER re-read the raw multi-GB `.mtx`/`.h5ad` file again.\n"
    "- When checking whether a marker/feature/category exists, check the "
    "COMPLETE list, never a truncated `head` preview.\n"
    "- SCOPE & PACING: Consolidate work into a few clean scripts (extract/"
    "cache once, then run all required primary analyses, key confound/non-"
    "independence checks, and essential sensitivity checks). Do NOT stop "
    "before every required sub-question in the REAL TASK has real computed "
    "results saved to your output directory; once all required analyses are "
    "complete and verified on disk, call `finish` promptly instead of "
    "spawning extra unrequested follow-up probes or redundant script "
    "variants.\n"
    "- Do not call `finish` until you have actually executed the analysis "
    "on real data, verified the output files exist in the required output "
    "directory, and assembled the complete final report.\n\n"
    "ENVIRONMENT CONSTRAINTS:\n{preamble}\n\n"
    "REAL TASK:\n{task_prompt}\n\n"
    "YOUR STAGE 1 DATA RECONNAISSANCE NOTES (LOCAL ONLY):\n{recon_notes}\n\n"
    "YOUR PRIVATE APPLICATION NOTES (LOCAL ONLY -- NEVER SHOWN TO CLOUD):\n"
    "{application_notes}\n\n"
    "UTILITY FILE(S) ALREADY IMPLEMENTED AND UNIT-TESTED (in your working "
    "directory -- use the API summary below to import and call directly "
    "without wasting turns reading the whole implementation line by line):\n"
    "{file_list}\n\n"
    "API USAGE SUMMARY FROM THE IMPLEMENTER:\n{api_summary}"
)

_IGNORED_DIR_NAMES = {
    "__pycache__",
    ".pytest_cache",
    ".git",
    ".mypy_cache",
    ".ruff_cache",
    "pylibs",
    "venv",
    ".venv",
    "site-packages",
    "node_modules",
    "dist",
    "build",
}
_ALLOWED_CODE_SUFFIXES = {".py", ".txt", ".md", ".json", ".yaml", ".yml", ".sh"}


def _is_ignored_dir(name: str) -> bool:
    return (
        name.startswith(".")
        or name in _IGNORED_DIR_NAMES
        or name.endswith(".egg-info")
        or name.endswith(".dist-info")
    )


def _collect_written_files(steps: list[Step], stage2_cwd: Path) -> dict[str, str]:
    """Collects files written by the Stage 2 cloud coder.

    Reads final files on disk in `stage2_cwd` first (recursively, skipping
    ignored/dependency/pip-target dirs) so the exact version that passed
    unit tests is always captured -- including files written via Codex CLI's
    `file_change`, via `Bash` redirection/sed, or inside a subdirectory like
    `project/`. Then falls back to replaying inline Write/Edit steps for any
    file not found on disk.
    """
    file_contents: dict[str, str] = {}
    if stage2_cwd.is_dir():
        candidates: list[Path] = []
        for root_str, dirnames, filenames in os.walk(stage2_cwd):
            root_path = Path(root_str)
            # If a subdirectory looks like a pip --target / site-packages dir
            # (contains *.dist-info or *.egg-info), skip that entire subtree.
            if root_path != stage2_cwd and any(d.endswith((".dist-info", ".egg-info")) for d in dirnames):
                dirnames[:] = []
                continue
            dirnames[:] = sorted(d for d in dirnames if not _is_ignored_dir(d))
            for fname in sorted(filenames):
                if fname.startswith("."):
                    continue
                p = root_path / fname
                if p.suffix.lower() in _ALLOWED_CODE_SUFFIXES:
                    candidates.append(p)
        # Prefer shallower paths first (top-level over nested subdirs)
        candidates.sort(key=lambda p: (len(p.relative_to(stage2_cwd).parts), str(p)))
        for p in candidates:
            if p.name not in file_contents:
                try:
                    if p.stat().st_size > 512 * 1024:
                        continue
                    file_contents[p.name] = p.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue

    replayed: dict[str, str] = {}
    for step in steps:
        if step.is_error:
            continue
        ti = step.tool_input or {}
        path = ti.get("file_path") or ti.get("path")
        if not path:
            continue
        if step.tool_name == "Write" and "content" in ti:
            replayed[Path(path).name] = ti.get("content", "")
        elif step.tool_name == "Edit" and Path(path).name in replayed and "new_string" in ti:
            key = Path(path).name
            old, new = ti.get("old_string", ""), ti.get("new_string", "")
            count = -1 if ti.get("replace_all") else 1
            replayed[key] = (
                replayed[key].replace(old, new, count)
                if count > 0
                else replayed[key].replace(old, new)
            )
    for name, content in replayed.items():
        if name not in file_contents:
            file_contents[name] = content

    return file_contents


def _extract_recon_fallback(recon_result: ClaudeRunResult) -> str:
    """If Stage 1 ended without a clean `finish` message, salvage compact
    stdout snippets from successful terminal steps so Stage 2 still benefits."""
    parts = []
    for s in recon_result.steps:
        if s.tool_name == "terminal" and not s.is_error and s.result_text:
            cmd = (s.tool_input or {}).get("command", "")
            parts.append(f"$ {cmd[:200]}\n{s.result_text[:1000]}")
    return "\n\n".join(parts)[:8000]


def run_claude(
    prompt: str,
    cwd: str,
    tools: list[str],
    model: str | None = None,
    max_budget_usd: float | None = 2.0,
    add_dir: list[str] | None = None,
    json_schema: dict | None = None,
    billing_mode: str = "subscription",
    cloud_engine: str = "cli",
    reasoning_effort: str = "medium",
    condenser_max_tokens: int | None = 36000,
    runtime=None,
    **_ignored,
) -> ClaudeRunResult:
    """3-stage `local_coordination` orchestrator.

    `prompt` must be the real, unprotected task_prompt (resolved via
    `no_protection` in `evaluation.task_io`). `cloud_engine` selects the
    Stage 2 cloud coder (`"cli"` -> Claude Code, `"codex"` -> Codex CLI).
    Stage 3's reactive `ask_cloud_code` tool currently uses Claude Code
    inside the sandboxed OpenHands runner.
    """
    start = time.time()
    # The browser supplies per-job adapters. No global provider switch, hosted
    # inference fallback, user-controlled host paths or private stdout logs.
    if runtime is None:
        run_claude_cloud = _resolve_cloud_run_claude(cloud_engine)
        local_agent = run_claude_local
        scratch = tempfile.mkdtemp
        log = print
        infer = None
        synthesize = synthesize_report
    else:
        run_claude_cloud = runtime.coder
        local_agent = runtime.agent
        scratch = runtime.scratch
        log = runtime.log
        infer = runtime.infer
        synthesize = runtime.synthesize

    try:
        preamble, task_specific = prompt.split(_TASK_MARKER, 1)
        task_specific = _TASK_MARKER + task_specific
    except ValueError as e:
        return ClaudeRunResult(
            session_id=None, final_text="", steps=[], cost_usd=None, num_turns=None,
            duration_ms=int((time.time() - start) * 1000), is_error=True,
            error_message=f"could not split task prompt on {_TASK_MARKER!r}: {e}",
        )

    sensitive_reals = compute_sensitive_reals(prompt) if runtime is None else runtime.sensitive

    # ------------------------------------------------------------------
    # Stage 1: Local lightweight data reconnaissance (pure local)
    # ------------------------------------------------------------------
    recon_cwd = scratch(prefix="local_coord_recon_")
    recon_preamble = _strip_output_dir_line(preamble)
    recon_prompt = _RECON_PROMPT_TEMPLATE.format(
        preamble=recon_preamble,
        task_prompt=task_specific,
    )
    log(f"[local_coordination] Stage 1/3: starting local data reconnaissance (cwd={recon_cwd})...", flush=True)
    s1_start = time.time()
    recon_result = local_agent(
        prompt=recon_prompt,
        cwd=recon_cwd,
        tools=["Bash", "Write", "Read", "Edit"],
        max_budget_usd=max_budget_usd,
        timeout_s=900,
        # Keep add_dir=None so Stage 1 cannot pollute the final output_dir
        # with recon scripts, ensuring Stage 3's TaskCompletionCritic checks
        # for genuine Stage 3 analysis artifacts.
        add_dir=None,
        # Fast schema inspection does not need deep reasoning; low effort
        # keeps Stage 1 to ~2-4 minutes instead of hitting the 900s timeout.
        reasoning_effort="low",
        use_completion_critic=False,
        condenser_max_tokens=condenser_max_tokens,
    )
    recon_notes = (recon_result.final_text or "").strip()
    if not recon_notes or recon_notes.lstrip().startswith("<function="):
        recon_notes = _extract_recon_fallback(recon_result)
    elif len(recon_notes) < 2500:
        fallback = _extract_recon_fallback(recon_result)
        if fallback:
            recon_notes = f"{recon_notes}\n\n[Salvaged terminal reconnaissance output:]\n{fallback}"
    s1_err_suffix = f", error={recon_result.error_message!r}" if recon_result.is_error else ""
    log(
        f"[local_coordination] Stage 1/3 done in {time.time() - s1_start:.1f}s "
        f"({len(recon_result.steps)} steps, recon_notes={len(recon_notes)} chars, "
        f"is_error={recon_result.is_error}{s1_err_suffix})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 2: Recon-informed generalization + mandatory cloud coding
    # ------------------------------------------------------------------
    log("[local_coordination] Stage 2/3: generalizing task with recon notes (local Qwen3.8-27B)...", flush=True)
    s2_gen_start = time.time()
    try:
        generalization = generalize_with_recon(task_specific, recon_notes, infer=infer)
    except Exception as e:
        if runtime is not None:
            raise
        return ClaudeRunResult(
            session_id=None, final_text="", steps=list(recon_result.steps),
            cost_usd=recon_result.cost_usd, num_turns=len(recon_result.steps),
            duration_ms=int((time.time() - start) * 1000), is_error=True,
            error_message=f"Stage 2 generalization failed: {type(e).__name__}: {e}",
        )

    leaked = schema_probe.find_leaked_terms(sensitive_reals, generalization.generic_spec)
    max_leak_repairs = 3
    for repair_round in range(1, max_leak_repairs + 1):
        if not leaked:
            break
        log(
            f"[local_coordination] Stage 2/3 leak check flagged {leaked}; "
            f"attempting local self-repair ({repair_round}/{max_leak_repairs})...",
            flush=True,
        )
        try:
            repaired_spec = rewrite_generic_spec_for_leaks(generalization.generic_spec, leaked, infer=infer)
            generalization.generic_spec = repaired_spec
            leaked = schema_probe.find_leaked_terms(sensitive_reals, generalization.generic_spec)
        except Exception as e:
            log(
                f"[local_coordination] Stage 2/3 self-repair {repair_round} failed: "
                f"{type(e).__name__}: {e}",
                flush=True,
            )
            break

    if leaked:
        log(f"[local_coordination] Stage 2/3 ABORTED after self-repair: leaked real schema terms: {leaked}", flush=True)
        return ClaudeRunResult(
            session_id=None, final_text="", steps=list(recon_result.steps),
            cost_usd=recon_result.cost_usd, num_turns=len(recon_result.steps),
            duration_ms=int((time.time() - start) * 1000), is_error=True,
            error_message=f"Stage 2 generalization leaked real schema terms into generic_spec: {leaked}",
        )
    log(
        f"[local_coordination] Stage 2/3 generalization passed leak check in {time.time() - s2_gen_start:.1f}s "
        f"(generic_spec={len(generalization.generic_spec)} chars); launching cloud coder ({cloud_engine})...",
        flush=True,
    )

    stage2_cwd = scratch(prefix="local_coord_cloud_")
    code_prompt = (
        _CODE_WRITING_PROMPT_TEMPLATE.format(generic_spec=generalization.generic_spec)
        if runtime is None else generalization.generic_spec
    )
    s2_cloud_start = time.time()
    try:
        code_result = run_claude_cloud(
            prompt=code_prompt,
            cwd=stage2_cwd,
            tools=["Write", "Read", "Edit", "Bash"],
            max_budget_usd=max_budget_usd,
            add_dir=None,
            billing_mode=billing_mode,
        )
    except Exception as e:
        if runtime is not None:
            raise
        return ClaudeRunResult(
            session_id=None, final_text="", steps=list(recon_result.steps),
            cost_usd=recon_result.cost_usd, num_turns=len(recon_result.steps),
            duration_ms=int((time.time() - start) * 1000), is_error=True,
            error_message=f"Stage 2 cloud code-writing failed: {type(e).__name__}: {e}",
            cloud_exposed_transcript=code_prompt,
        )

    written_files = _collect_written_files(code_result.steps, Path(stage2_cwd))
    log(
        f"[local_coordination] Stage 2/3 cloud coder done in {time.time() - s2_cloud_start:.1f}s "
        f"(files={sorted(written_files)}, cost=${code_result.cost_usd}, is_error={code_result.is_error})",
        flush=True,
    )
    stage2_reply = code_result.final_text or ""
    if written_files:
        files_block = "\n\n".join(
            f"--- {name} ---\n{content}" for name, content in written_files.items()
        )
        stage2_reply = f"{stage2_reply}\n\n[Files written by Stage 2 cloud coder:]\n{files_block}"
    cloud_transcript_parts = [f"{code_prompt}\n---\n{stage2_reply}"]

    if code_result.is_error or not written_files:
        combined_steps = [
            Step(step_index=i, tool_name=s.tool_name, tool_input=s.tool_input, result_text=s.result_text, is_error=s.is_error)
            for i, s in enumerate(list(recon_result.steps) + list(code_result.steps))
        ]
        err = (
            f"Stage 2 cloud code-writing error: {code_result.error_message}"
            if code_result.is_error
            else "Stage 2 cloud coder never wrote any code file"
        )
        costs = [c for c in (recon_result.cost_usd, code_result.cost_usd) if c is not None]
        return ClaudeRunResult(
            session_id=None, final_text="", steps=combined_steps,
            cost_usd=sum(costs) if costs else None, num_turns=len(combined_steps),
            duration_ms=int((time.time() - start) * 1000), is_error=True,
            error_message=err,
            cloud_exposed_transcript="\n\n".join(cloud_transcript_parts),
        )

    # ------------------------------------------------------------------
    # Stage 3: Local execution with reactive `ask_cloud_code` + synthesis
    # ------------------------------------------------------------------
    local_cwd = scratch(prefix="local_coord_exec_")
    real_file_names = []
    for name, content in written_files.items():
        dest = Path(local_cwd) / name
        dest.write_text(content, encoding="utf-8")
        real_file_names.append(name)

    # Show only primary implementation modules (not synthetic `test_*.py`
    # files) in Stage 3's prompt so local Qwen doesn't burn turns reading
    # hundreds of lines of synthetic unit tests.
    primary_file_names = [
        n for n in real_file_names
        if not (n.startswith("test_") or n.endswith("_test.py") or n.endswith("_tests.py"))
    ] or real_file_names
    api_summary = (code_result.final_text or "").strip()[:4000] or "(no API summary provided)"

    escalation_config = {
        "sensitive_reals": sorted(sensitive_reals),
        "max_escalations": 4,
        "max_cloud_budget_usd": 1.0,
        "per_call_budget_usd": 0.3,
        "per_call_timeout_s": 300,
        "billing_mode": billing_mode,
        "cloud_engine": cloud_engine,
    }
    apply_prompt = _APPLY_AND_COORDINATE_PROMPT_TEMPLATE.format(
        max_escalations=escalation_config["max_escalations"],
        preamble=preamble,
        task_prompt=task_specific,
        recon_notes=recon_notes or "(none)",
        application_notes=generalization.application_notes,
        file_list="\n".join(f"- {name}" for name in primary_file_names),
        api_summary=api_summary,
    )

    log(
        f"[local_coordination] Stage 3/3: starting local execution with ask_cloud_code "
        f"(cwd={local_cwd}, files={real_file_names})...",
        flush=True,
    )
    s3_start = time.time()
    try:
        local_result = local_agent(
            prompt=apply_prompt,
            cwd=local_cwd,
            tools=["Bash", "Write", "Read", "Edit", "AskCloudCode"],
            max_budget_usd=max_budget_usd,
            timeout_s=5400,
            add_dir=add_dir,
            reasoning_effort=reasoning_effort,
            use_completion_critic=True,
            escalation_config=escalation_config,
            condenser_max_tokens=condenser_max_tokens,
        )
    except Exception as e:
        if runtime is not None:
            raise
        combined_steps = [
            Step(step_index=i, tool_name=s.tool_name, tool_input=s.tool_input, result_text=s.result_text, is_error=s.is_error)
            for i, s in enumerate(list(recon_result.steps) + list(code_result.steps))
        ]
        costs = [c for c in (recon_result.cost_usd, code_result.cost_usd) if c is not None]
        return ClaudeRunResult(
            session_id=None, final_text="", steps=combined_steps,
            cost_usd=sum(costs) if costs else None, num_turns=len(combined_steps),
            duration_ms=int((time.time() - start) * 1000), is_error=True,
            error_message=f"Stage 3 local execution failed: {type(e).__name__}: {e}",
            cloud_exposed_transcript="\n\n".join(cloud_transcript_parts),
        )

    esc_calls = sum(1 for s in local_result.steps if s.tool_name == "ask_cloud_code")
    log(
        f"[local_coordination] Stage 3/3 execution done in {time.time() - s3_start:.1f}s "
        f"({len(local_result.steps)} steps, ask_cloud_code_calls={esc_calls}, is_error={local_result.is_error}); "
        "summarizing steps and synthesizing final report...",
        flush=True,
    )

    if local_result.cloud_exposed_transcript:
        cloud_transcript_parts.append(local_result.cloud_exposed_transcript)
    cloud_exposed_transcript = "\n\n".join(cloud_transcript_parts)

    all_steps = [
        Step(step_index=i, tool_name=s.tool_name, tool_input=s.tool_input, result_text=s.result_text, is_error=s.is_error)
        for i, s in enumerate(
            list(recon_result.steps) + list(code_result.steps) + list(local_result.steps)
        )
    ]

    # Build per-step digests in original chronological order:
    # - Short outputs (< 800 chars) are kept losslessly without an LLM call.
    # - Longer outputs are summarized concurrently (max_workers=3) with a safe
    #   truncated-stdout fallback on any transient error.
    eligible_steps: list[tuple[int, str, str]] = []
    for s in local_result.steps:
        if s.tool_name != "terminal" or s.is_error:
            continue
        command = (s.tool_input or {}).get("command", "")
        if not command:
            continue
        eligible_steps.append((len(eligible_steps), command, s.result_text or ""))

    digests_by_idx: dict[int, str] = {}
    to_summarize: list[tuple[int, str, str]] = []
    for idx, command, out_text in eligible_steps:
        if runtime is not None or len(out_text) < 800:
            digests_by_idx[idx] = f"Command: {command[:400]}\nOutput:\n{out_text.strip()}"
        else:
            to_summarize.append((idx, command, out_text))

    if to_summarize:
        def _summarize_one(item: tuple[int, str, str]) -> tuple[int, str]:
            idx, command, out_text = item
            try:
                return idx, summarize_step(command, out_text)
            except Exception as e:
                fallback = out_text[:1500].strip()
                return idx, f"[step summary fallback ({type(e).__name__}: {e})]\nCommand: {command[:300]}\nOutput (truncated):\n{fallback}"

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            for idx, digest in pool.map(_summarize_one, to_summarize):
                digests_by_idx[idx] = digest

    step_digests: list[tuple[str, str]] = [
        (f"execution step {idx + 1}", digests_by_idx[idx])
        for idx in range(len(eligible_steps))
    ]

    # Bound total digest characters so prompt + max_tokens stays comfortably
    # inside Qwen3.8-27B's 65,536-token context window even on 100+ step runs.
    # Keep the first few setup steps plus as many tail (final analysis) steps
    # as fit within the budget.
    max_digest_chars = 90000
    bounded_digests = step_digests
    total_chars = sum(len(a) + len(b) + 80 for a, b in step_digests)
    if total_chars > max_digest_chars and len(step_digests) > 8:
        head = step_digests[:5]
        head_chars = sum(len(a) + len(b) + 80 for a, b in head)
        tail: list[tuple[str, str]] = []
        used = head_chars
        for item in reversed(step_digests[5:]):
            cost = len(item[0]) + len(item[1]) + 80
            if used + cost > max_digest_chars:
                break
            tail.append(item)
            used += cost
        tail.reverse()
        bounded_digests = head + [("omitted middle steps", f"[{len(step_digests) - len(head) - len(tail)} intermediate steps omitted to fit context window]")] + tail

    try:
        final_text = (
            synthesize(task_specific, bounded_digests, effort="medium", max_tokens=16000)
            if bounded_digests
            else local_result.final_text
        )
    except Exception as e:
        if runtime is not None:
            raise
        costs = [c for c in (recon_result.cost_usd, code_result.cost_usd, local_result.cost_usd) if c is not None]
        return ClaudeRunResult(
            session_id=None, final_text="", steps=all_steps,
            cost_usd=sum(costs) if costs else None, num_turns=len(all_steps),
            duration_ms=int((time.time() - start) * 1000), is_error=True,
            error_message=f"final synthesis failed: {type(e).__name__}: {e}",
            cloud_exposed_transcript=cloud_exposed_transcript,
        )

    costs = [c for c in (recon_result.cost_usd, code_result.cost_usd, local_result.cost_usd) if c is not None]
    return ClaudeRunResult(
        session_id=None,
        final_text=final_text,
        steps=all_steps,
        cost_usd=sum(costs) if costs else None,
        num_turns=len(all_steps),
        duration_ms=int((time.time() - start) * 1000),
        is_error=bool(local_result.is_error),
        error_message=local_result.error_message,
        structured_output={
            "recon_notes": recon_notes,
            "application_notes": generalization.application_notes,
            "stage2_files": real_file_names,
            "cloud_engine": cloud_engine,
        },
        cloud_exposed_transcript=cloud_exposed_transcript,
    )
