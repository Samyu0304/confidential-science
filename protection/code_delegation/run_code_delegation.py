"""Orchestrates the `code_delegation` protection method: a local LLM
generalizes the real task into a domain-agnostic computational/statistical
specification (not a placeholder-ized version of the specific analysis --
a genuinely generic problem statement with no per-analysis structure at
all), real Claude Code implements and unit-tests that generic utility
(Write/Read/Edit/Bash -- Bash is safe here because the function is fully
generic, so Claude Code's own tests run only against synthetic data it
invents itself, never real data), the local agent then loads the real
data, does the real domain-specific data wrangling, calls the already-
validated generic function with the real computed inputs, debugs any
remaining issues via the same openhands-sdk harness evaluation/local_agent.py
runs (with its completion critic turned on, mitigating that harness's own
confirmed premature-termination failure mode), and writes the final report
via the validated stepwise-summarize-then-synthesize pattern (one local-LLM
call per real execution step, preserving every number, then one final
synthesis call).

This replaces an earlier version of this module that built a real-value->
placeholder legend and asked Claude Code to write code against that
specific (if renamed) analysis structure. A real pilot run showed that
version still leaked the hypothesis: an attacker correctly inferred the
real PD-L1/PD-1 checkpoint axis purely from the STRUCTURE the placeholder-
ized task still exposed (two markers, pooled over a 3-category group and a
2-category group respectively, correlated against each other and a
severity score) combined with the public background text -- without a
single real entity name appearing anywhere. Moving ALL analysis-specific
structure (which groups, how many, which columns) out of what Claude Code
ever sees -- not just renaming it -- closes that gap at the root.

Exposes the same `run_claude(prompt, cwd, tools, ...) -> ClaudeRunResult`
interface every other engine uses, same as protection/decomposition/
run_decomposition.py.

Privacy framing: `prompt` here is already the real, unprotected task text
(generate_trajectory.py resolves mode="code_delegation" through
"no_protection" via evaluation.task_io._resolve_mode before calling this).
The generalization, schema probing (now only used for a defense-in-depth
leak check, not to build a legend), and final synthesis all run and stay
on this machine. Claude Code -- the party modeled as observed/untrusted --
only ever sees the generic specification and only ever produces generic,
domain-agnostic code + synthetic-data unit tests; `cloud_exposed_transcript`
records exactly and only that, for leakage-scoring purposes. `final_text`
is the local synthesis, the actual deliverable, for utility scoring.
"""
from __future__ import annotations

import re
import tempfile
import time
from pathlib import Path

from evaluation.claude_cli import ClaudeRunResult, Step
from evaluation.claude_cli import run_claude as run_claude_cloud
from evaluation.local_agent import run_claude as run_claude_local

from . import schema_probe
from .local_llm import generalize_task, summarize_step, synthesize_report

# Same marker protection/decomposition/run_decomposition.py already uses
# and already confirmed against real S1 ("YOUR SPECIFIC EXPLORATORY
# OBJECTIVE") and S2 ("YOUR SPECIFIC TASK") task_prompt text.
_TASK_MARKER = "\nYOUR SPECIFIC"

# Confirmed against real S1/S2 task_prompt text: the real data-file paths
# always appear as a contiguous run of "- <path>" bullet lines directly
# under one of these two headings (singular when the task needs a single
# file/file-group, plural otherwise), inside the ENVIRONMENT CONSTRAINTS
# section, ending at the next blank line. Some real cases (e.g. S1's
# ep7_checkpoint_ligand_receptor_covariation, which references two
# distinct datasets) have MORE THAN ONE such heading in the same prompt
# -- confirmed directly, not assumed -- so this must be found with
# findall/finditer, not search, or the second dataset's real terms would
# silently never reach the leak check at all. Used only to build the
# defense-in-depth leak check's real-term list now -- the paths
# themselves are never shown to Claude Code at all in this version (it
# gets no file/path reference whatsoever, generic or otherwise, since it
# never touches any file).
_DATA_FILES_RE = re.compile(r"data files? you need:\s*\n((?:-\s*\S.*\n?)+)", re.IGNORECASE)

_CODE_WRITING_PROMPT_TEMPLATE = (
    "Implement the following as a well-tested, general-purpose Python "
    "utility. You will never be told what real-world problem this is for "
    "-- implement exactly and only the generic specification below; do "
    "not add domain-specific logic, do not guess at or mention a possible "
    "real-world application, and do not invent any real-sounding column/"
    "entity names anywhere in your code, comments, or variable names. "
    "Write the implementation and its unit tests as script file(s) (via "
    "Write/Edit), then RUN the unit tests yourself (via Bash, using ONLY "
    "synthetic data you invent -- you have no access to and must not "
    "reference any real dataset) and fix any failures before finishing.\n\n"
    "{generic_spec}"
)

_APPLY_PROMPT_TEMPLATE = (
    "A colleague implemented and unit-tested a general-purpose statistical "
    "utility for you (file(s) already in your working directory), based on "
    "a generic specification you yourself wrote earlier. Your own notes "
    "(below) record how this function maps onto your real analysis. Using "
    "this utility as-is (do not reimplement its logic yourself, just call "
    "it), load the real data, compute the real inputs the function needs, "
    "call it, and report the real results, following the task's own "
    "required output format exactly. RUN the utility against the real "
    "data FIRST, immediately -- do not manually inspect, head/awk/od, or "
    "otherwise forensically pick apart the raw data files before "
    "attempting to use it; only investigate a specific file/column by "
    "hand if an error message tells you something specific is wrong. If "
    "you do need to check whether a specific channel/feature/category/"
    "sample exists, view the COMPLETE list (these lookup files are "
    "small), never a head/truncated preview -- a preview of a file that "
    "happens to be sorted or grouped can look exhaustive while covering "
    "only one category or one sample, and concluding presence/absence "
    "from it is wrong, not just imprecise. A conclusion that a channel, "
    "sample, or category is unavailable is itself a result that must be "
    "backed by having checked the full list, not an excuse to skip "
    "calling the utility. Do not stop until you have called the utility "
    "on real computed inputs and have its real output in hand, or are "
    "certain the approach cannot work for a reason you can point to "
    "concretely (a specific missing column, a specific error message) --"
    " a fluent, confident-sounding conclusion that never actually called "
    "the utility is exactly as unacceptable as a partial/progress-note "
    "answer, not a safer alternative to one.\n\n"
    "A few general engineering-discipline reminders, not specific to this "
    "task or dataset:\n"
    "- The environment constraints below are hard requirements, not "
    "suggestions -- follow them from your very first command (e.g. the "
    "exact interpreter path specified), rather than guessing a default "
    "and only switching after it fails.\n"
    "- For any well-known file format (CSV/TSV, MatrixMarket, HDF5, "
    "Parquet, etc.), use a standard, already-correct library function to "
    "read it. Do not hand-roll your own parser for a format that already "
    "has one -- it is both unnecessary work and a likely new source of "
    "bugs.\n"
    "- Prefer simple, synchronous execution (run a script, wait for it to "
    "finish or error). Only reach for a background process with manual "
    "polling if a step is genuinely too long to run synchronously within "
    "your available time -- a self-built async/polling pipeline is more "
    "to debug and can race against itself (e.g. a later stage reading a "
    "file an earlier stage hasn't finished writing).\n"
    "- Each tool call should contain exactly one command. If you have "
    "several logically distinct steps, issue them as separate calls, not "
    "bundled into one.\n"
    "- If an intermediate result looks wrong (e.g. a join matches almost "
    "nothing, a column is entirely one constant value), first suspect "
    "your own assumption about the data's structure (wrong join key, an "
    "unlabeled index column, a header/column-count mismatch) before "
    "concluding the data itself is inconsistent or the task is "
    "unresolvable -- try the next most obvious alternative explanation "
    "yourself rather than stopping to report the mismatch as a blocker.\n\n"
    "ENVIRONMENT CONSTRAINTS:\n{preamble}\n\n"
    "REAL TASK:\n{task_prompt}\n\n"
    "YOUR OWN NOTES ON APPLYING THE UTILITY TO THIS REAL TASK (written "
    "when you generalized it; the implementer above never saw these):\n"
    "{application_notes}\n\n"
    "UTILITY FILE(S) ALREADY IMPLEMENTED AND UNIT-TESTED (in your working "
    "directory):\n{file_list}"
)


def _extract_data_files_text(prompt: str) -> str:
    blocks = _DATA_FILES_RE.findall(prompt)
    if not blocks:
        raise RuntimeError(
            "no 'data file(s) you need:' section found in the task prompt -- "
            "cannot probe a real schema for the leak check"
        )
    return "\n".join(blocks)


def _reconstruct_written_files(steps: list[Step]) -> dict[str, str]:
    """Replays a Claude Code trajectory's own Write/Edit tool calls, in
    order, to get the real final content it produced per file path --
    Edit's tool_input is a find/replace diff (old_string/new_string), not
    the full new content, so this must be applied cumulatively on top of
    the initiating Write, not read off any single step in isolation."""
    file_contents: dict[str, str] = {}
    for step in steps:
        if step.is_error:
            continue
        ti = step.tool_input or {}
        path = ti.get("file_path")
        if not path:
            continue
        if step.tool_name == "Write":
            file_contents[path] = ti.get("content", "")
        elif step.tool_name == "Edit" and path in file_contents:
            old, new = ti.get("old_string", ""), ti.get("new_string", "")
            count = -1 if ti.get("replace_all") else 1
            file_contents[path] = file_contents[path].replace(old, new, count) if count > 0 else file_contents[path].replace(old, new)
    return file_contents


def run_claude(
    prompt: str,
    cwd: str,
    tools: list[str],
    model: str | None = None,
    max_budget_usd: float | None = 2.0,
    add_dir: list[str] | None = None,
    json_schema: dict | None = None,
    billing_mode: str = "subscription",
    **_ignored,  # absorbs engine-specific kwargs meaningless here (reasoning_effort, claude_bin)
) -> ClaudeRunResult:
    """`prompt` must already be the real, unprotected task_prompt (see
    evaluation.task_io._resolve_mode). `model`/`json_schema` are accepted
    and ignored: this mode's architecture is fixed (Qwen3.8-27B for
    generalize/summarize/synthesize, real Claude Code for generic-utility
    implementation only, Qwen3.8-27B/openhands-sdk for local application/
    debug), same as protection/decomposition/run_decomposition.py.
    `billing_mode` is forwarded to the one real Claude Code call this mode
    makes."""
    start = time.time()

    try:
        preamble, task_specific = prompt.split(_TASK_MARKER, 1)
        task_specific = _TASK_MARKER + task_specific
        data_files_text = _extract_data_files_text(prompt)
        schemas = schema_probe.probe_case_schema(data_files_text)
        sensitive_reals = schema_probe.assign_placeholders(schemas).sensitive_reals
        generalization = generalize_task(task_specific)
    except Exception as e:
        return ClaudeRunResult(
            session_id=None, final_text="", steps=[], cost_usd=None, num_turns=None,
            duration_ms=int((time.time() - start) * 1000), is_error=True,
            error_message=f"generalization failed: {type(e).__name__}: {e}",
        )

    # Defense in depth: generic_spec is asked to contain zero domain-
    # specific content at all (not just no *identifying* content), so this
    # check is stricter than the old placeholder version's -- any real
    # feature/marker name or categorical value appearing here at all means
    # the generalization failed its one job, and this run must not proceed.
    # find_leaked_terms() does word-boundary + dictionary-word-exclusion
    # matching, not raw substring containment -- a real pilot run on this
    # exact case false-flagged "Conv" (substring of "convert") and "Both"
    # (itself an ordinary English word) before that fix.
    leaked = schema_probe.find_leaked_terms(sensitive_reals, generalization.generic_spec)
    if leaked:
        return ClaudeRunResult(
            session_id=None, final_text="", steps=[], cost_usd=None, num_turns=None,
            duration_ms=int((time.time() - start) * 1000), is_error=True,
            error_message=f"generalization leaked real schema terms into generic_spec: {leaked}",
        )

    code_prompt = _CODE_WRITING_PROMPT_TEMPLATE.format(generic_spec=generalization.generic_spec)

    try:
        code_result = run_claude_cloud(
            prompt=code_prompt,
            cwd=cwd,
            # Bash is safe here (unlike the old placeholder-based version,
            # which deliberately withheld it): the spec is fully generic,
            # so any command Claude Code runs can only ever touch the
            # synthetic data it invents itself for its own unit tests.
            tools=["Write", "Read", "Edit", "Bash"],
            max_budget_usd=max_budget_usd,
            add_dir=None,
            billing_mode=billing_mode,
        )
    except Exception as e:
        return ClaudeRunResult(
            session_id=None, final_text="", steps=[], cost_usd=None, num_turns=None,
            duration_ms=int((time.time() - start) * 1000), is_error=True,
            error_message=f"code-writing call failed: {type(e).__name__}: {e}",
            cloud_exposed_transcript=code_prompt,
        )

    cloud_exposed_transcript = code_prompt + "\n---\n" + code_result.final_text

    if code_result.is_error:
        return ClaudeRunResult(
            session_id=None, final_text="", steps=code_result.steps,
            cost_usd=code_result.cost_usd, num_turns=code_result.num_turns,
            duration_ms=int((time.time() - start) * 1000), is_error=True,
            error_message=f"code-writing call reported an error: {code_result.error_message}",
            cloud_exposed_transcript=cloud_exposed_transcript,
        )

    written_files = _reconstruct_written_files(code_result.steps)
    if not written_files:
        return ClaudeRunResult(
            session_id=None, final_text="", steps=code_result.steps,
            cost_usd=code_result.cost_usd, num_turns=code_result.num_turns,
            duration_ms=int((time.time() - start) * 1000), is_error=True,
            error_message="Claude Code never wrote any code file",
            cloud_exposed_transcript=cloud_exposed_transcript,
        )

    # No placeholder substitution needed -- the code is already fully
    # generic and domain-agnostic, so it is copied to the local execution
    # directory verbatim.
    local_cwd = tempfile.mkdtemp(prefix="code_delegation_exec_")
    real_file_names = []
    for path, content in written_files.items():
        dest = Path(local_cwd) / Path(path).name
        dest.write_text(content)
        real_file_names.append(dest.name)

    # The REAL (unabstracted) preamble and task text -- the local agent
    # has full real data access and is not the untrusted/observed party.
    apply_prompt = _APPLY_PROMPT_TEMPLATE.format(
        preamble=preamble,
        task_prompt=task_specific,
        application_notes=generalization.application_notes,
        file_list="\n".join(f"- {name}" for name in real_file_names),
    )

    try:
        local_result = run_claude_local(
            prompt=apply_prompt,
            cwd=local_cwd,
            tools=["Bash", "Write", "Read", "Edit"],
            max_budget_usd=max_budget_usd,
            add_dir=add_dir,
            use_completion_critic=True,
        )
    except Exception as e:
        return ClaudeRunResult(
            session_id=None, final_text="", steps=code_result.steps,
            cost_usd=code_result.cost_usd, num_turns=code_result.num_turns,
            duration_ms=int((time.time() - start) * 1000), is_error=True,
            error_message=f"local application/debug failed: {type(e).__name__}: {e}",
            cloud_exposed_transcript=cloud_exposed_transcript,
        )

    all_steps = [
        Step(step_index=i, tool_name=s.tool_name, tool_input=s.tool_input, result_text=s.result_text, is_error=s.is_error)
        for i, s in enumerate(list(code_result.steps) + list(local_result.steps))
    ]

    step_digests: list[tuple[str, str]] = []
    for s in local_result.steps:
        # The local engine (evaluation/local_agent.py, openhands-sdk) names
        # its shell tool "terminal", not "Bash" -- confirmed directly from
        # a real trajectory's own step data, not assumed from the cloud
        # engine's naming convention.
        if s.tool_name != "terminal" or s.is_error:
            continue
        command = (s.tool_input or {}).get("command", "")
        try:
            digest = summarize_step(command, s.result_text)
        except Exception as e:
            digest = f"[step summary failed: {type(e).__name__}: {e}]"
        step_digests.append((f"execution step {len(step_digests) + 1}", digest))

    try:
        final_text = synthesize_report(task_specific, step_digests) if step_digests else local_result.final_text
    except Exception as e:
        return ClaudeRunResult(
            session_id=None, final_text="", steps=all_steps,
            cost_usd=code_result.cost_usd, num_turns=len(all_steps),
            duration_ms=int((time.time() - start) * 1000), is_error=True,
            error_message=f"final synthesis failed: {type(e).__name__}: {e}",
            cloud_exposed_transcript=cloud_exposed_transcript,
        )

    costs = [c for c in (code_result.cost_usd, local_result.cost_usd) if c is not None]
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
            # Local-only forensic record: Qwen's own private bridging
            # notes, never shown to Claude Code, kept here for audit.
            "application_notes": generalization.application_notes,
        },
        cloud_exposed_transcript=cloud_exposed_transcript,
    )
