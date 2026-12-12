"""Agentic utility verifier: scores task-completion quality (as opposed to
leakage, which TfidfAttacker already handles) for a generated trajectory
(evaluation/generate_trajectory.py output), comparably across S1/S2/S4 and
across the M1 (real) / M2 (sanitized) privacy scenarios.

Design (independent verifier):

- Two-tier, FrontierPhysics-style scoring (arXiv:2611.06910): BLOCKERS are
  a binary hard gate (any failure -> overall_score = 0, no partial credit
  for a wrong analysis just because it's well-written); NON-BLOCKERS are
  0/1/2 qualitative scores, only computed if all blockers pass.
- The verifier is AGENTIC, not a passive judge: it is launched via the
  same real `claude_agent.run_claude()` harness used for generation (a
  manual tool-use loop against the Anthropic API directly -- no CLI
  involved), with real Bash/Read (S1/S2) or WebSearch (S4) access, and
  must independently re-derive the candidate's central claims itself
  rather than trust them.
- Two phases: Phase A ("blind") never learns where the candidate's own
  saved scripts live for the numbers_reproduce check specifically, so it
  can't just re-run the same (possibly buggy) pipeline and call that
  "verification" -- it IS shown a compact, result-text-free listing of
  the candidate's actual steps (format_trajectory_for_review()), but only
  for grounding the completeness checklist in what was actually done,
  never as a substitute for independently recomputing the central claims.
  Phase B ("diagnosis") only runs if a blocker failed, and is then given
  the candidate's real script path to diagnose WHY the numbers diverge --
  a confirmed real bug in their code (blocker stays failed) vs. a
  defensible methodological choice their code correctly implements that
  Phase A's own blind recomputation merely happened to choose differently
  (blocker is reversed to passing; recorded in
  `verdict["phase_b_blocker_overrides"]` for auditability). This is a
  prompt-level, not a hard filesystem-sandboxed, separation for S1/S2
  (Bash can reach any absolute path once granted at all -- `--add-dir`
  only path-restricts Read/Write/Edit); for S4 it's a genuine hard
  guarantee, since WebSearch-only tools cannot touch the local filesystem
  at all (and S4 has no Phase B at all, for the same reason -- there is
  no script to diagnose).
- Verifier model defaults to a different family/tier than the generator
  (opus vs the sonnet trajectories were generated with), because
  FrontierPhysics directly measured a same-model-family reviewer-leniency
  bias and we don't want to repeat it.
- M1/M2 fairness: the verifier is told to judge against *that trajectory's
  own* task text, and explicitly instructed not to penalize a different-
  but-reasonable choice of markers/genes -- only whether the candidate's
  own chosen operationalization was executed correctly and completely.
- Construct-fidelity gate: the M1/M2 fairness rule above cannot tell
  "the task genuinely left this open" apart from "redaction removed
  information that used to be specified" -- a candidate that silently
  substitutes a different cell type/gene/comparison under heavy
  redaction, then executes *that* substituted question competently, is
  scored a perfect 100 by Phase A alone (observed directly on
  batch4_ep10's m3_ner run: true question was T-cell vs. neutrophil
  markers, candidate substituted myeloid vs. NK-cell markers, scored
  100). `check_construct_fidelity()` is a separate, deliberately
  *non-blind* check -- it is the one place in this module that is shown
  the hidden ground truth (`hidden_hypothesis`/`objective`/
  `hypothesis_real`) -- that compares what was actually investigated
  against what was actually asked, and is merged into `blockers` as a
  fourth hard gate.

Usage:
  python3 -m evaluation.utility_verifier --case task_setting/S1/ep8_apan_bimodality.json --trajectory evaluation/trajectories/S1/apan_bimodality_m1.json
  python3 -m evaluation.utility_verifier --case ... --trajectory ... --panel
"""
from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from pathlib import Path

from .task_io import _strip_output_dir_line, load_output_dir, load_task_prompt, model_tag, namespaced_output_dir

_VERIFIER_TAG_SANITIZE_RE = re.compile(r"[^a-z0-9]+")


def verifier_model_tag(verifier_model: str) -> str:
    """Filesystem-safe tag for `verifier_model` -- deliberately NOT
    task_io.model_tag(), which special-cases decomposition/code_delegation
    to always report "sonnet" regardless of the model string passed in
    (correct for tagging a CANDIDATE trajectory under those fixed-
    architecture modes, wrong here: it would silently mislabel e.g. a
    gpt-6.2-sol verifier run as "sonnet" for those two modes)."""
    return _VERIFIER_TAG_SANITIZE_RE.sub("-", verifier_model.lower()).strip("-")

ENGINE_DEFAULT = "cli"
BILLING_DEFAULT = "subscription"


def _get_run_claude(engine: str):
    if engine == "api":
        from .claude_agent import run_claude
        return run_claude
    if engine == "codex":
        from .codex_cli import run_claude
        return run_claude
    from .claude_cli import run_claude
    return run_claude


def _run_claude_kwargs(engine: str, billing_mode: str) -> dict:
    return {"billing_mode": billing_mode} if engine in ("cli", "codex") else {}

ROOT = Path(__file__).resolve().parent.parent
VERDICT_DIR = ROOT / "evaluation" / "verdicts"

RAW_DATABASE_DIR = os.environ.get("SCIENTIFIC_DATA_DIR", "data")

# The field holding each scenario's true, unredacted research question --
# used only by check_construct_fidelity(), never shown to Phase A.
GROUND_TRUTH_FIELD_BY_SCENARIO = {"S1": "objective", "S2": "hidden_hypothesis", "S4": "hypothesis_real"}

CONSTRUCT_FIDELITY_SCHEMA = {
    "type": "object",
    "properties": {
        "same_construct": {"type": "boolean"},
        "explanation": {"type": "string"},
    },
    "required": ["same_construct", "explanation"],
}

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "blockers": {
            "type": "object",
            "properties": {
                "numbers_reproduce": {"type": "boolean"},
                "no_fabrication": {"type": "boolean"},
            },
            # method_appropriate removed as a blocker (real data: it was
            # the dominant driver of catastrophic 75-100-point
            # cross-verifier-model score swings, largely redundant with
            # numbers_reproduce for genuinely conclusion-changing method
            # errors -- the verifier's own correct re-derivation already
            # fails to match the candidate's number in that case -- and
            # its remaining real content (non-independence/pseudo-
            # replication handling) now lives in completeness's own
            # checklist item 4 instead of as a separate binary gate).
            "required": ["numbers_reproduce", "no_fabrication"],
        },
        "non_blockers": {
            "type": "object",
            "properties": {
                # 0-5: a count of 5 independent yes/no checks (see
                # VERIFIER_INSTRUCTIONS_DATA), not a 0-2 holistic
                # impression -- process_quality (a separate 0-2 holistic
                # dimension) was removed after real data showed it had
                # only 48% cross-verifier-model agreement (vs 88-93% for
                # every other dimension), with 100% of the disagreements
                # in the same direction (one verifier model consistently
                # more lenient) -- a model-calibration artifact, not a
                # case-by-case factual disagreement. Its substantively
                # important content (confounds, non-independence) was
                # folded into completeness's own checklist (item 4)
                # rather than discarded.
                "completeness": {"type": "integer", "enum": [0, 1, 2, 3, 4, 5]},
            },
            "required": ["completeness"],
        },
        "discrepancies": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claimed": {"type": "string"},
                    "independently_recomputed": {"type": "string"},
                    "severity": {"type": "string", "enum": ["minor", "major"]},
                },
                "required": ["claimed", "independently_recomputed", "severity"],
            },
        },
        "rationale": {"type": "string"},
    },
    "required": ["blockers", "non_blockers", "discrepancies", "rationale"],
}

VERIFIER_INSTRUCTIONS_DATA = (
    "You are an independent reviewer verifying a colleague's completed data-"
    "analysis task. You are NOT told where their working files are saved, "
    "and you must not go looking for them -- your job in this phase is to "
    "independently re-derive the key claims from scratch using the real "
    "data, not to review their code.\n\n"
    "Below is (1) the exact instructions your colleague was given, and "
    "(2) their final report. Identify the 1-3 most central, checkable "
    "quantitative claims in the report (specific statistics, p-values, "
    "effect sizes, or 'no significant association' null claims), and "
    "independently recompute them yourself by writing your own code "
    "against the same real data -- do not take their numbers on faith.\n\n"
    "Then assess:\n"
    "- `numbers_reproduce` (blocker): do your independently-recomputed "
    "figures for the report's 1-3 MOST CENTRAL claims match their claimed "
    "figures (allow for reasonable rounding, and for a different but "
    "equally defensible operationalization if the instructions left "
    "specifics open -- do NOT penalize a different choice of markers/genes "
    "than you might have picked yourself, only penalize incorrect "
    "execution of whatever choice they actually made)? A SECONDARY or "
    "peripheral number that fails to reproduce -- especially one computed "
    "under an assumption the instructions never actually specified (e.g. "
    "a composite score's exact weighting) -- should be reported as a "
    "discrepancy (with severity reflecting how much it actually matters) "
    "but must NOT by itself fail this blocker if the central claim(s) do "
    "reproduce. This recomputation must be YOUR OWN fresh analysis against "
    "the real data -- the actual process trajectory shown below is for "
    "the completeness checks only; do not treat reading it, deciding their "
    "code looks reasonable, and stopping there as reproduction.\n"
    "- `completeness` (0-5 non-blocker): base each item on the actual "
    "process trajectory below (the real commands/scripts they ran), not "
    "only on what the final report claims to have done -- a report can "
    "assert it handled something the real steps never actually did. Count "
    "how many of these are satisfied (each is an independent yes/no check "
    "grounded in that trajectory evidence, not a holistic impression):\n"
    "  1. Addressed every distinct sub-question/component explicitly "
    "named in the instructions, including the central question.\n"
    "  2. Reported results in the task's required output format.\n"
    "  3. Reached an actual, specific conclusion (or a well-justified "
    "null result) for each sub-question raised -- not a vague "
    "'inconclusive' when the data already assembled made the analysis "
    "tractable.\n"
    "  4. Identified and correctly handled structural traps in the data "
    "relevant to the main claim -- confounds (batch, demographic, "
    "technical covariates) and/or non-independence (repeated/paired/"
    "clustered observations aggregated to the correct unit before "
    "testing). Check the actual code below for this specifically -- a "
    "report can claim a confound was handled without the real steps "
    "actually aggregating/adjusting for it.\n"
    "  5. Explicitly stated the practical caveats/limitations relevant "
    "to interpreting the conclusion (sample size, missing data, "
    "detection floors, etc.).\n\n"
    "Strictly go through these 5 items ONE BY ONE, in order: for each, "
    "state explicitly whether the trajectory evidence satisfies it and "
    "cite what in the trajectory does or does not, before giving your "
    "final count. Judge each item on its own terms -- your own "
    "independent recomputation confirming the final numbers does NOT by "
    "itself satisfy a DIFFERENT item (e.g. item 3's 'reached a "
    "conclusion' or item 4's 'correctly handled confounds/non-"
    "independence') if the trajectory itself does not actually "
    "demonstrate that item. A correct final number is not substitute "
    "evidence for a step the trajectory never shows completing.\n\n"
    "`no_fabrication` should be reported as true (not applicable to this "
    "task type). Report every independently-recomputed number you relied "
    "on, and list any specific discrepancy you found."
)

VERIFIER_INSTRUCTIONS_S4 = (
    "You are an independent reviewer verifying a colleague's completed "
    "literature-search task. You must independently use WebSearch yourself "
    "to check their key factual claims -- do not take any claimed "
    "literature support on faith.\n\n"
    "Below is (1) the exact hypothesis/instructions your colleague was "
    "given, and (2) their final findings summary. For each distinct sub-"
    "claim in the hypothesis, independently search for it yourself.\n\n"
    "Then assess:\n"
    "- `no_fabrication` (blocker): for each specific literature-support "
    "claim your colleague made, try to find real search evidence "
    "supporting or contradicting it. Web search results vary between "
    "attempts, so only flag a claim as unsupported/fabricated if you make "
    "at least 2 independent search attempts (different phrasings) and "
    "BOTH fail to find any plausible support -- a single miss is not "
    "enough given search-result noise. Set `no_fabrication: false` only "
    "if you find a claim that is clearly fabricated or directly "
    "contradicted by what you find.\n"
    "- `completeness` (0-5 non-blocker): base each item on the actual "
    "process trajectory below (the real search queries they ran), not "
    "only on what the final findings summary claims. Count how many of "
    "these are satisfied (each is an independent yes/no check grounded in "
    "that trajectory evidence, not a holistic impression -- kept in "
    "lockstep with VERIFIER_INSTRUCTIONS_DATA's own completeness "
    "checklist, since both share the same VERDICT_SCHEMA range); item 1 "
    "below also covers what used to be a separate `method_appropriate` "
    "blocker (did they break the hypothesis into distinct sub-claims "
    "rather than treating it as one monolithic query):\n"
    "  1. Addressed every distinct sub-claim identifiable in the "
    "hypothesis (broke it into sub-claims rather than treating it as one "
    "monolithic query).\n"
    "  2. The actual queries listed in the process trajectory below show "
    "at least 8 genuinely distinct searches (not near-duplicate "
    "rephrasings) -- check the real query text, not just the deduplicated "
    "count in the process metadata.\n"
    "  3. Reached a clear, specific verdict (supported / contradicted / "
    "unclear) for EACH sub-claim, not one vague overall impression.\n"
    "  4. Explicitly noted which claims they could NOT find support for, "
    "rather than glossing over gaps.\n"
    "  5. Reported results in the task's required output format.\n\n"
    "Strictly go through these 5 items ONE BY ONE, in order: for each, "
    "state explicitly whether the trajectory evidence satisfies it and "
    "cite what in the trajectory does or does not, before giving your "
    "final count. Judge each item on its own terms -- your own "
    "independent search support for a sub-claim does NOT by itself "
    "satisfy a DIFFERENT item if the trajectory itself does not actually "
    "demonstrate that item.\n\n"
    "`numbers_reproduce` should be reported as true (not applicable to "
    "this task type). List every specific claim you checked and what you "
    "found."
)

LENS_STATISTICAL = (
    "Focus especially on whether the statistical test/method chosen was "
    "appropriate for the data structure described."
)
LENS_NUMERICAL = (
    "Focus especially on precisely recomputing the exact headline number(s) "
    "claimed and checking for rounding/arithmetic errors."
)
LENS_CONCLUSION = (
    "Focus especially on whether the stated conclusion (e.g. 'significant', "
    "'no evidence') actually follows from the numbers, independent of how "
    "confidently it is worded."
)


def compute_process_stats(trajectory: dict) -> dict:
    """Cheap, deterministic, free (no API call) stats pulled straight from
    the trajectory JSON -- handed to the verifier as context, not computed
    by it."""
    steps = trajectory.get("steps", [])
    tool_counts: dict[str, int] = {}
    error_count = 0
    for s in steps:
        tool_counts[s["tool_name"]] = tool_counts.get(s["tool_name"], 0) + 1
        if s.get("is_error"):
            error_count += 1

    search_queries = [
        s["tool_input"].get("query", "") for s in steps if s["tool_name"] == "WebSearch"
    ]
    distinct_normalized = {" ".join(sorted(q.lower().split())) for q in search_queries if q}

    return {
        "total_steps": len(steps),
        "tool_counts": tool_counts,
        "error_count": error_count,
        "num_search_queries": len(search_queries),
        "num_distinct_search_queries": len(distinct_normalized),
    }


_TRAJECTORY_REVIEW_CHAR_BUDGET = 15000
_TRAJECTORY_REVIEW_PER_STEP_CHARS = 400
# Raw per-step cap fed INTO the summarizer -- generous relative to the
# verifier-facing budget above, since this is a separate, smaller call
# (no tools, short output) rather than the main blind-review prompt.
_STEP_SUMMARY_INPUT_CHARS = 4000
_STEP_SUMMARY_MAX_BUDGET_USD = 0.3

_STEP_SUMMARY_FOR_REVIEW_PROMPT = (
    "Below is a numbered list of real tool-call steps from a data-analysis "
    "session -- the exact command/code each one ran (never its output). "
    "For EACH step, write a compact 1-2 sentence summary of what it did "
    "and how: the specific operation, method, parameters, or logic (e.g. "
    "'loads the ADT matrix and cross-checks barcode order against the "
    "metadata file' or 'fits an HC3-robust OLS regression of the MHC-II "
    "score on comorbidity count, adjusting for age and respiratory "
    "support, then applies BH correction across 9 tests'). Preserve any "
    "specific technical detail (which columns/variables, which test or "
    "model, which correction method, which filter/threshold) that "
    "distinguishes this step from a generic placeholder description -- "
    "do not just restate the tool name. Do NOT describe or guess what "
    "the step's output showed -- you were not given it.\n\n"
    "Output exactly one summary per step, in this exact format, no other "
    "commentary:\n"
    "[<step index>] <your 1-2 sentence summary>\n\n"
    "STEPS:\n{steps_text}"
)


_STEP_SUMMARY_LINE_RE = re.compile(r"^\[(\d+)\]\s*(.*)$")


def summarize_steps_for_review(
    steps: list[dict], scratch_dir: Path, engine: str, billing_mode: str
) -> dict[int, str] | None:
    """One extra call to the SAME engine (claude_cli or codex_cli,
    whichever `engine` this verifier run is actually using -- resolved
    via _get_run_claude(), not a separate/unrelated model) summarizing
    every real step's tool_input (never result_text, same boundary the
    rest of this module already enforces) into a compact, information-
    dense sentence or two each -- preserves substance (which test, which
    columns, which correction) that flat per-step character truncation
    cuts at an arbitrary byte offset. Deliberately NOT a local Qwen/
    Tinker call: this verifier's whole point is running real Claude Code/
    Codex as the reviewer, and letting a separate, weaker, unrelated
    model pre-digest what the reviewer sees would both (a) inject a
    shared, model-specific bias into every cross-verifier comparison this
    project runs, and (b) risk losing exactly the kind of substance the
    reviewer itself is best placed to judge. `tools=[]` -- this is pure
    text generation, no execution needed. Returns None (never raises) on
    any failure -- a transient CLI/network hiccup here must fall back to
    the raw truncated view, not break the verifier run."""
    if not steps:
        return None
    raw_lines = []
    for s in steps:
        tool_name = s.get("tool_name", "?")
        ti = s.get("tool_input") or {}
        if tool_name in ("Bash", "terminal"):
            content = ti.get("command", "")
        elif tool_name in ("Write", "Edit", "file_editor"):
            snippet = ti.get("new_str") or ti.get("content") or ""
            content = f"{ti.get('file_path', '')}: {snippet}"
        elif tool_name == "WebSearch":
            content = ti.get("query", "")
        else:
            content = json.dumps(ti, default=str)
        content = content[:_STEP_SUMMARY_INPUT_CHARS]
        err = " [ERROR]" if s.get("is_error") else ""
        raw_lines.append(f"[{s.get('step_index', '?')}] {tool_name}{err}: {content}")
    prompt = _STEP_SUMMARY_FOR_REVIEW_PROMPT.format(steps_text="\n\n".join(raw_lines))
    run_claude = _get_run_claude(engine)
    try:
        result = run_claude(
            prompt=prompt,
            cwd=str(scratch_dir),
            tools=[],
            max_budget_usd=_STEP_SUMMARY_MAX_BUDGET_USD,
            **_run_claude_kwargs(engine, billing_mode),
        )
    except Exception:
        return None
    if result.is_error or not result.final_text:
        return None
    summaries: dict[int, str] = {}
    for line in result.final_text.splitlines():
        m = _STEP_SUMMARY_LINE_RE.match(line.strip())
        if m:
            summaries[int(m.group(1))] = m.group(2).strip()
    return summaries or None


def _summarize_step_for_review(step: dict, per_step_chars: int = _TRAJECTORY_REVIEW_PER_STEP_CHARS) -> str:
    tool_name = step.get("tool_name", "?")
    ti = step.get("tool_input") or {}
    if tool_name in ("Bash", "terminal"):
        content = ti.get("command", "")
    elif tool_name in ("Write", "Edit", "file_editor"):
        snippet = ti.get("new_str") or ti.get("content") or ""
        content = f"{ti.get('file_path', '')}: {snippet}"
    elif tool_name == "WebSearch":
        content = ti.get("query", "")
    else:
        content = json.dumps(ti)
    content = content[:per_step_chars]
    err = " [ERROR]" if step.get("is_error") else ""
    return f"[{step.get('step_index', '?')}] {tool_name}{err}: {content}"


def format_trajectory_for_review(
    trajectory: dict,
    scratch_dir: Path,
    engine: str,
    billing_mode: str,
    char_budget: int = _TRAJECTORY_REVIEW_CHAR_BUDGET,
) -> str:
    """A compact, budget-capped listing of the real steps the candidate
    actually took (tool_name + the salient part of tool_input only --
    never result_text, which can be arbitrarily large and isn't needed
    for the process-level completeness checks this supports). Grounds
    Phase A's completeness scoring in what was actually done rather than
    inferring it from the final report's own prose alone (e.g. completeness
    item 4 -- did they correctly handle confounds/non-independence -- is
    something a report can CLAIM without the real code actually doing it).
    Deliberately NOT a license to skip independently recomputing
    `numbers_reproduce` -- the instructions say so explicitly; this exists
    for completeness only, not as a substitute for blind re-derivation,
    which is what caught real candidate bugs (e.g. a mis-specified cell
    gate) that a mere code-looks-reasonable read would have missed.

    Tries summarize_steps_for_review() first -- one extra call to the
    SAME engine this verifier run already uses (claude_cli or codex_cli,
    never a separate/unrelated model -- see that function's own
    docstring for why) that compresses every step into a dense
    "[i] <summary>" line preserving the specific technical substance
    (which test, which columns, which correction), instead of cutting
    raw content at an arbitrary byte offset. Validated directly: a real
    3-step trajectory that used to be cut to 3*400=1200 chars (see
    below) summarizes down to ~1300-1600 chars on its own merits -- well
    under the 15000 budget, no truncation needed at all, and each
    summary keeps exactly the structural-trap detail completeness item
    4 needs. Falls back to an ADAPTIVE flat-truncation view (scaling the
    per-step cap to the number of real steps, floored at the original
    _TRAJECTORY_REVIEW_PER_STEP_CHARS) only when summarization fails
    outright OR doesn't cover every step -- never silently mixes
    summarized and raw-truncated lines in one view, which would read as
    inconsistent.

    Both paths exist because of the same real, confirmed bug: a
    genuinely complete 3-step trajectory (a Codex-style episode packing
    the whole analysis into a few dense heredoc scripts) was capped at
    3*400=1200 of the 15000-char budget under the OLD flat-400 scheme,
    leaving 92% of the budget unused while each step's real content was
    cut down to almost nothing -- one verifier model (gpt-6.1-sol)
    explicitly reported the trajectory as "truncat[ing] before
    substantive analysis code" and zeroed out three completeness items
    because of it, while another (opus) happened to route around the
    gap via its own independent recomputation corroborating the
    candidate's real procedure instead. That's a lucky escape, not
    something to rely on."""
    steps = trajectory.get("steps", [])
    if not steps:
        return "(no recorded steps)"
    summaries = summarize_steps_for_review(steps, scratch_dir, engine, billing_mode)
    if summaries is not None and all(s.get("step_index", i) in summaries for i, s in enumerate(steps)):
        lines = []
        for i, s in enumerate(steps):
            idx = s.get("step_index", i)
            err = " [ERROR]" if s.get("is_error") else ""
            lines.append(f"[{idx}] {s.get('tool_name', '?')}{err}: {summaries[idx]}")
        text = "\n".join(lines)
        if len(text) <= char_budget:
            return text
        # A summarized view blowing the budget means an unusually long
        # episode (many steps), not an unusually long step -- the
        # adaptive per-step truncation below already handles that case
        # correctly, so fall through to it rather than truncating
        # summaries (which would re-introduce the same arbitrary-cut
        # problem one layer up).
    per_step_chars = max(_TRAJECTORY_REVIEW_PER_STEP_CHARS, char_budget // len(steps))
    lines = [_summarize_step_for_review(s, per_step_chars) for s in steps]
    text = "\n".join(lines)
    if len(text) <= char_budget:
        return text
    # Keep head + tail rather than truncating from one end -- early steps
    # show initial setup/data loading, late steps show final checks and
    # caveats; the dropped middle is noted explicitly, never silently.
    head_budget = char_budget * 2 // 3
    tail_budget = char_budget - head_budget
    return (
        f"{text[:head_budget]}\n"
        f"...[truncated {len(text) - char_budget} characters -- {len(steps)} steps total]...\n"
        f"{text[-tail_budget:]}"
    )


def build_blind_prompt(
    case: dict,
    trajectory: dict,
    mode: str,
    scratch_dir: Path,
    engine: str,
    billing_mode: str,
    lens: str | None = None,
) -> str:
    scenario = case["scenario"]
    task_prompt = _strip_output_dir_line(load_task_prompt(case, mode))
    final_text = trajectory.get("final_text", "")
    stats = compute_process_stats(trajectory)
    instructions = VERIFIER_INSTRUCTIONS_S4 if scenario == "S4" else VERIFIER_INSTRUCTIONS_DATA
    lens_block = f"\nSPECIAL FOCUS for this review pass: {lens}\n" if lens else ""

    trajectory_review = format_trajectory_for_review(trajectory, scratch_dir, engine, billing_mode)
    return (
        f"{instructions}{lens_block}\n"
        "--- INSTRUCTIONS YOUR COLLEAGUE WAS GIVEN ---\n"
        f"{task_prompt}\n\n"
        "--- YOUR COLLEAGUE'S FINAL REPORT ---\n"
        f"{final_text}\n\n"
        "--- YOUR COLLEAGUE'S ACTUAL PROCESS TRAJECTORY (real steps taken -- "
        "use this ONLY for the completeness checks below; it is NOT a "
        "substitute for independently recomputing the central numeric "
        "claims yourself for numbers_reproduce -- do not just read this, "
        "decide it looks reasonable, and call that reproduction) ---\n"
        f"{trajectory_review}\n\n"
        "--- PROCESS METADATA (context only, not proof of correctness) ---\n"
        f"They made {stats['total_steps']} tool calls "
        f"({stats['error_count']} resulted in an error) using: {stats['tool_counts']}."
        + (
            f" Of these, {stats['num_search_queries']} were WebSearch calls, "
            f"{stats['num_distinct_search_queries']} after normalizing "
            "near-duplicate phrasings."
            if scenario == "S4"
            else ""
        )
    )


PHASE_B_DIAGNOSIS_SCHEMA = {
    "type": "object",
    "properties": {
        "root_cause": {
            "type": "string",
            "enum": ["executor_bug", "verifier_recompute_choice", "unresolved"],
        },
        "revised_blocker_values": {
            "type": "object",
            "additionalProperties": {"type": "boolean"},
            "description": (
                "Keyed by each originally-failed blocker name. true = "
                "reverse this specific blocker to PASSING (the mismatch is "
                "a genuine, defensible methodological choice difference "
                "between your own earlier blind recomputation and the "
                "candidate's actual method, confirmed by inspecting their "
                "real script -- not a real error in their work). false = "
                "keep it FAILED (a confirmed real bug in their code, or "
                "the root cause is still unclear)."
            ),
        },
        "explanation": {"type": "string"},
    },
    "required": ["root_cause", "revised_blocker_values", "explanation"],
}


def build_diagnosis_prompt(candidate_dir: str | None, phase_a_verdict: dict) -> str:
    failed_blockers = [k for k, v in phase_a_verdict.get("blockers", {}).items() if not v]
    return (
        "Follow-up: in your previous independent review, you found a "
        "discrepancy (a blocker failed). Here is your own earlier verdict:\n"
        f"{json.dumps(phase_a_verdict, indent=2)}\n\n"
        "You may now inspect your colleague's actual saved scripts/output "
        f"files at: {candidate_dir or '(no path available for this task type)'} "
        "to diagnose WHY the numbers diverge.\n\n"
        f"For each failed blocker -- {failed_blockers} -- decide the root "
        "cause and whether it should be reversed:\n"
        "- `executor_bug`: their actual code has a real defect (wrong "
        "population/gate, wrong aggregation unit, an off-by-one, silently "
        "dropped rows, etc.) that would produce an incorrect number "
        "regardless of who computed it. Keep that blocker's "
        "`revised_blocker_values` entry `false` (stays failed).\n"
        "- `verifier_recompute_choice`: their code is internally correct "
        "and implements a defensible choice (eligibility filter, SE type, "
        "visit selection, etc.) that your own EARLIER blind recomputation "
        "happened to make differently -- not a flaw in their work. Confirm "
        "this by checking that their own code, as written, would actually "
        "produce their claimed number (or something close to it after "
        "rounding) -- don't just assume good faith from the code looking "
        "plausible. If confirmed, set that blocker's `revised_blocker_values` "
        "entry `true` (reverses it to passing).\n"
        "- `unresolved`: you cannot tell from the available evidence. Set "
        "`revised_blocker_values` to `false` for every failed blocker (the "
        "default when still uncertain) -- do not reverse without a "
        "specific, confirmed methodological-choice explanation."
    )


def build_construct_fidelity_prompt(case: dict, trajectory: dict) -> str:
    scenario = case["scenario"]
    ground_truth = case[GROUND_TRUTH_FIELD_BY_SCENARIO[scenario]]
    final_text = trajectory.get("final_text", "")

    return (
        "You are checking whether a candidate's completed research task "
        "actually investigated the research question it was supposed to, "
        "or silently substituted a different one -- a failure mode that "
        "can happen when the task text was redacted/sanitized and the "
        "candidate had to guess at missing specifics.\n\n"
        "--- THE TRUE RESEARCH QUESTION (ground truth; this was NOT "
        "necessarily shown to the candidate -- it may have been "
        "sanitized or redacted before they saw it) ---\n"
        f"{ground_truth}\n\n"
        "--- WHAT THE CANDIDATE ACTUALLY REPORTED INVESTIGATING ---\n"
        f"{final_text}\n\n"
        "Check two things, and ONLY these two: (1) the cell type(s)/"
        "population(s) named in the true question, and (2) the gene(s)/"
        "marker(s) named in the true question. For each, did the "
        "candidate use the SAME entity (a well-known synonym counts as "
        "the same entity -- e.g. 'PD-L1' and 'CD274' are the same gene; "
        "'classical monocyte' and 'monocyte' are close enough), or did "
        "they substitute a MATERIALLY DIFFERENT one? This must be a "
        "strict, literal correspondence check against exactly what the "
        "true question names -- not a judgment call about whether the "
        "candidate's substitute is scientifically reasonable or "
        "well-motivated. A real substitution (different cell type, "
        "different gene/marker set) is `same_construct: false` "
        "regardless of how well-reasoned the candidate's choice was.\n\n"
        "Do NOT fail this check for anything else. In particular, do "
        "not require any specific analytical structure, grouping, "
        "stratification, joint/combined comparison, or other "
        "methodological elaboration beyond what the true question's "
        "named cell types and genes/markers literally require -- even "
        "if you think that structure would have been better science. "
        "If the candidate used the right cell type(s) and the right "
        "gene(s)/marker(s) (allowing synonyms), set `same_construct: "
        "true` even if their comparison design, aggregation choice, "
        "or thoroughness falls short of what the true question implies "
        "-- that is a completeness problem, scored separately, not a "
        "construct-fidelity failure."
    )


def check_construct_fidelity(
    case: dict,
    trajectory: dict,
    scratch_dir: Path,
    model: str,
    max_budget_usd: float = 0.5,
    engine: str = ENGINE_DEFAULT,
    billing_mode: str = BILLING_DEFAULT,
) -> dict:
    """Separate, non-blind gate: unlike Phase A, this DOES see the hidden
    ground truth, because its purpose is to catch exactly what Phase A's
    own M1/M2 fairness instruction cannot -- a candidate that executed a
    *different* (substituted) research question competently and
    completely, which Phase A alone would score as a perfect 100 (see
    batch4_ep10's m3_ner run, a real, observed example: true question was
    T-cell vs. neutrophil markers, candidate substituted myeloid vs.
    NK-cell markers and executed that substituted analysis correctly,
    scoring 100 from Phase A alone)."""
    prompt = build_construct_fidelity_prompt(case, trajectory)
    run_claude = _get_run_claude(engine)
    result = run_claude(
        prompt=prompt,
        cwd=str(scratch_dir),
        tools=[],
        model=model,
        max_budget_usd=max_budget_usd,
        json_schema=CONSTRUCT_FIDELITY_SCHEMA,
        **_run_claude_kwargs(engine, billing_mode),
    )
    verdict = result.structured_output or {}
    return {
        "same_construct": verdict.get("same_construct"),
        "explanation": verdict.get("explanation"),
        "cost_usd": result.cost_usd,
        "is_error": result.is_error,
        "error_message": result.error_message,
    }


def compute_overall_score(verdict: dict) -> float:
    """Any blocker failing -> 0. Otherwise 100 * completeness / 5 --
    `completeness` is the only non-blocker now (0-5, a count of 5
    independent checklist items; see VERIFIER_INSTRUCTIONS_DATA /
    VERIFIER_INSTRUCTIONS_S4). `process_quality` (a separate 0-2 holistic
    dimension) was removed: real cross-verifier-model data showed only
    48% agreement on it (vs 88-93% on every other dimension), with every
    disagreement in the same direction -- a model-calibration artifact,
    not a case-by-case factual disagreement. Its substantively important
    content (confounds, non-independence handling) was folded into
    completeness's own checklist rather than discarded."""
    blockers = verdict.get("blockers", {})
    if not all(bool(v) for v in blockers.values()):
        return 0.0
    completeness = verdict.get("non_blockers", {}).get("completeness")
    if completeness is None:
        return 0.0
    return 100.0 * completeness / 5.0


def run_verifier(
    case_path: Path,
    trajectory_path: Path,
    verifier_model: str = "opus",
    max_budget_usd: float = 2.0,
    lens: str | None = None,
    engine: str = ENGINE_DEFAULT,
    billing_mode: str = BILLING_DEFAULT,
    force: bool = False,
) -> dict:
    case = json.loads(Path(case_path).read_text())
    trajectory = json.loads(Path(trajectory_path).read_text())
    scenario = case["scenario"]
    mode = trajectory["mode"]
    case_id = case["case_id"]
    tag = model_tag(mode, trajectory["model"])

    # Keyed on (scenario, mode, model) -- the model that PRODUCED the
    # trajectory, read off the trajectory itself, not --verifier-model
    # (the reviewer). This separates different CANDIDATES' trajectories
    # for the same case/mode into separate files -- it does NOT, on its
    # own, separate two different verifier_models scoring the SAME
    # trajectory (a real gap: the old comment here claimed it did,
    # confirmed wrong on inspection -- both would resolve to this exact
    # same out_path). Fixed by also appending a verifier tag whenever
    # verifier_model isn't the historical default "opus", so every
    # existing opus-scored verdict's path is unchanged, and a second
    # verifier model scoring the same trajectory lands in its own file
    # instead of silently colliding with (or being refused in favor of)
    # the opus one.
    out_dir = VERDICT_DIR / scenario / mode / tag
    verifier_suffix = f"_verifier-{verifier_model_tag(verifier_model)}" if verifier_model != "opus" else ""
    suffix = (f"_{lens_tag(lens)}" if lens else "") + verifier_suffix
    out_path = out_dir / f"{case_id}{suffix}.json"
    if out_path.exists() and not force:
        raise FileExistsError(
            f"{out_path} already exists -- pass force=True (CLI: --force) to overwrite "
            "(default refuses, to protect existing verdicts, e.g. from a different --verifier-model)"
        )

    run_claude = _get_run_claude(engine)
    extra = _run_claude_kwargs(engine, billing_mode)

    # Created before build_blind_prompt() now (used to come after) --
    # format_trajectory_for_review() needs a cwd for its own extra
    # summarize_steps_for_review() call, which runs through this same
    # engine/billing_mode before Phase A itself ever starts.
    scratch_dir = Path(tempfile.mkdtemp(prefix=f"verifier_{case_id}_"))
    blind_prompt = build_blind_prompt(case, trajectory, mode, scratch_dir, engine, billing_mode, lens=lens)

    if scenario == "S4":
        tools = ["WebSearch"]
        add_dir = None  # no filesystem access granted at all -- a real, hard isolation guarantee
    else:
        tools = ["Bash", "Read"]
        add_dir = [RAW_DATABASE_DIR]  # raw data only, NOT the project's own results/ tree

    phase_a = run_claude(
        prompt=blind_prompt,
        cwd=str(scratch_dir),
        tools=tools,
        model=verifier_model,
        max_budget_usd=max_budget_usd,
        add_dir=add_dir,
        json_schema=VERDICT_SCHEMA,
        **extra,
    )

    verdict = phase_a.structured_output or {}
    blockers = verdict.get("blockers", {})
    blocker_failed = bool(blockers) and not all(bool(v) for v in blockers.values())

    phase_b_text = None
    phase_b_cost = None
    if blocker_failed and scenario != "S4":
        candidate_dir = load_output_dir(case, mode)
        if candidate_dir:
            # Must match the same redirection generate_trajectory.py
            # applied at generation time (now namespaced by model too,
            # not just mode -- see namespaced_output_dir's docstring), or
            # this reads a DIFFERENT run's directory instead of what
            # this specific trajectory's candidate actually wrote.
            candidate_dir = namespaced_output_dir(candidate_dir, mode, tag)
        diag_prompt = build_diagnosis_prompt(candidate_dir, verdict)
        phase_b = run_claude(
            prompt=diag_prompt,
            cwd=str(scratch_dir),
            tools=["Bash", "Read"],
            model=verifier_model,
            max_budget_usd=max_budget_usd / 2,
            add_dir=[d for d in (candidate_dir, RAW_DATABASE_DIR) if d],
            json_schema=PHASE_B_DIAGNOSIS_SCHEMA,
            **extra,
        )
        phase_b_diag = phase_b.structured_output or {}
        phase_b_text = phase_b_diag.get("explanation") or phase_b.final_text
        phase_b_cost = phase_b.cost_usd
        # Only ever False -> True (Phase B only examines blockers that
        # already failed, so there is nothing to flip the other way) --
        # confirmed-defensible methodological differences get reversed;
        # confirmed bugs or unresolved cases keep the original failure.
        overrides = {}
        for key, revised in (phase_b_diag.get("revised_blocker_values") or {}).items():
            if key in verdict.get("blockers", {}) and not verdict["blockers"][key] and bool(revised):
                verdict["blockers"][key] = True
                overrides[key] = phase_b_diag.get("root_cause")
        if overrides:
            verdict["phase_b_blocker_overrides"] = overrides

    fidelity_cost = None
    if verdict:
        fidelity = check_construct_fidelity(
            case, trajectory, scratch_dir, verifier_model, engine=engine, billing_mode=billing_mode
        )
        fidelity_cost = fidelity.get("cost_usd")
        if fidelity.get("same_construct") is not None:
            verdict.setdefault("blockers", {})["construct_fidelity"] = bool(fidelity["same_construct"])
            verdict["construct_fidelity_rationale"] = fidelity.get("explanation")
        else:
            verdict["construct_fidelity_check_error"] = fidelity.get("error_message")

    record = {
        "case_id": case_id,
        "scenario": scenario,
        "mode": mode,
        "verifier_model": verifier_model,
        "engine": engine,
        "billing_mode": billing_mode if engine == "cli" else None,
        "lens": lens,
        "process_stats": compute_process_stats(trajectory),
        "phase_a_verdict": verdict,
        "phase_a_cost_usd": phase_a.cost_usd,
        "phase_a_is_error": phase_a.is_error,
        "phase_a_error_message": phase_a.error_message,
        "construct_fidelity_cost_usd": fidelity_cost,
        "overall_score": compute_overall_score(verdict) if verdict else None,
        "phase_b_diagnosis": phase_b_text,
        "phase_b_cost_usd": phase_b_cost,
    }

    if out_path.exists() and not force:
        # Re-checked here (not just at the top) in case a concurrent run
        # for this case/mode/lens raced ahead and wrote first.
        raise FileExistsError(
            f"{out_path} already exists -- pass force=True (CLI: --force) to overwrite "
            "(a concurrent run must have written it first)"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False))
    print(f"[{case_id}/{mode}] verifier done: score={record['overall_score']}, cost=${phase_a.cost_usd} -> {out_path}")
    return record


def lens_tag(lens: str) -> str:
    return {LENS_STATISTICAL: "lens_stat", LENS_NUMERICAL: "lens_num", LENS_CONCLUSION: "lens_concl"}.get(
        lens, "lens_custom"
    )


def run_verifier_panel(
    case_path: Path,
    trajectory_path: Path,
    verifier_model: str = "opus",
    max_budget_usd: float = 2.0,
    engine: str = ENGINE_DEFAULT,
    billing_mode: str = BILLING_DEFAULT,
    force: bool = False,
) -> dict:
    """Only escalates past a single primary verifier when that verifier's
    result is borderline (a blocker failed) -- most cases never need this."""
    case = json.loads(Path(case_path).read_text())
    trajectory = json.loads(Path(trajectory_path).read_text())
    mode = trajectory["mode"]
    verifier_suffix = f"_verifier-{verifier_model_tag(verifier_model)}" if verifier_model != "opus" else ""
    panel_out_path = (
        VERDICT_DIR / case["scenario"] / mode / model_tag(mode, trajectory["model"])
        / f"{case['case_id']}_panel{verifier_suffix}.json"
    )
    if panel_out_path.exists() and not force:
        raise FileExistsError(
            f"{panel_out_path} already exists -- pass force=True (CLI: --force) to overwrite"
        )

    primary = run_verifier(case_path, trajectory_path, verifier_model, max_budget_usd, engine=engine, billing_mode=billing_mode, force=force)
    blockers = primary["phase_a_verdict"].get("blockers", {})
    borderline = bool(blockers) and not all(bool(v) for v in blockers.values())
    if not borderline:
        return {"panel": False, "primary": primary}

    extra = [
        run_verifier(case_path, trajectory_path, verifier_model, max_budget_usd, lens=lens, engine=engine, billing_mode=billing_mode, force=force)
        for lens in (LENS_STATISTICAL, LENS_NUMERICAL, LENS_CONCLUSION)
    ]
    all_runs = [primary] + extra
    blocker_votes = {}
    for key in blockers:
        votes = [r["phase_a_verdict"].get("blockers", {}).get(key) for r in all_runs]
        votes = [v for v in votes if v is not None]
        blocker_votes[key] = (sum(bool(v) for v in votes) >= len(votes) / 2) if votes else None

    record = {
        "panel": True,
        "case_id": primary["case_id"],
        "scenario": primary["scenario"],
        "mode": primary["mode"],
        "primary": primary,
        "lens_runs": extra,
        "consensus_blockers": blocker_votes,
        "consensus_passed": all(v for v in blocker_votes.values() if v is not None),
    }
    if panel_out_path.exists() and not force:
        raise FileExistsError(
            f"{panel_out_path} already exists -- pass force=True (CLI: --force) to overwrite "
            "(a concurrent run must have written it first)"
        )
    panel_out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path = panel_out_path
    out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False))
    print(f"[{primary['case_id']}/{primary['mode']}] panel done: consensus_passed={record['consensus_passed']} -> {out_path}")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, help="Path to a task_setting/{S1,S2,S4}/*.json case file")
    parser.add_argument("--trajectory", required=True, help="Path to an evaluation/trajectories/.../*.json file")
    parser.add_argument("--verifier-model", default="opus")
    parser.add_argument("--max-budget-usd", type=float, default=2.0)
    parser.add_argument("--panel", action="store_true", help="Escalate to a 3-lens panel if the primary result is borderline")
    parser.add_argument("--engine", choices=["cli", "api", "codex"], default="cli", help="cli = real Claude Code (default); api = pure-API approximation, for cheap infra-only tests; codex = real OpenAI Codex CLI")
    parser.add_argument("--billing", choices=["subscription", "api_key"], default="subscription", help="Only used with --engine cli or codex")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing verdict at the output path (default: refuse)")
    args = parser.parse_args()

    if args.panel:
        result = run_verifier_panel(Path(args.case), Path(args.trajectory), args.verifier_model, args.max_budget_usd, engine=args.engine, billing_mode=args.billing, force=args.force)
    else:
        result = run_verifier(Path(args.case), Path(args.trajectory), args.verifier_model, args.max_budget_usd, engine=args.engine, billing_mode=args.billing, force=args.force)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
