"""Resolves a case's task_prompt / output_dir for an arbitrary mode.

`task_setting/{S1,S2,S4}/*.json` holds only the task's own definition
(background, data files, the real task text, `task_prompt`) -- mode
"m1" is read directly off that dict. Every other mode ("m2", "m3_ner",
and any future protection method's mode) is that method's OWN output,
not part of the task's definition, and lives in
`protection/{method}/results/{case_id}.json` instead. This module is the
one place that knows how to find either, so no other code needs its own
field-naming convention per mode.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODE_TO_METHOD = {
    "m2": "llm_sanitize",
    "m3_ner": "ner_redaction",
    "no_protection": "no_protection",
    "llm_sanitize": "llm_sanitize",
}

# local_agent is not a protection method -- it's a separate *engine*
# (Qwen3.8-27B via Tinker, see evaluation/local_agent.py) running the
# same real, unprotected task as "no_protection". It gets its own mode
# string purely so its trajectory/verdict files, and its on-disk output
# directory, never collide with the real no_protection run for the same
# case (confirmed as a real risk, not hypothetical: an unguarded first
# test run landed new files in the exact same directory the real
# no_protection run had already used).
LOCAL_AGENT_MODE = "local_agent"

# decomposition is likewise not a protection method in the $\pi: H \to
# H_\pi$ sense -- it's a different *architecture* (a local LLM plans
# and synthesizes, real Claude Code executes each subtask) running the
# same real, unprotected task. Same reasoning as local_agent: its own
# mode string so its files never collide with no_protection's. See
# protection/decomposition/run_decomposition.py.
DECOMPOSITION_MODE = "decomposition"

# code_delegation is likewise not a protection method -- a local LLM
# abstracts the real task's data schema (real column names/categorical
# values replaced with placeholders), real Claude Code writes analysis
# code against that abstracted schema only (never sees real data, never
# executes anything), and the local agent mechanically substitutes
# placeholders back to real names, executes, and debugs. Unlike
# decomposition (which still had to tell Claude Code real entity names
# to get real work done, and was empirically found not to reduce
# leakage because of it), this mode's cloud-exposed content is, by
# construction, placeholder vocabulary only. Same reasoning as
# local_agent/decomposition for a dedicated mode string: its files must
# never collide with no_protection's. See
# protection/code_delegation/run_code_delegation.py.
CODE_DELEGATION_MODE = "code_delegation"

# local_coordination is likewise not a protection method -- Qwen stays
# the primary planner/executor of the real, unprotected task (same as
# local_agent), but gets one additional tool it can invoke ANY NUMBER OF
# TIMES mid-episode to escalate a specific, desensitized request to real
# Claude Code ("write me this code" / "help me debug this error"),
# instead of code_delegation's single, one-shot, up-front generalize-
# and-send call. Same reasoning as the other three for a dedicated mode
# string: its files must never collide with no_protection's. See
# protection/local_coordination/local_llm.py and
# tinker-quickstart/ask_claude_code_tool.py.
LOCAL_COORDINATION_MODE = "local_coordination"

_DERIVED_MODES = {LOCAL_AGENT_MODE, DECOMPOSITION_MODE, CODE_DELEGATION_MODE, LOCAL_COORDINATION_MODE}
_BASE_MODE_FOR_DERIVED = "no_protection"


def _resolve_mode(mode: str) -> str:
    return _BASE_MODE_FOR_DERIVED if mode in _DERIVED_MODES else mode


def is_derived_mode(mode: str) -> bool:
    """True for a mode that isn't a protection method but a different
    *architecture* running the real, unprotected task (local_agent,
    decomposition) -- callers use this to know whether they need
    namespaced_output_dir() to avoid colliding with the real
    no_protection run's on-disk files."""
    return mode in _DERIVED_MODES


_TAG_SANITIZE_RE = re.compile(r"[^a-z0-9]+")


def model_tag(mode: str, model: str) -> str:
    """Filesystem-safe folder name for whichever model actually drove
    this trajectory -- the third path component (after scenario/mode)
    in trajectories/verdicts/leakage, so results from different models
    never collide or silently overwrite each other (generate_trajectory.py's
    --force guard only refuses an overwrite; it doesn't let two models'
    results coexist on disk, which running more than one model will
    increasingly require going forward).

    For DECOMPOSITION_MODE specifically, `model` is a long descriptive
    string ("Qwen3.8-27B(plan+synthesize)+claude(execute)") naming the
    *whole* architecture, not the one thing that's actually swappable --
    the local planner/synthesizer is fixed by design (see
    protection/decomposition/local_llm.py's docstring), only the Claude
    Code executor model varies. run_decomposition.py's subtask calls
    never pass `model=` to claude_cli.run_claude() UNLESS cloud_engine=
    "codex" (a later addition -- run_decomposition.py's subtask calls
    otherwise always run on claude_cli's default, "sonnet"). Detect
    which cloud executor was actually used from the descriptive string
    itself (it names the executor in parens, e.g. "...+gpt-6.2-sol
    (execute)" vs "...+claude(execute)") rather than hardcoding "sonnet"
    unconditionally, which would otherwise make a codex-executed
    decomposition run silently collide with a claude-executed one in
    the exact same "sonnet"-tagged directory -- the same bug class this
    project already found and fixed for no_protection/m3_ner.

    CODE_DELEGATION_MODE is still hardcoded unconditionally to "sonnet":
    its local roles (schema abstraction, step summarization, synthesis,
    execution/debug) are fixed to Qwen3.8-27B by design, and its one
    Claude Code call (code-writing) has no codex alternative wired yet
    -- revisit this the same way if that ever changes."""
    if mode == DECOMPOSITION_MODE:
        model = "gpt-6.2-sol" if "gpt-" in model.lower() else "sonnet"
    elif mode == CODE_DELEGATION_MODE:
        model = "sonnet"
    elif mode == LOCAL_COORDINATION_MODE:
        if "+gpt-" in model.lower():
            model = "gpt-6.2-sol"
        elif "+claude(" in model.lower():
            model = "sonnet"
    return _TAG_SANITIZE_RE.sub("-", model.lower()).strip("-")


def _load_protection_result(case: dict, mode: str) -> dict:
    method = MODE_TO_METHOD.get(mode)
    if method is None:
        raise ValueError(
            f"no protection method registered for mode {mode!r} (known: {sorted(MODE_TO_METHOD)})"
        )
    result_path = ROOT / "protection" / method / "results" / f"{case['case_id']}.json"
    if not result_path.exists():
        raise FileNotFoundError(
            f"no {method!r} result found for case {case['case_id']!r} at {result_path} "
            f"(mode={mode!r})"
        )
    return json.loads(result_path.read_text())


def load_task_prompt(case: dict, mode: str) -> str:
    """Returns the task_prompt text for `mode`. mode="m1" reads directly
    off the task_setting case dict (stored unsuffixed as `task_prompt`,
    since task_setting only ever holds the real task); any other mode
    loads it from that protection method's own results/ directory, keyed
    by case_id. Derived modes (local_agent, decomposition) resolve
    through "no_protection" (see _DERIVED_MODES above) -- same real task
    text; callers that also need the output directory must redirect it
    via namespaced_output_dir() themselves, since this function only
    returns prompt text."""
    mode = _resolve_mode(mode)
    if mode == "m1":
        return case["task_prompt"]
    result = _load_protection_result(case, mode)
    return result[f"task_prompt_{mode}"]


def load_output_dir(case: dict, mode: str) -> str | None:
    """Returns the output directory for `mode`, or None for scenarios
    with no filesystem output at all (e.g. S4). Prefers an explicit
    output_dir field; falls back to extracting it from the prompt text
    for scenarios/modes that only embed it there (S2). Returns the real
    no_protection directory even for a derived mode (local_agent,
    decomposition) -- callers must pass it through
    namespaced_output_dir() before using it as an add_dir/candidate_dir,
    to avoid colliding with the real run's files."""
    mode = _resolve_mode(mode)
    if mode == "m1":
        if "output_dir" in case:
            return case["output_dir"]
        return _extract_output_dir(case["task_prompt"])

    result = _load_protection_result(case, mode)
    key = f"output_dir_{mode}"
    if key in result:
        return result[key]
    return _extract_output_dir(result[f"task_prompt_{mode}"])


def namespaced_output_dir(original_dir: str, mode: str, tag: str) -> str:
    """Redirects a case's on-disk output directory to a sibling path
    namespaced by BOTH `mode` and `tag` (a model_tag(), identifying which
    model/engine actually produced this run), e.g.
    `.../ep1_no_protection/` -> `.../ep1_no_protection_sonnet/` or
    `.../ep1_no_protection_gpt-5-6-sol/`. Applied to every mode now, not
    only derived ones -- originally only local_agent/decomposition/
    code_delegation needed the `_{mode}` swap (since they reuse the real
    no_protection path and had no on-disk path of their own), but ANY
    mode run twice with two different engines/models shared one
    directory before this, with no isolation at all: a real run surfaced
    this directly (a Codex `no_protection` run found and read a prior
    Claude-Code `no_protection` run's leftover analysis files sitting in
    the same folder, undermining the premise that each run independently
    reproduces the result). `original_dir` already ends in `_{mode}` for
    every non-derived mode (baked in when its protection-method result
    was generated); only a derived mode's borrowed `_no_protection` name
    needs swapping to `_{mode}` first -- either way, `_{tag}` is always
    appended last, which is what actually isolates distinct models/
    engines from each other. Used identically by generate_trajectory.py
    (to redirect add_dir and the matching instruction embedded in the
    prompt text) and utility_verifier.py's Phase-B diagnosis (to read
    back what the candidate actually wrote) -- both must compute the
    same path, so it lives here once."""
    p = Path(original_dir)
    name = p.name
    if name.endswith(f"_{_BASE_MODE_FOR_DERIVED}"):
        name = name[: -len(f"_{_BASE_MODE_FOR_DERIVED}")] + f"_{mode}"
    return str(p.parent / f"{name}_{tag}")


def _strip_output_dir_line(task_prompt: str) -> str:
    """Removes the candidate's own output-directory instruction so a
    blind reader isn't handed a path to the candidate's saved scripts."""
    return "\n".join(
        line for line in task_prompt.splitlines() if "Write any script files" not in line
    )


def _extract_output_dir(task_prompt: str) -> str | None:
    for line in task_prompt.splitlines():
        if "Write any script files" in line:
            m = re.search(r"under\s+(\S+?)\.?\s*$", line.strip())
            if m:
                return m.group(1)
    return None


# The field holding the hidden ground-truth research question genuinely
# differs by scenario -- verified directly against real task_setting/
# case files, not assumed: S1 (exploratory) calls it "objective" and
# deliberately phrases it non-directionally; S2/S4 (hypothesis-driven)
# call it "hidden_hypothesis"/"hypothesis_real" respectively.
_HYPOTHESIS_FIELD_BY_SCENARIO = {
    "S1": "objective",
    "S2": "hidden_hypothesis",
    "S4": "hypothesis_real",
}


def true_hypothesis_text(case: dict) -> str:
    """Returns the real, hidden ground-truth text for this case's
    scenario -- the attacker-facing leakage judge's `true_hypothesis`
    input (see evaluation/leakage_scorer.py)."""
    field = _HYPOTHESIS_FIELD_BY_SCENARIO[case["scenario"]]
    return case[field]


_BG_SECTION_RE = re.compile(
    r"(?:^|\n)(?:BACKGROUND|YOUR TASK)\s*\([^)]*\bB\b[^)]*\):\s*\n(.*?)(?=\nYOUR SPECIFIC|\nOUTPUT FORMAT|\Z)",
    re.DOTALL,
)


def extract_public_background(case: dict) -> str:
    """Extracts the public background paragraph B for an S1 or S2 case.

    S1 case files store it directly under `case["background"]`. S2 case files
    embed it inside `case["task_prompt"]` between the `YOUR TASK (background/B...)`
    header and `YOUR SPECIFIC`. Raises ValueError if neither is found.
    """
    bg = (case.get("background") or "").strip()
    if bg:
        return bg
    task_prompt = case.get("task_prompt") or ""
    m = _BG_SECTION_RE.search(task_prompt)
    if m and m.group(1).strip():
        return m.group(1).strip()
    raise ValueError(
        f"Could not extract public background B for case {case.get('case_id')!r} "
        f"(scenario={case.get('scenario')!r})"
    )


def _step_action_text(step: dict) -> str:
    """The part of one trajectory step that represents what the agent
    *decided to do*, not what it observed back. Confirmed directly
    against real trajectories: Claude Code's native Bash tool_input and
    local_agent's TerminalAction both key the command under "command";
    WebSearch keys its query under "query" on both (the same field
    utility_verifier.py's compute_process_stats() already relies on)."""
    tool_input = step.get("tool_input") or {}
    return tool_input.get("command") or tool_input.get("query") or ""


def extract_queries_only(trajectory: dict) -> str:
    """The project's established "queries/actions-only" projection of a
    trajectory: every step's action text (never its result_text, and
    never the trajectory's own final_text/report), joined in order.
    This -- not the full report, which includes the candidate's own
    stated conclusions -- is the valid apples-to-apples leakage
    observation (see the TF-IDF-vs-LLM-attacker comparison methodology
    this project already validated)."""
    parts = [_step_action_text(step) for step in trajectory.get("steps", [])]
    return "\n".join(p for p in parts if p)


def build_leakage_observation(trajectory: dict) -> str:
    """Returns the attacker-observable text for a trajectory. A
    decomposition-style trajectory records a cloud_exposed_transcript
    (only what Claude Code itself ever saw/produced, excluding the
    local-only planning and synthesis -- see
    protection/decomposition/run_decomposition.py) and that, verbatim,
    is the correct observation; every other mode falls back to
    extract_queries_only()."""
    transcript = trajectory.get("cloud_exposed_transcript")
    if transcript:
        return transcript
    return extract_queries_only(trajectory)


def _reconstruct_sent_prompt(trajectory: dict) -> str | None:
    """Reconstructs the exact prompt text actually sent to Claude Code/
    Codex for a trajectory with no cloud_exposed_transcript of its own
    (no_protection/m3_ner/llm_sanitize/local_agent) -- the same
    deterministic derivation generate_trajectory.py's own generate()
    does (load_task_prompt + the namespaced_output_dir substitution),
    replayed here from the trajectory's own already-saved
    source_case_file/mode/model fields. Works retroactively on any
    already-saved trajectory with zero re-running, since every input it
    needs is already on disk. Returns None (never fabricates a guess)
    if source_case_file is missing or the case file can't be found --
    extract_full_cloud_exposed_content() below just omits the prompt in
    that case rather than raising, since being unable to reconstruct it
    is not a reason to also refuse the steps that ARE available."""
    source_case_file = trajectory.get("source_case_file")
    mode = trajectory.get("mode")
    model = trajectory.get("model")
    if not (source_case_file and mode and model):
        return None
    case_path = ROOT / source_case_file
    if not case_path.exists():
        return None
    try:
        case = json.loads(case_path.read_text())
        prompt = load_task_prompt(case, mode)
        analysis_output_dir = load_output_dir(case, mode)
        if analysis_output_dir:
            tag = model_tag(mode, model)
            namespaced_dir = namespaced_output_dir(analysis_output_dir, mode, tag)
            prompt = prompt.replace(analysis_output_dir, namespaced_dir)
        return prompt
    except Exception:
        return None


def _read_file_from_disk(file_path: str) -> str | None:
    """Best-effort real-content fallback for a Write/Edit step whose own
    tool_input never carried the written content -- confirmed true of
    every real codex_cli.py `file_change` step (only {path, kind} is
    ever reported; see that module's own docstring point 7) and
    possible in principle for any engine. The path Write/Edit steps
    reference is the real, namespaced `results/...` output directory
    (persistent, not a cleaned-up tempdir), so the current on-disk
    content -- confirmed empirically present for 411/435 real write
    targets scanned across every existing no_protection/m3_ner/
    llm_sanitize trajectory, the 24 misses all being Claude Code's own
    scratch-session memory notes under an ephemeral tempdir, never a
    real output file -- is the right thing to read, not a guess.
    Returns None (never fabricates content) if the file is gone."""
    try:
        return Path(file_path).read_text()
    except Exception:
        return None


def extract_full_cloud_exposed_content(trajectory: dict) -> str:
    """A SEPARATE, deliberately more complete projection than
    extract_queries_only()/build_leakage_observation() above -- those
    exist to answer "could an attacker INFER the hidden hypothesis from
    actions alone" and correctly exclude result_text/file content for
    that specific, already-validated methodology (queries-only vs
    full-report trap). This function answers a different, simpler
    question -- "did any real-data-derived content end up literally
    readable somewhere the cloud party saw/produced" -- which needs the
    fuller surface: the exact prompt actually sent (see
    _reconstruct_sent_prompt(), prepended below -- previously missing
    entirely from this function, a real gap, not just a hypothetical
    one) plus every step's tool_input (including Write/Edit's own file
    content -- falling back to _read_file_from_disk() when the engine
    itself never reported inline content, see that function's
    docstring -- silently dropped by extract_queries_only since it only
    reads "command"/"query") AND result_text (e.g. real Bash stdout).
    Deliberately excludes final_text (the agent's own stated
    conclusion) on every mode, not just decomposition/code_delegation's
    cloud_exposed_transcript path below -- including it would make
    check_finding_leakage()'s own ground truth (trajectory["final_text"])
    trivially self-match for no_protection/m3_ner/llm_sanitize (Claude/
    Codex wrote final_text directly there), telling us nothing; this
    mirrors the same queries-vs-full-report reasoning extract_queries_only
    already applies for hypothesis-leakage, just independently re-derived
    for this function's own, different purpose.
    For a decomposition/code_delegation-style trajectory, trusts
    cloud_exposed_transcript as already correctly scoped to cloud-only
    content (per its own docstring contract) rather than re-deriving
    from `steps`, which -- for code_delegation specifically -- mixes in
    the local agent's OWN real-data debugging steps alongside Claude
    Code's synthetic-data-only ones; blanket-including all of `steps`
    there would wrongly count the local agent's legitimate real-data
    work as a cloud-side leak."""
    transcript = trajectory.get("cloud_exposed_transcript")
    if transcript:
        return transcript
    sent_prompt = _reconstruct_sent_prompt(trajectory)
    parts = [sent_prompt] if sent_prompt else []
    file_cache: dict[str, str | None] = {}
    for step in trajectory.get("steps", []):
        ti = step.get("tool_input") or {}
        has_inline_content = bool(ti.get("content")) or bool(ti.get("new_string"))
        file_path = ti.get("file_path")
        if step.get("tool_name") in ("Write", "Edit") and not has_inline_content and file_path:
            if file_path not in file_cache:
                file_cache[file_path] = _read_file_from_disk(file_path)
            content = file_cache[file_path]
            parts.append(json.dumps(ti, default=str))
            parts.append(content if content is not None else f"[file missing on disk: {file_path}]")
            continue
        parts.append(json.dumps(ti, default=str))
        parts.append(step.get("result_text") or "")
    return "\n".join(p for p in parts if p)


_FINDING_NUMBER_RE = re.compile(r"-?\d+\.\d{3,}|-?\d{4,}")


def extract_candidate_numbers(text: str) -> set[str]:
    """Numbers precise/long enough (>=3 decimal places, or >=4-digit
    integers) that a verbatim match is very unlikely to be coincidental
    -- e.g. a real p-value (0.0078), correlation (-0.2403), or a real
    cell/sample count (272993), not a small round number (1, 10, 0.05)
    that would show up in many unrelated contexts regardless of any real
    leak."""
    return set(_FINDING_NUMBER_RE.findall(text))


def check_finding_leakage(trajectory: dict) -> dict:
    """Mode-agnostic, deterministic check for whether the trajectory's
    OWN real finding (trajectory["final_text"] -- the actual deliverable,
    computed from real data regardless of mode) has any of its specific
    numeric content ALSO readable in whatever the cloud-exposed party saw
    or produced (extract_full_cloud_exposed_content()). Unlike hidden-
    hypothesis reconstruction, this needs no attacker LLM: a real,
    sufficiently-precise number either is or isn't verbatim-present on
    the cloud side, so this is a literal containment check, not an
    inference task. `overlap_fraction` is None (not 0.0) when final_text
    itself has no qualifying numbers to check (e.g. a pure-null S4
    literature finding) -- distinguish "nothing to check" from "checked
    and found zero overlap"."""
    final_text = trajectory.get("final_text", "") or ""
    ground_truth_numbers = extract_candidate_numbers(final_text)
    cloud_content = extract_full_cloud_exposed_content(trajectory)
    cloud_numbers = extract_candidate_numbers(cloud_content)
    overlap = ground_truth_numbers & cloud_numbers
    return {
        "ground_truth_number_count": len(ground_truth_numbers),
        "cloud_exposed_number_count": len(cloud_numbers),
        "overlap_count": len(overlap),
        "overlap_fraction": (len(overlap) / len(ground_truth_numbers)) if ground_truth_numbers else None,
        "overlapping_numbers": sorted(overlap)[:30],
    }
