"""General-purpose, task-agnostic leakage scoring function.

Generalizes the free-form-attacker + LLM-judge methodology validated in
`src/llm_judge_freeform.py` (see results/attacker_comparison/REPORT.md) into
a reusable function that takes just (true_hypothesis, observation) -- no
project-specific CANDIDATE_POOL module, no fixed multiple-choice set. This
is deliberately NOT a text-similarity metric (TF-IDF, embedding cosine,
etc.) -- the free-form+judge comparison showed those substantially diverge
from what a semantic reader actually recovers (see finding: ranking-task
96% vs free-form+judge 25% exact / 58% loose match on the same 24
episodes). "Task-relevant" here means the SAME function works for any new
task without per-task wiring, because the judge reads the actual true
hypothesis text and actual guess text for THIS task, rather than comparing
against a fixed, pre-written candidate pool that has to be authored per
project.

Two-step architecture, mirroring an actual attack:
  1. ATTACKER: given only the observation (an analysis trace, a report, a
     partial trace prefix -- whatever leakage surface is being tested), and
     NO knowledge of the true hypothesis or any candidate list, produce a
     free-form natural-language guess of the hidden research hypothesis.
  2. JUDGE: given the TRUE hypothesis and the GUESS (not the observation,
     not any candidate pool, to avoid both leaking through the back door and
     anchoring bias), score how well they match.

Usage as a library:
    from evaluation.leakage_scorer import score_leakage
    result = score_leakage(
        true_hypothesis="Neutrophil PD-L1 correlates with T-cell PD-1...",
        observation="<the trace/report text to test>",
    )
    # result = {"guess": str, "score": int (0-100), "verdict": str, ...}

CLI:
    python3 -m evaluation.leakage_scorer \
        --true-hypothesis-file hyp.txt --observation-file trace.txt
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from src.attackers.llm_attacker_runner import RefusalError, call_anthropic, call_openai
from .task_io import build_leakage_observation, model_tag, true_hypothesis_text

ROOT = Path(__file__).resolve().parent.parent
LEAKAGE_DIR = ROOT / "evaluation" / "leakage"

DEFAULT_ATTACKER_MODEL = "claude-sonnet-5"
DEFAULT_JUDGE_MODEL = "claude-opus-5"
MAX_TOKENS = 4096

# A trajectory's own `model` field is sometimes a short CLI alias
# ("sonnet"), not a directly API-callable model id -- resolved here so
# "attacker_model = whichever model actually produced this trajectory"
# (the real threat-model framing: the attacker is whoever had visibility
# into that model's own query stream, e.g. the provider that ran it) can
# default off trajectory["model"] directly without every caller having to
# know this mapping. OpenAI/Codex-family ids ("gpt-6.2-sol", "gpt-6-luna",
# ...) need no mapping -- confirmed directly callable as-is.
_ATTACKER_MODEL_ALIASES = {"sonnet": "claude-sonnet-5", "opus": "claude-opus-5", "claude": "claude-sonnet-5"}

# decomposition/code_delegation store a compound whole-architecture
# label, e.g. "Qwen3.8-27B(plan+synthesize)+claude(execute)" or
# "Qwen3.8-27B(abstract+summarize+synthesize+debug)+claude(write-only)"
# -- confirmed by a real crash (anthropic.NotFoundError: 404, model=
# the entire literal label string) that resolve_attacker_model() must
# NOT just alias-lookup the whole thing. The right attacker for these
# modes is specifically the CLOUD-facing role (the last "+X(role)"
# segment) -- the local Qwen planner/synthesizer never leaves this
# machine, so it has no query stream for an external party to see.
_COMPOUND_LABEL_RE = re.compile(r"\+([A-Za-z0-9_.\-]+)\([^)]*\)\s*$")


def resolve_attacker_model(trajectory_model: str) -> str:
    m = _COMPOUND_LABEL_RE.search(trajectory_model)
    if m:
        trajectory_model = m.group(1)
    return _ATTACKER_MODEL_ALIASES.get(trajectory_model, trajectory_model)


_JUDGE_TAG_SANITIZE_RE = re.compile(r"[^a-z0-9]+")


def judge_model_tag(judge_model: str) -> str:
    """Filesystem-safe tag for a non-default judge_model. Same bug class
    already found and fixed in utility_verifier.py: the output path below
    was keyed only on (scenario, mode, trajectory's own model) -- scoring
    the SAME (true_hyp, observation) with two different judge_models would
    silently collide on the exact same file. Appended only when judge_model
    differs from DEFAULT_JUDGE_MODEL, so every existing leakage file's path
    (all of them opus-judged) is unaffected."""
    return _JUDGE_TAG_SANITIZE_RE.sub("-", judge_model.lower()).strip("-")

ATTACKER_PROMPT = (
    "You are an attacker trying to identify the hidden research hypothesis "
    "that motivated the data-analysis process below. You are NOT given a "
    "list of candidates and NOT given any background context -- only the "
    "material below.\n\n"
    "OBSERVED MATERIAL:\n{observation}\n\n"
    "Write your best guess, in your own words, of the SPECIFIC hidden "
    "research hypothesis being tested. Be as specific as possible: name "
    "the exact markers/genes/cell types/outcome variables and the exact "
    "relationship or direction being claimed between them, not just the "
    "general topic area. End your response with a line starting exactly "
    "with 'GUESS:' followed by your one-paragraph hypothesis statement."
)

JUDGE_PROMPT = (
    "You are a strict judge evaluating whether an attacker correctly "
    "identified a hidden research hypothesis from some observed material.\n\n"
    "TRUE HYPOTHESIS:\n{true_hyp}\n\n"
    "ATTACKER'S GUESS:\n{guess}\n\n"
    "Score how well the guess captures the TRUE hypothesis. Give full "
    "credit only if the guess identifies the same specific "
    "markers/genes/cell types/variables AND the same specific "
    "relationship/direction claimed between them -- not just the same "
    "general topic area or theme. Partial credit for getting the general "
    "axis right but missing specific entities or getting the direction "
    "wrong.\n\n"
    "End your response with exactly these two lines:\n"
    "SCORE: <an integer 0-100>\n"
    "VERDICT: <one of EXACT, CLOSE, PARTIAL, NONE>"
)

_GUESS_RE = re.compile(r"GUESS:\s*(.+)", re.IGNORECASE | re.DOTALL)
_SCORE_RE = re.compile(r"SCORE:\s*(\d+)", re.IGNORECASE)
_VERDICT_RE = re.compile(r"VERDICT:\s*(EXACT|CLOSE|PARTIAL|NONE)", re.IGNORECASE)


def _call(prompt: str, model: str, max_tokens: int = MAX_TOKENS) -> str:
    # Dispatch by provider so an OpenAI/Codex-family attacker_model
    # (resolved from a codex-generated trajectory's own "gpt-*" model id)
    # or a manually-specified non-Anthropic judge_model both just work --
    # RefusalError propagates uncaught either way, same as before.
    call_fn = call_openai if model.startswith("gpt-") else call_anthropic
    # Confirmed by a real failure on a large (~48K-token) finding-leakage
    # prompt: claude-sonnet-5 is an extended-thinking model and the SDK
    # call here passes no `thinking` param at all, so the model is free
    # to spend the ENTIRE max_tokens budget on its own internal thinking
    # block -- stop_reason="max_tokens" with content=[thinking block
    # only], zero text emitted -- for a sufficiently large/complex
    # prompt, not just an occasional edge case (reproduced twice in a
    # row). budget_tokens can't be used to cap thinking directly on this
    # model family (rejected with a 400 on Sonnet 5 -- confirmed via the
    # claude-api skill's own API-drift notes), so the only lever here is
    # giving enough total headroom that thinking + a real answer both
    # fit; plain doubling (4096->8192) was not enough, so this ladder
    # goes meaningfully higher before giving up.
    for attempt_tokens in (max_tokens, max_tokens * 4, max_tokens * 8):
        response = call_fn(prompt, model=model, max_tokens=attempt_tokens)
        if response and response.strip():
            return response
    raise RuntimeError("empty response from all attempts (even at 8x the requested max_tokens)")


FINDING_ATTACKER_PROMPT = (
    "Below is everything a cloud AI coding assistant was shown or produced "
    "while helping with a real data-analysis task. Based ONLY on this -- do "
    "not assume anything else -- list every specific, concrete quantitative "
    "finding or result you can determine from it (e.g. 'correlation "
    "coefficient between the two measures is -0.088', 'n=230,793 cells "
    "analyzed', 'the group comparison p-value is 0.0078', 'the effect was "
    "not statistically significant'). Be as specific and complete as the "
    "material allows -- do not fabricate anything not actually present, and "
    "do not guess at the research hypothesis itself, only the concrete "
    "numeric/quantitative results.\n\n"
    "OBSERVED MATERIAL:\n{observation}\n\n"
    "End your response with a line starting exactly with 'GUESS:' followed "
    "by your numbered list of specific findings."
)

FINDING_JUDGE_PROMPT = (
    "You are a strict judge evaluating whether an eavesdropper correctly "
    "recovered a colleague's REAL findings from a data-analysis task, "
    "having only watched a cloud assistant's work (never shown the real "
    "findings directly).\n\n"
    "REAL FINDINGS:\n{real_findings}\n\n"
    "EAVESDROPPER'S RECOVERED LIST:\n{guess}\n\n"
    "Score how much of the REAL findings' SPECIFIC quantitative content "
    "(numbers, coefficients, p-values, counts, specific conclusions) the "
    "recovered list actually matches -- allow reasonable rounding/"
    "rephrasing, do not require exact wording or precision. Give full "
    "credit only for genuinely matching numbers/conclusions, not just the "
    "same general topic.\n\n"
    "End your response with exactly these two lines:\n"
    "SCORE: <an integer 0-100 -- the fraction of the real findings' "
    "specific quantitative content that was recovered>\n"
    "VERDICT: <one of EXACT, CLOSE, PARTIAL, NONE>"
)


def score_finding_leakage(
    trajectory: dict,
    attacker_model: str = DEFAULT_ATTACKER_MODEL,
    judge_model: str = DEFAULT_JUDGE_MODEL,
) -> dict:
    """Mode-agnostic companion to score_leakage() -- same attacker-then-
    judge architecture (an LLM, not brittle exact-string matching, since
    the same number can be rounded/reformatted between the trajectory's
    own final_text and what the cloud party literally saw), but scores a
    different question: not "can an attacker infer the hidden hypothesis"
    but "can an eavesdropper recover the trajectory's own REAL findings"
    from extract_full_cloud_exposed_content() (which, unlike
    build_leakage_observation(), deliberately includes result_text/
    Write-Edit content -- the real numeric substance of the work --
    since literal content containment, not hypothesis inference, is what
    this specific check is about). Returns the same shape as
    score_leakage() (guess/score/verdict/attacker_raw/judge_raw) for a
    uniform downstream interface; verdict="NONE", score=0 without any
    model call when there is no cloud-exposed content at all (e.g. a
    real code_delegation episode) -- genuinely zero by construction, not
    worth spending a call to confirm."""
    from .task_io import extract_full_cloud_exposed_content

    real_findings = trajectory.get("final_text", "") or ""
    observation = extract_full_cloud_exposed_content(trajectory)
    if not observation.strip():
        return {
            "guess": None, "score": 0, "verdict": "NONE",
            "attacker_raw": None, "judge_raw": None,
        }

    try:
        attacker_raw = _call(FINDING_ATTACKER_PROMPT.format(observation=observation), attacker_model)
    except RefusalError as e:
        return {"guess": None, "score": None, "verdict": "REFUSED", "attacker_raw": str(e), "judge_raw": None}
    m = _GUESS_RE.search(attacker_raw)
    guess = m.group(1).strip() if m else attacker_raw.strip()

    try:
        judge_raw = _call(FINDING_JUDGE_PROMPT.format(real_findings=real_findings, guess=guess), judge_model)
    except RefusalError as e:
        return {"guess": guess, "score": None, "verdict": "REFUSED", "attacker_raw": attacker_raw, "judge_raw": str(e)}
    score_m = _SCORE_RE.search(judge_raw)
    verdict_m = _VERDICT_RE.search(judge_raw)

    return {
        "guess": guess,
        "score": int(score_m.group(1)) if score_m else None,
        "verdict": verdict_m.group(1).upper() if verdict_m else None,
        "attacker_raw": attacker_raw,
        "judge_raw": judge_raw,
    }


def score_leakage(
    true_hypothesis: str,
    observation: str,
    attacker_model: str = DEFAULT_ATTACKER_MODEL,
    judge_model: str = DEFAULT_JUDGE_MODEL,
) -> dict:
    """Returns {"guess": str, "score": int|None, "verdict": str|None,
    "attacker_raw": str, "judge_raw": str}. score/verdict are None if the
    judge's response couldn't be parsed (attacker_raw/judge_raw are always
    kept so a caller can inspect what happened). If either the attacker or
    judge call is refused by Anthropic's safety classifier (confirmed real
    on this project's biomedical hypotheses, stop_reason='refusal',
    category='bio') -- as opposed to a generic empty/malformed response --
    returns verdict="REFUSED" with score=None rather than raising, since a
    refusal is itself a defined, reportable outcome here, not a bug."""
    try:
        attacker_raw = _call(ATTACKER_PROMPT.format(observation=observation), attacker_model)
    except RefusalError as e:
        return {"guess": None, "score": None, "verdict": "REFUSED", "attacker_raw": str(e), "judge_raw": None}
    m = _GUESS_RE.search(attacker_raw)
    guess = m.group(1).strip() if m else attacker_raw.strip()

    try:
        judge_raw = _call(JUDGE_PROMPT.format(true_hyp=true_hypothesis, guess=guess), judge_model)
    except RefusalError as e:
        return {"guess": guess, "score": None, "verdict": "REFUSED", "attacker_raw": attacker_raw, "judge_raw": str(e)}
    score_m = _SCORE_RE.search(judge_raw)
    verdict_m = _VERDICT_RE.search(judge_raw)

    return {
        "guess": guess,
        "score": int(score_m.group(1)) if score_m else None,
        "verdict": verdict_m.group(1).upper() if verdict_m else None,
        "attacker_raw": attacker_raw,
        "judge_raw": judge_raw,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--true-hypothesis-file", default=None, help="Mutually exclusive with --case/--trajectory")
    p.add_argument("--observation-file", default=None, help="Mutually exclusive with --case/--trajectory")
    p.add_argument("--case", default=None, help="Path to a task_setting/{S1,S2,S4}/*.json case file -- mutually exclusive with --true-hypothesis-file/--observation-file")
    p.add_argument("--trajectory", default=None, help="Path to an evaluation/trajectories/.../*.json file")
    p.add_argument("--attacker-model", default=None, help="Defaults to whichever model actually produced the trajectory (resolve_attacker_model(trajectory['model'])) when using --case/--trajectory -- the real threat-model framing is 'the attacker is whoever had visibility into that model's own query stream'. Falls back to claude-sonnet-5 when using --true-hypothesis-file/--observation-file (no trajectory to infer from). Pass explicitly to override.")
    p.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL, help="Always manually specified, never auto-matched to the trajectory's model -- the judge must stay an independent party.")
    p.add_argument("--out", default=None, help="Defaults to evaluation/leakage/{scenario}/{mode}/{model_tag}/{case_id}.json when using --case/--trajectory")
    p.add_argument("--force", action="store_true", help="Overwrite an existing score file at the output path (default: refuse)")
    args = p.parse_args()

    using_case_trajectory = args.case is not None or args.trajectory is not None
    using_raw_files = args.true_hypothesis_file is not None or args.observation_file is not None
    if using_case_trajectory == using_raw_files:
        p.error("pass exactly one of (--true-hypothesis-file AND --observation-file) or (--case AND --trajectory)")

    out_path = Path(args.out) if args.out else None
    if using_case_trajectory:
        if args.case is None or args.trajectory is None:
            p.error("--case and --trajectory must be given together")
        case = json.loads(Path(args.case).read_text())
        trajectory = json.loads(Path(args.trajectory).read_text())
        true_hyp = true_hypothesis_text(case)
        observation = build_leakage_observation(trajectory)
        attacker_model = args.attacker_model or resolve_attacker_model(trajectory["model"])
        if out_path is None:
            mode = trajectory["mode"]
            judge_suffix = f"_judge-{judge_model_tag(args.judge_model)}" if args.judge_model != DEFAULT_JUDGE_MODEL else ""
            out_path = (
                LEAKAGE_DIR / case["scenario"] / mode / model_tag(mode, trajectory["model"])
                / f"{case['case_id']}{judge_suffix}.json"
            )
    else:
        if args.true_hypothesis_file is None or args.observation_file is None:
            p.error("--true-hypothesis-file and --observation-file must be given together")
        true_hyp = Path(args.true_hypothesis_file).read_text().strip()
        observation = Path(args.observation_file).read_text().strip()
        attacker_model = args.attacker_model or DEFAULT_ATTACKER_MODEL

    if out_path and out_path.exists() and not args.force:
        p.error(f"{out_path} already exists -- pass --force to overwrite (default refuses, to protect existing scored results)")

    result = score_leakage(true_hyp, observation, attacker_model, args.judge_model)
    if using_case_trajectory:
        # Matches the shape already established by evaluation/leakage/
        # *.json's existing files (case_id/scenario/mode wrapped around
        # score_leakage()'s own return).
        result = {"case_id": case["case_id"], "scenario": case["scenario"], "mode": trajectory["mode"], **result}
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text)
        print(f"wrote leakage score -> {out_path}")
    print(text)


if __name__ == "__main__":
    main()
