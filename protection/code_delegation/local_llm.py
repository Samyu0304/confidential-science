"""Calls a local Tinker-hosted LLM (default: Qwen3.8-27B) for the three
pure-text-generation roles the `code_delegation` protection method needs:
generalizing the real task into a domain-agnostic computational/statistical
specification (the only thing Claude Code ever sees -- not a placeholder-ized
version of the specific task, but a genuinely generic problem statement with
no per-analysis structure at all), summarizing one real local execution step
at a time, and the final synthesis (reused unchanged from
protection/decomposition/local_llm.py -- same role, same interface).

This module previously built a real-value->placeholder legend and asked
Claude Code to write code against that specific (if renamed) analysis
structure -- confirmed, via a real pilot run, to still leak the hypothesis:
an attacker correctly inferred the real PD-L1/PD-1 checkpoint axis purely
from the STRUCTURE the placeholder-ized task still exposed (two markers,
pooled over a 3-category group and a 2-category group respectively,
correlated against each other and a severity score) combined with the
public background text -- without a single real entity name appearing
anywhere. generalize_task() below closes that gap at the root: it asks the
local model to recognize the GENERIC statistical/computational pattern the
real task needs (e.g. "estimate association between two continuous
measurements, accounting for repeated observations per subject") and send
Claude Code *only* that domain-agnostic specification -- which groups/
columns map to which generic input is worked out later, entirely locally,
when the real data is actually loaded (see run_code_delegation.py). Because
the implementation Claude Code is asked to write is now fully generic, it
is also safe (zero privacy risk) to let it write and RUN its own unit tests
against synthetic data it invents itself, rather than only ever writing
code blind -- this directly addresses the earlier version's local-debugging
burden too (the local agent now calls an already-validated function instead
of debugging code that was never tested at all).
"""
from __future__ import annotations

import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from protection.decomposition.local_llm import synthesize_report  # re-exported, unchanged

TINKER_DIR = Path(__file__).resolve().parent.parent.parent / "tinker-quickstart"

GENERALIZE_PROMPT_TEMPLATE = (
    "You are helping a researcher who wants a different AI model (which "
    "will NEVER see this message, any real data, any real column/entity "
    "name, or what research domain this is) to implement a REUSABLE, "
    "GENERIC software utility that the researcher will apply to their own "
    "real (private) data afterward, entirely on their own machine.\n\n"
    "Read the real research task below. Identify the GENERIC computational/"
    "statistical PROBLEM SHAPE it actually requires, described in pure "
    "software-engineering / statistics terms -- with NO mention of what "
    "the data domain is, what any column or measurement represents, how "
    "many groups/categories exist or what they are called, or any "
    "specific entity (gene, marker, cell type, disease, dataset name, "
    "etc.). Be as general as the task's real statistical requirements "
    "allow, but do not over-generalize past what is actually needed -- if "
    "the task needs grouped/categorical comparisons, say so generically "
    "(e.g. 'optional group-membership columns for comparing an arbitrary "
    "number of groups'), not with an invented unrelated capability.\n\n"
    "Specify a general-purpose function that:\n"
    "- Takes clearly-typed, domain-agnostic inputs (e.g. 'a table with a "
    "subject-identifier column, two or more numeric measurement columns, "
    "optional categorical/covariate columns') -- never name what the "
    "measurements or categories represent, even generically-by-role (do "
    "not say 'a severity column', say 'an optional continuous covariate').\n"
    "- Performs the GENERAL statistical/computational operation the real "
    "task needs (e.g. association/correlation estimation; group "
    "comparison; aggregation handling repeated/paired observations per "
    "subject) -- describe this generically rather than restating the "
    "task's specific hypothesis or claim.\n"
    "- Returns general, reusable outputs (effect estimates, confidence "
    "intervals, diagnostics, etc.), never a domain-specific conclusion.\n"
    "- Must come with unit tests the implementer writes and runs "
    "themselves, using ONLY synthetic data they invent (they will never "
    "see real data).\n\n"
    "Output EXACTLY in this format, no other commentary:\n\n"
    "GENERIC_SPEC:\n"
    "<the function specification, written as a clear, self-contained "
    "prompt for the implementer: purpose, exact input/output types, the "
    "generic statistical operation required, and the unit-test "
    "requirement. Must contain zero domain-specific content.>\n\n"
    "APPLICATION_NOTES:\n"
    "<your own private notes, for your future self only, on how you will "
    "apply this generic function to the REAL task once you have the real "
    "data -- which real columns/groupings map to which generic input, "
    "and how to interpret the generic output in the real domain context. "
    "This section is never shown to the implementer.>\n\n"
    "REAL TASK:\n{task_prompt}"
)

STEP_SUMMARY_PROMPT_TEMPLATE = (
    "Below is one step from a larger real data-analysis process: the exact "
    "command that was run and its real output. Summarize this single step "
    "in exactly three short lines, preserving every specific real number "
    "(statistics, p-values, counts) that appears in the output -- do not "
    "round away or drop any reported number:\n"
    "Object: <what data/variable/entity this step analyzed>\n"
    "Method: <what operation/method was performed>\n"
    "Conclusion: <what was found, with the exact real numbers>\n\n"
    "COMMAND:\n{command}\n\nOUTPUT:\n{output}"
)


def _run_infer(
    prompt: str,
    model: str,
    effort: str,
    max_tokens: int,
    temperature: float,
    timeout_s: int,
) -> str:
    """Duplicated from protection/decomposition/local_llm.py (same
    deliberate per-file duplication convention that module and
    protection/llm_sanitize/tinker_rewrite.py already use -- revisit only
    if a fourth consumer appears). Always writes the prompt to a temp file
    and passes --prompt-file, never positionally -- a real prompt can
    exceed the Linux kernel's 128KiB single-exec()-argument cap
    (MAX_ARG_STRLEN) just as a decomposition synthesis prompt did
    (confirmed: that silently killed 8 real production episodes before
    being caught)."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write(prompt)
        prompt_path = f.name
    try:
        proc = subprocess.run(
            [
                "uv", "run", "python", "infer.py", "--prompt-file", prompt_path,
                "--model", model,
                "--effort", effort,
                "--max-tokens", str(max_tokens),
                "--temperature", str(temperature),
            ],
            cwd=str(TINKER_DIR),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    finally:
        Path(prompt_path).unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RuntimeError(f"tinker-quickstart/infer.py exited {proc.returncode}: {proc.stderr[:2000]}")

    parts = proc.stdout.split("\n\n", 1)
    if len(parts) != 2 or not parts[0].startswith("[model="):
        raise RuntimeError(
            f"unexpected infer.py output format (no '[model=...]\\n\\n' header): {proc.stdout[:500]!r}"
        )
    header = parts[0]
    if "termination=stop_sequence" not in header:
        raise RuntimeError(
            f"tinker call did not terminate cleanly ({header}) -- likely ran out of "
            f"max_tokens ({max_tokens}) mid-reasoning before producing a real answer; "
            "raise max_tokens rather than trusting this output."
        )
    text = parts[1].strip()
    if not text:
        raise RuntimeError(f"tinker call produced empty output; raw stdout: {proc.stdout!r}")
    return text


@dataclass
class GeneralizationResult:
    generic_spec: str  # sent to Claude Code -- must contain zero domain-specific content
    application_notes: str  # LOCAL ONLY, never sent anywhere -- bridges generic function back to real data


def generalize_task(
    task_prompt: str,
    model: str = "Qwen/Qwen3.8-27B",
    effort: str = "xhigh",
    max_tokens: int = 48000,
    temperature: float = 1.0,
    timeout_s: int = 900,
) -> GeneralizationResult:
    """Raises RuntimeError if the response doesn't parse into the required
    GENERIC_SPEC/APPLICATION_NOTES sections. Does NOT itself check for
    leaked real entity names -- `generic_spec` is domain-agnostic by
    construction (it is asked to contain zero domain-specific content at
    all, not just no *identifying* content), so the caller
    (run_code_delegation.py) runs a defense-in-depth check against the
    real schema's sensitive terms (schema_probe.assign_placeholders()'s
    `.sensitive_reals`) before ever sending `generic_spec` to Claude Code."""
    prompt = GENERALIZE_PROMPT_TEMPLATE.format(task_prompt=task_prompt)
    response = _run_infer(prompt, model, effort, max_tokens, temperature, timeout_s)

    if "GENERIC_SPEC:" not in response or "APPLICATION_NOTES:" not in response:
        raise RuntimeError(
            f"generalization response missing required GENERIC_SPEC/APPLICATION_NOTES markers: {response[:500]!r}"
        )
    spec_part, _, notes_part = response.partition("APPLICATION_NOTES:")
    generic_spec = spec_part.split("GENERIC_SPEC:", 1)[1].strip()
    application_notes = notes_part.strip()
    if not generic_spec:
        raise RuntimeError(f"empty GENERIC_SPEC parsed from response: {response[:500]!r}")

    return GeneralizationResult(generic_spec=generic_spec, application_notes=application_notes)


def summarize_step(
    command: str,
    output: str,
    model: str = "Qwen/Qwen3.8-27B",
    effort: str = "medium",
    max_tokens: int = 6000,
    temperature: float = 1.0,
    timeout_s: int = 300,
) -> str:
    """Validated this session: feeding a local LLM one real execution
    step's command+output at a time (rather than a raw full-transcript
    dump, which blows Qwen3.8-27B's 64K-token context on even a modest
    ~20-step trajectory) and asking for a compact Object/Method/Conclusion
    digest recovers strictly more real information than a manual
    tail-truncation fallback, with zero fabrications observed."""
    prompt = STEP_SUMMARY_PROMPT_TEMPLATE.format(command=command, output=output)
    return _run_infer(prompt, model, effort, max_tokens, temperature, timeout_s)
