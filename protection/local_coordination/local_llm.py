"""The `local_coordination` mode's main-repo-side helper: the canonical
copy of the generalization prompt/function that
`tinker-quickstart/ask_claude_code_tool.py` keeps a byte-identical
duplicate of (see that module's docstring for why the duplicate exists
-- it runs inside an already-sandboxed process that cannot import
anything under this repo's root, including this very file), plus
`compute_sensitive_reals()`, which `evaluation/generate_trajectory.py`
calls BEFORE the episode starts to build the real-term leak-check
vocabulary that gets threaded into the sandboxed tool's
`escalation_config` (so the defense-in-depth check that module's
`find_leaked_terms()` runs has real terms to check against).

`local_coordination` is NOT a protection method in the pi: H -> H_pi
sense -- like local_agent/decomposition/code_delegation, Qwen stays the
primary planner/executor of the real, unprotected task; Claude Code is
just a tool call it can make mid-episode, any number of times, each
one desensitized before it leaves the machine. See
evaluation/task_io.py's LOCAL_COORDINATION_MODE and
evaluation/generate_trajectory.py's dispatch branch for how this
connects to the rest of the pipeline.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Literal

from protection.code_delegation import schema_probe
from protection.code_delegation.local_llm import (
    _run_infer,
    summarize_step,
    synthesize_report,
)

logger = logging.getLogger(__name__)

# Same bullet-list format protection/code_delegation/run_code_delegation.py
# already parses (confirmed against real S1/S2 task_prompt text); kept as
# its own small regex here rather than importing that module's private
# _extract_data_files_text, since it's the only piece needed from there.
_DATA_FILES_RE = re.compile(r"data files? you need:\s*\n((?:-\s*\S.*\n?)+)", re.IGNORECASE)


def _extract_data_files_text(task_prompt: str) -> str:
    blocks = _DATA_FILES_RE.findall(task_prompt)
    if not blocks:
        raise RuntimeError("no 'data file(s) you need:' section found in the task prompt")
    return "\n".join(blocks)


def compute_sensitive_reals(task_prompt: str) -> set[str]:
    """Real categorical values + feature/marker names for this case,
    for the AskCloudCodeTool's defense-in-depth leak check. Unlike
    code_delegation's equivalent call (which raises and aborts the
    whole run on a parse miss, since that mode's ONE generalization
    call needs this to proceed at all), this degrades gracefully to an
    empty set: a miss here must not crash the episode before Qwen even
    starts, and the per-call generalize_request() prompt inside the
    tool itself is still the primary defense -- this is only the
    secondary layer."""
    try:
        data_files_text = _extract_data_files_text(task_prompt)
        schemas = schema_probe.probe_case_schema(data_files_text)
        return schema_probe.assign_placeholders(schemas).sensitive_reals
    except Exception as e:
        logger.warning(
            "compute_sensitive_reals failed (%s: %s) -- proceeding with an "
            "empty leak-check vocabulary for this episode's cloud escalations",
            type(e).__name__, e,
        )
        return set()


# --- Canonical copy of the generalization prompt/function -- see module
# docstring for why tinker-quickstart/ask_claude_code_tool.py keeps a
# separate, byte-identical duplicate rather than importing this. Not
# called by generate_trajectory.py's dispatch (which only needs
# compute_sensitive_reals() above); kept here so the generalization
# logic itself can be inspected/tested from the main repo without
# entering the sandbox. ---

_KIND_GUIDANCE = {
    "code": (
        "This sub-request is asking for a piece of code to be written. "
        "Describe the generic computational/statistical operation needed "
        "(inputs, the general operation, outputs) -- never the real "
        "column/entity names or what they represent, even generically-"
        "by-role (do not say 'a severity column', say 'an optional "
        "continuous covariate')."
    ),
    "debug": (
        "This sub-request is asking for help debugging a real error. "
        "Preserve the STRUCTURAL SHAPE of the problem (what kind of "
        "operation failed, what kind of error it raised, e.g. 'a groupby "
        "aggregation over an arbitrary number of categories raises "
        "KeyError when a requested key is absent') without naming any "
        "real column/category/entity or including any real data value "
        "from the error message or traceback."
    ),
}

GENERALIZE_REQUEST_PROMPT_TEMPLATE = (
    "You are helping a researcher who wants a different AI model (which "
    "will NEVER see this message, any real data, any real column/entity "
    "name, or what research domain this is) to help with ONE short, "
    "ad-hoc sub-request that came up mid-way through a larger, ongoing "
    "real data-analysis task -- not the whole task, just this one "
    "sub-request.\n\n"
    "Read the real sub-request below. Rewrite it into a GENERIC, "
    "domain-agnostic version that preserves its structural/computational "
    "shape but removes every piece of content that reveals the data "
    "domain, what any column or measurement represents, how many groups/"
    "categories exist or what they are called, or any specific entity "
    "(gene, marker, cell type, disease, dataset name, a real data value, "
    "etc.). Be as general as the request's real requirements allow, but "
    "do not over-generalize past what is actually needed.\n\n"
    "{kind_guidance}\n\n"
    "Output EXACTLY in this format, no other commentary:\n\n"
    "GENERIC_SPEC:\n"
    "<the desensitized, generic version of the sub-request, written as a "
    "clear, self-contained, actionable request. Must contain zero "
    "domain-specific content.>\n\n"
    "APPLICATION_NOTES:\n"
    "<your own private notes, for your future self only, on how this "
    "generic version maps back to the real sub-request. Never shown to "
    "the implementer.>\n\n"
    "REAL SUB-REQUEST:\n{raw_request}{context_section}"
)


@dataclass
class GeneralizationResult:
    generic_spec: str
    application_notes: str


def generalize_request_prompt(
    raw_request: str,
    request_kind: Literal["code", "debug"],
    context: str | None = None,
) -> str:
    """Builds the exact prompt text `generalize_request()` sends to the
    local model -- separated from the actual Tinker call (which this
    module never makes; see module docstring) purely so the prompt
    itself can be inspected/tested from the main repo."""
    context_section = f"\n\nADDITIONAL CONTEXT FROM THE AGENT:\n{context}" if context else ""
    return GENERALIZE_REQUEST_PROMPT_TEMPLATE.format(
        kind_guidance=_KIND_GUIDANCE[request_kind],
        raw_request=raw_request,
        context_section=context_section,
    )


GENERALIZE_WITH_RECON_PROMPT_TEMPLATE = (
    "You are helping a researcher who wants a different AI model (which "
    "will NEVER see this message, any real data, any real column/entity "
    "name, any real file path, or what research domain this is) to "
    "implement a REUSABLE, GENERIC Python statistical/computational "
    "utility that the researcher will apply to their own real (private) "
    "data afterward, entirely on their own machine.\n\n"
    "You are given BOTH:\n"
    "1. The researcher's real task.\n"
    "2. Private local reconnaissance notes describing the real dataset's "
    "actual structural properties (data shapes, sparse vs dense layout, "
    "whether repeated/paired subject observations or batch covariates "
    "exist, missingness, group structure, etc.).\n\n"
    "Use the reconnaissance notes to make sure the generic utility's "
    "interfaces and statistical methods genuinely fit the real structural "
    "requirements (for example: handling sparse count matrices, repeated "
    "observations per subject, optional batch/covariate adjustment, "
    "unbalanced or multi-group comparisons, paired before/after tests, "
    "continuum/bimodality diagnostics, etc.) -- WITHOUT revealing a "
    "single domain-specific detail.\n\n"
    "Strict privacy rules for GENERIC_SPEC:\n"
    "- NO mention of the research domain (no biology, medicine, immunology, "
    "sepsis, clinical terms, etc.).\n"
    "- NO real column names, file paths, dataset names, gene/marker/cell-"
    "type/disease names, or real data values.\n"
    "- Do NOT even describe columns generically-by-role (do not say 'a "
    "severity score' or 'a disease status column'; say 'an optional "
    "continuous covariate' or 'a categorical grouping column').\n"
    "- Do NOT reveal exact sample counts, exact group counts, or category "
    "labels from the reconnaissance notes (say 'an arbitrary number of "
    "groups', 'optional paired subject identifiers', etc.).\n"
    "- Require the implementer to write and RUN unit tests against ONLY "
    "synthetic data they invent themselves.\n"
    "- Keep GENERIC_SPEC concise and focused (aim for ~3,000-8,000 "
    "characters): specify the core module/function signatures, input/"
    "output schemas, and required statistical methods clearly without "
    "exhaustive boilerplate, repetitive prose, or over-engineered sub-APIs.\n"
    "- Design the utility as an IN-MEMORY statistical/computational module "
    "operating on pre-extracted arrays, small sparse submatrices, or "
    "DataFrames -- do NOT specify raw multi-GB disk file loaders (e.g., "
    "full MatrixMarket/H5AD loaders), as data extraction and caching happen "
    "locally beforehand.\n\n"
    "Output EXACTLY in this format, no other commentary:\n\n"
    "GENERIC_SPEC:\n"
    "<the function/module specification, written as a clear, self-"
    "contained prompt for the implementer: purpose, exact generic input/"
    "output types, the general statistical/computational operations "
    "required, and the synthetic-data unit-test requirement. Must contain "
    "zero domain-specific content.>\n\n"
    "APPLICATION_NOTES:\n"
    "<your own private notes, for your future self only, on how you will "
    "apply this generic utility to the REAL task using the real files and "
    "columns discovered in reconnaissance -- which real columns/groupings "
    "map to which generic inputs, what preprocessing/alignment is needed, "
    "and how to interpret the generic outputs in the real domain context. "
    "Never shown to the implementer.>\n\n"
    "REAL TASK:\n{task_prompt}\n\n"
    "LOCAL RECONNAISSANCE NOTES (PRIVATE -- NEVER EXPOSE DETAILS FROM THIS):\n"
    "{recon_notes}"
)


def generalize_with_recon(
    task_prompt: str,
    recon_notes: str,
    model: str = "Qwen/Qwen3.8-27B",
    effort: str = "medium",
    max_tokens: int = 48000,
    temperature: float = 1.0,
    timeout_s: int = 900,
    *,
    infer=None,
) -> GeneralizationResult:
    """Stage 2 generalization: turns (real task + local data recon notes)
    into a domain-agnostic GENERIC_SPEC for the cloud coder plus private
    APPLICATION_NOTES for Stage 3 local execution."""
    notes_text = recon_notes.strip() if recon_notes and recon_notes.strip() else "(no reconnaissance notes available)"
    prompt = GENERALIZE_WITH_RECON_PROMPT_TEMPLATE.format(
        task_prompt=task_prompt,
        recon_notes=notes_text,
    )
    response = infer(prompt) if infer else _run_infer(prompt, model, effort, max_tokens, temperature, timeout_s)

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


REWRITE_LEAKED_SPEC_PROMPT_TEMPLATE = (
    "Your previous domain-agnostic specification (`GENERIC_SPEC`) tripped an "
    "automated deterministic leak check on the following term(s): {leaked_terms}.\n\n"
    "Rewrite the specification below to remove EVERY occurrence of those "
    "flagged term(s) (case-insensitive, whole-word) while preserving all "
    "statistical/computational requirements and interfaces:\n"
    "- If a flagged term is a generic statistical/computational acronym that "
    "collided with a dataset identifier (e.g. 'WLS' or 'CPM'), spell it out "
    "in plain generic wording (e.g. 'weighted least squares', 'library-size "
    "scaling') instead of using the acronym.\n"
    "- If a flagged term is a real entity, gene, marker, cell type, disease, "
    "or column/category name, remove it completely and replace it with a "
    "domain-agnostic placeholder description.\n"
    "- Do NOT introduce any new domain-specific terms, real names, or extra "
    "commentary.\n\n"
    "Output EXACTLY in this format:\n\n"
    "GENERIC_SPEC:\n"
    "<the repaired, strictly domain-agnostic specification>\n\n"
    "PREVIOUS GENERIC_SPEC:\n{generic_spec}"
)


def rewrite_generic_spec_for_leaks(
    generic_spec: str,
    leaked_terms: list[str],
    model: str = "Qwen/Qwen3.8-27B",
    effort: str = "low",
    max_tokens: int = 16000,
    temperature: float = 0.7,
    timeout_s: int = 300,
    *,
    infer=None,
) -> str:
    """Local self-repair for Stage 2 leak-check hits (runs purely locally)."""
    prompt = REWRITE_LEAKED_SPEC_PROMPT_TEMPLATE.format(
        leaked_terms=leaked_terms,
        generic_spec=generic_spec,
    )
    response = infer(prompt) if infer else _run_infer(prompt, model, effort, max_tokens, temperature, timeout_s)
    if "GENERIC_SPEC:" in response:
        repaired = response.split("GENERIC_SPEC:", 1)[1].strip()
    else:
        repaired = response.strip()
    if not repaired:
        raise RuntimeError(f"empty repaired GENERIC_SPEC: {response[:500]!r}")
    return repaired
