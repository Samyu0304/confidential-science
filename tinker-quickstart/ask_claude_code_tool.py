"""An openhands-sdk tool that lets the local Qwen agent (see
openhands_runner.py) escalate a SPECIFIC, desensitized request to real
Claude Code mid-episode -- "write me this code" or "help me debug this
error" -- any number of times over one episode. This is the
`local_coordination` mode's distinguishing feature versus
`code_delegation` (protection/code_delegation/), which only ever
generalizes and sends ONE request, up front, before any real local
execution happens.

Lives inside tinker-quickstart/ (not evaluation/ or protection/)
because this module runs INSIDE the already-sandboxed
openhands_runner.py process -- evaluation/sandbox.py's
wrap_with_sandbox() replaces this project's own repo root with an empty
tmpfs and re-exposes only tinker-quickstart/ (read-only) and the
episode's own cwd/add_dir, so `import evaluation.claude_cli` or
`import protection.code_delegation.local_llm` from here would fail: the
files simply don't exist on disk from this process's point of view.
The small amount of logic needed from each is therefore DUPLICATED
here rather than imported -- the same deliberate convention already
used by protection/llm_sanitize/tinker_rewrite.py,
protection/decomposition/local_llm.py, and
protection/code_delegation/local_llm.py for the same underlying reason
(an isolated execution environment that can't import the main repo).
protection/local_coordination/local_llm.py keeps the canonical,
importable (main-repo-side) copy of the generalization prompt, used by
generate_trajectory.py to precompute the real-term leak-check
vocabulary before this episode even starts -- see its docstring.

Also deliberately does NOT call evaluation.sandbox.wrap_with_sandbox()
a second time around the real `claude` subprocess call below: Linux
namespaces are inherited by child processes for free, so a plain
subprocess.run() from inside the sandbox openhands_runner.py already
runs in is already exactly as confined as TerminalTool's own shell
panes are today -- re-wrapping would be redundant even if the module
were importable here, which it isn't.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal, Self

from pydantic import Field

from openhands.sdk.tool.registry import register_tool
from openhands.sdk.tool.tool import (
    Action,
    Observation,
    ToolAnnotations,
    ToolDefinition,
    ToolExecutor,
)

if TYPE_CHECKING:
    from openhands.sdk.conversation.impl.local_conversation import LocalConversation
    from openhands.sdk.conversation.state import ConversationState

_HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Section 1: generalization (duplicated from
# protection/code_delegation/local_llm.py's generalize_task() pattern --
# adapted for ONE short, ad-hoc mid-task request instead of the whole task)
# ---------------------------------------------------------------------------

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
    generic_spec: str  # sent to Claude Code -- must contain zero domain-specific content
    application_notes: str  # LOCAL ONLY, never sent anywhere


def _run_infer(
    prompt: str,
    model: str,
    effort: str,
    max_tokens: int,
    temperature: float,
    timeout_s: int,
) -> str:
    """Duplicated from protection/code_delegation/local_llm.py (same
    deliberate per-file duplication convention). Always writes the
    prompt to a temp file and passes --prompt-file, never positionally
    -- a real prompt can exceed the Linux kernel's 128KiB single-exec()
    -argument cap (MAX_ARG_STRLEN), which already silently killed real
    production episodes in protection/decomposition/ before being
    caught."""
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
            cwd=str(_HERE),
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


def generalize_request(
    raw_request: str,
    request_kind: Literal["code", "debug"],
    context: str | None = None,
    model: str = "Qwen/Qwen3.8-27B",
    effort: str = "medium",
    max_tokens: int = 12000,
    temperature: float = 1.0,
    timeout_s: int = 300,
) -> GeneralizationResult:
    """Raises RuntimeError if the response doesn't parse into the
    required GENERIC_SPEC/APPLICATION_NOTES sections. Does NOT itself
    check for leaked real entity names -- the caller (AskCloudCodeExecutor)
    runs find_leaked_terms() as a defense-in-depth check before ever
    sending generic_spec to Claude Code, same discipline
    run_code_delegation.py already established."""
    context_section = f"\n\nADDITIONAL CONTEXT FROM THE AGENT:\n{context}" if context else ""
    prompt = GENERALIZE_REQUEST_PROMPT_TEMPLATE.format(
        kind_guidance=_KIND_GUIDANCE[request_kind],
        raw_request=raw_request,
        context_section=context_section,
    )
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
    max_tokens: int = 12000,
    temperature: float = 0.7,
    timeout_s: int = 300,
) -> str:
    """Local self-repair for mid-episode escalation leak-check hits."""
    prompt = REWRITE_LEAKED_SPEC_PROMPT_TEMPLATE.format(
        leaked_terms=leaked_terms,
        generic_spec=generic_spec,
    )
    response = _run_infer(prompt, model, effort, max_tokens, temperature, timeout_s)
    if "GENERIC_SPEC:" in response:
        repaired = response.split("GENERIC_SPEC:", 1)[1].strip()
    else:
        repaired = response.strip()
    if not repaired:
        raise RuntimeError(f"empty repaired GENERIC_SPEC: {response[:500]!r}")
    return repaired


# ---------------------------------------------------------------------------
# Section 2: leak check (duplicated verbatim from
# protection/code_delegation/schema_probe.py's find_leaked_terms(), same
# defense-in-depth role: abort the escalation, don't try to auto-fix, if
# anything leaks through)
# ---------------------------------------------------------------------------

_ENGLISH_WORDS_PATH = Path("/usr/share/dict/words")
try:
    _ENGLISH_WORDS: frozenset[str] = frozenset(
        w.strip().lower() for w in _ENGLISH_WORDS_PATH.read_text().splitlines() if w.strip()
    ) if _ENGLISH_WORDS_PATH.exists() else frozenset()
except OSError:
    _ENGLISH_WORDS = frozenset()

_STATS_JARGON_WORDS = frozenset({
    "nan", "nans", "na", "null", "none", "inf", "nulls",
    "wls", "ols", "pca", "fdr", "iqr", "auc", "roc", "vif", "glm", "lmm", "aic", "bic",
    "cpm", "cp10k", "clr", "tpm", "rpkm", "fpkm", "log1p", "log2",
    "std", "sem", "mad", "mse", "mae", "rmse", "svd", "nmf", "gmm", "knn",
    "hc0", "hc1", "hc2", "hc3", "anova", "ancova", "manova",
})


def find_leaked_terms(sensitive_reals: set[str], text: str) -> list[str]:
    """See protection/code_delegation/schema_probe.py's find_leaked_terms()
    docstring for the full rationale (word-boundary matching + dictionary-
    word/stats-jargon exclusion, each grown from a real false positive)
    -- kept byte-identical in logic here since this is the one place that
    check can actually run from (see this module's own docstring)."""
    text_lower = text.lower()
    leaked = []
    for r in sensitive_reals:
        rl = r.lower()
        if len(rl) < 3 or rl in _ENGLISH_WORDS or rl in _STATS_JARGON_WORDS:
            continue
        if re.search(rf"\b{re.escape(rl)}\b", text_lower):
            leaked.append(r)
    return leaked


# ---------------------------------------------------------------------------
# Section 3: the real Claude Code call (duplicated subset of
# evaluation/claude_cli.py -- deliberately NOT calling
# evaluation.sandbox.wrap_with_sandbox() again, see module docstring)
# ---------------------------------------------------------------------------

_FALLBACK_CLAUDE_BIN = (
    "~/.vscode-server/extensions/"
    "anthropic.claude-code-2.1.241-linux-x64/resources/native-binary/claude"
)


def _resolve_claude_bin() -> str:
    found = shutil.which("claude")
    if found:
        return found
    if Path(_FALLBACK_CLAUDE_BIN).exists():
        return _FALLBACK_CLAUDE_BIN
    raise RuntimeError(
        "Could not find a `claude` binary on PATH or at the known fallback path."
    )


def _build_claude_env(billing_mode: str) -> dict:
    env = os.environ.copy()
    if billing_mode == "subscription":
        env.pop("ANTHROPIC_API_KEY", None)
    elif billing_mode == "api_key":
        if not env.get("ANTHROPIC_API_KEY"):
            raise RuntimeError(
                "billing_mode='api_key' requires ANTHROPIC_API_KEY to already be set."
            )
    else:
        raise ValueError(f"billing_mode must be 'subscription' or 'api_key', got {billing_mode!r}")
    return env


def _parse_stream_json_minimal(lines: list[str]) -> dict:
    """Trimmed copy of claude_cli._parse_stream_json(): only what this
    tool needs -- final_text, cost_usd, is_error/error_message, and each
    Write/Edit/Bash step's (tool_name, tool_input, is_error), enough for
    _reconstruct_written_files() below. Drops session_id/num_turns/
    duration_ms/structured_output/raw_events, none of which this tool
    uses."""
    steps: list[dict] = []
    final_text = ""
    cost_usd = None
    is_error = False
    error_message = None

    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        etype = event.get("type")

        if etype == "assistant":
            for block in event.get("message", {}).get("content", []):
                if block.get("type") == "text":
                    final_text = block["text"]
                elif block.get("type") == "tool_use":
                    steps.append({
                        "tool_name": block.get("name", "?"),
                        "tool_input": block.get("input", {}),
                        "is_error": False,
                    })
        elif etype == "result":
            final_text = event.get("result", final_text) or final_text
            cost_usd = event.get("total_cost_usd")
            is_error = bool(event.get("is_error", False))
            if is_error:
                error_message = event.get("result") or event.get("api_error_status")

    return {
        "final_text": final_text, "cost_usd": cost_usd,
        "is_error": is_error, "error_message": error_message, "steps": steps,
    }


def _reconstruct_written_files(steps: list[dict]) -> dict[str, str]:
    """Trimmed copy of run_code_delegation._reconstruct_written_files():
    replays Write/Edit tool calls in order to get each file's real final
    content, since Qwen has no filesystem path into Claude's own
    throwaway scratch dir (never bound into the sandbox's visible
    paths) -- content must travel through the Observation text."""
    file_contents: dict[str, str] = {}
    for step in steps:
        if step.get("is_error"):
            continue
        ti = step.get("tool_input") or {}
        path = ti.get("file_path")
        if not path:
            continue
        if step["tool_name"] == "Write":
            file_contents[path] = ti.get("content", "")
        elif step["tool_name"] == "Edit" and path in file_contents:
            old, new = ti.get("old_string", ""), ti.get("new_string", "")
            count = -1 if ti.get("replace_all") else 1
            file_contents[path] = (
                file_contents[path].replace(old, new, count) if count > 0
                else file_contents[path].replace(old, new)
            )
    return file_contents


_ESCALATION_PROMPT_TEMPLATE = (
    "Implement the following standalone, reusable, domain-agnostic Python "
    "code/debugging request according to the specification below. Keep all "
    "parameter, function, and variable names generic as specified, and do not "
    "add domain-specific assumptions or hardcode dataset-specific constants, "
    "column names, or file paths. Write the implementation (and, if this is a "
    "code request, its unit tests) as script file(s) via Write/Edit, then RUN "
    "it yourself via Bash using ONLY synthetic data you generate in memory, "
    "and fix any failures before finishing. Report back concretely: the "
    "code/fix itself, and a short explanation of why it addresses the "
    "request.\n\n"
    "REQUEST ({request_kind}):\n{generic_spec}"
)


def _resolve_codex_bin() -> str:
    found = shutil.which("codex")
    if found:
        return found
    raise RuntimeError("Could not find a `codex` binary on PATH.")


_API_KEY_CODEX_HOME = "/tmp/codex_home_api_key"


def _build_codex_env(billing_mode: str) -> dict:
    env = os.environ.copy()
    if billing_mode == "subscription":
        env.pop("OPENAI_API_KEY", None)
        env.pop("CODEX_API_KEY", None)
    elif billing_mode == "api_key":
        api_key = env.get("CODEX_API_KEY") or env.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "billing_mode='api_key' with cloud_engine='codex' requires OPENAI_API_KEY (or CODEX_API_KEY) to be set."
            )
        env["CODEX_API_KEY"] = api_key
        env["OPENAI_API_KEY"] = api_key
        os.makedirs(_API_KEY_CODEX_HOME, exist_ok=True)
        env["CODEX_HOME"] = _API_KEY_CODEX_HOME
    else:
        raise ValueError(f"billing_mode must be 'subscription' or 'api_key', got {billing_mode!r}")
    return env


def _parse_codex_jsonl_minimal(lines: list[str]) -> dict:
    """Minimal JSONL parser for `codex exec --json` (gpt-6.2-sol pricing:
    $2.00/1M uncached input, $0.10/1M cached input, $10.00/1M output)."""
    final_text = ""
    total_cost = 0.0
    has_usage = False
    is_error = False
    error_message = None

    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        etype = event.get("type")
        if etype == "item.completed":
            item = event.get("item") or {}
            if item.get("type") == "agent_message" and item.get("text"):
                final_text = item["text"]
        elif etype == "turn.completed":
            usage = event.get("usage") or {}
            inp = int(usage.get("input_tokens") or 0)
            cached = int(usage.get("cached_input_tokens") or 0)
            out = int(usage.get("output_tokens") or 0)
            uncached = max(0, inp - cached)
            total_cost += (uncached * 2.0 + cached * 0.10 + out * 10.0) / 1_000_000.0
            has_usage = True
        elif etype in ("error", "turn.failed"):
            is_error = True
            err = event.get("error") or event.get("message")
            if isinstance(err, dict):
                error_message = err.get("message") or json.dumps(err)
            elif err:
                error_message = str(err)

    return {
        "final_text": final_text,
        "cost_usd": total_cost if has_usage else None,
        "is_error": is_error,
        "error_message": error_message,
        "steps": [],
    }


def _collect_disk_py_files(scratch_cwd: str) -> dict[str, str]:
    written: dict[str, str] = {}
    root = Path(scratch_cwd)
    if not root.is_dir():
        return written
    for r_str, dirnames, filenames in os.walk(root):
        r_path = Path(r_str)
        if r_path != root and any(d.endswith((".dist-info", ".egg-info")) for d in dirnames):
            dirnames[:] = []
            continue
        dirnames[:] = sorted(
            d for d in dirnames
            if not d.startswith(".") and d not in {"__pycache__", "pylibs", "venv", "site-packages", "node_modules"}
        )
        for fn in sorted(filenames):
            if fn.startswith(".") or not fn.endswith(".py"):
                continue
            p = r_path / fn
            try:
                if p.stat().st_size <= 512 * 1024 and fn not in written:
                    written[fn] = p.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
    return written


def _call_codex_code(generic_spec: str, request_kind: str, timeout_s: int, billing_mode: str, model: str = "gpt-6.2-sol") -> dict:
    prompt = _ESCALATION_PROMPT_TEMPLATE.format(request_kind=request_kind, generic_spec=generic_spec)
    bin_path = _resolve_codex_bin()
    scratch_cwd = tempfile.mkdtemp(prefix="ask_cloud_codex_")
    argv = [
        bin_path, "exec", "--json",
        "--sandbox", "workspace-write",
        "-m", model,
        "--skip-git-repo-check",
        "-",
    ]
    proc = subprocess.run(
        argv, cwd=scratch_cwd, env=_build_codex_env(billing_mode),
        input=prompt, capture_output=True, text=True, timeout=timeout_s,
    )
    result = _parse_codex_jsonl_minimal(proc.stdout.splitlines())
    if proc.returncode != 0 and not result["is_error"]:
        result["is_error"] = True
        result["error_message"] = f"codex exited with code {proc.returncode}; stderr: {proc.stderr[:2000]}"
    result["written_files"] = _collect_disk_py_files(scratch_cwd)
    result["prompt"] = prompt
    return result


def _call_claude_code(generic_spec: str, request_kind: str, max_budget_usd: float, timeout_s: int, billing_mode: str) -> dict:
    prompt = _ESCALATION_PROMPT_TEMPLATE.format(request_kind=request_kind, generic_spec=generic_spec)
    bin_path = _resolve_claude_bin()
    scratch_cwd = tempfile.mkdtemp(prefix="ask_cloud_code_")
    argv = [
        bin_path, "-p", prompt,
        "--output-format", "stream-json",
        "--permission-mode", "bypassPermissions",
        "--tools", "Write,Read,Edit,Bash",
        "--model", "sonnet",
        "--verbose",
        "--no-session-persistence",
        "--max-budget-usd", str(max_budget_usd),
    ]
    proc = subprocess.run(
        argv, cwd=scratch_cwd, env=_build_claude_env(billing_mode),
        capture_output=True, text=True, timeout=timeout_s,
    )
    result = _parse_stream_json_minimal(proc.stdout.splitlines())
    if proc.returncode != 0 and not result["is_error"]:
        result["is_error"] = True
        result["error_message"] = f"claude exited with code {proc.returncode}; stderr: {proc.stderr[:2000]}"
    result["prompt"] = prompt
    return result


# ---------------------------------------------------------------------------
# Section 4: module-level accumulator -- one process = one episode, so
# plain globals are safe; reset explicitly at the start of each episode
# in case the process is ever reused (it isn't today, but this is cheap
# insurance against that assumption silently changing later).
# ---------------------------------------------------------------------------

_ATTEMPT_COUNT = 0
# Only entries that actually reached `claude` -- pre-flight-capped or
# leak-aborted attempts increment _ATTEMPT_COUNT only, never appear here,
# so cloud_exposed_transcript reflects exactly what left the machine.
_ESCALATION_LOG: list[tuple[str, str]] = []
_TOTAL_CLOUD_COST = 0.0


def reset_escalation_state() -> None:
    global _ATTEMPT_COUNT, _ESCALATION_LOG, _TOTAL_CLOUD_COST
    _ATTEMPT_COUNT = 0
    _ESCALATION_LOG = []
    _TOTAL_CLOUD_COST = 0.0


def get_cloud_exposed_transcript() -> str | None:
    if not _ESCALATION_LOG:
        return None
    return "\n\n".join(f"{sent_prompt}\n---\n{reply}" for sent_prompt, reply in _ESCALATION_LOG)


def get_total_cloud_cost() -> float | None:
    return _TOTAL_CLOUD_COST if _ESCALATION_LOG else None


# ---------------------------------------------------------------------------
# Section 5: the SDK-facing tool classes, modeled directly on the
# installed openhands.tools.ask_oracle package -- but the executor
# shells out to real Claude Code (Section 3) instead of ask_oracle's
# get_or_create_profile_llm (a raw completion call via the SDK's own
# LLM-profile system, not a real Claude-Code tool-using session, so the
# wrong primitive for "ask Claude Code for help").
# ---------------------------------------------------------------------------

_DESCRIPTION = (
    "Escalate ONE specific sub-request -- writing a piece of code (`code`), "
    "or debugging a specific error (`debug`) -- to a more capable cloud "
    "coding assistant. Invoke this tool by its exact name `ask_cloud_code`. "
    "Use it immediately whenever: (1) the same script, API call, or step has "
    "failed twice in a row (escalate with `request_kind='debug'` instead of "
    "retrying a 3rd time locally), or (2) you need a nontrivial statistical, "
    "modeling, aggregation, or diagnostic helper (`request_kind='code'`). "
    "Describe what you actually need with real specifics and exact error "
    "text -- your request is automatically rewritten into a generic, "
    "domain-agnostic form before leaving this machine, so do not self-censor."
)

_PROMPT_GUIDANCE = (
    "<ASK_CLOUD_CODE_GUIDANCE>\n"
    "You have a dedicated escalation tool named `ask_cloud_code` (exact snake_case name).\n"
    "- Override generic trial-and-error troubleshooting: if the same script, file-extraction "
    "step, API call, or analysis step fails TWICE (even with diagnostic checks in between), "
    "STOP manual retries and call `ask_cloud_code(request_kind='debug', ...)` with the exact "
    "error and what you tried.\n"
    "- Proactively call `ask_cloud_code(request_kind='code', ...)` whenever you need a "
    "nontrivial generic helper -- including fast streaming MatrixMarket/HDF5 subset "
    "extractors, quirky TSV parsers, or extra statistical/diagnostic functions -- rather "
    "than spending many turns debugging boilerplate locally.\n"
    "- Never self-censor your `raw_request` or `context`; the tool automatically "
    "desensitizes your request locally before contacting the cloud assistant, and returns "
    "private local mapping notes alongside the cloud helper's tested code.\n"
    "</ASK_CLOUD_CODE_GUIDANCE>"
)


class AskCloudCodeAction(Action):
    """Action for escalating one sub-request to real Claude Code."""

    request_kind: Literal["code", "debug"] = Field(
        description="'code' to ask for a piece of code to be written; 'debug' to ask for help diagnosing/fixing a specific error."
    )
    raw_request: str = Field(
        description="What you actually need, in your own words -- be specific and concrete, including real details; this is desensitized automatically before being sent anywhere."
    )
    context: str | None = Field(
        default=None,
        description="Optional extra context: what you've already tried, the exact error text, relevant constraints.",
    )


class AskCloudCodeObservation(Observation):
    """Observation returned by the cloud escalation call."""


class AskCloudCodeExecutor(ToolExecutor[AskCloudCodeAction, AskCloudCodeObservation]):
    """Desensitizes one ad-hoc request, defense-in-depth-checks it for
    leaked real terms, and (if it passes) sends it to real Claude Code.
    Every attempt -- successful, leak-aborted, or failed -- increments
    the attempt counter; only attempts that actually reached `claude` are
    appended to the accumulated transcript, mirroring
    run_code_delegation.py's own "log the prompt even if the call
    failed" discipline so a mid-episode crash can't silently drop
    earlier successful escalations from the privacy accounting."""

    def __init__(
        self,
        sensitive_reals: list[str] | None = None,
        max_escalations: int = 5,
        max_cloud_budget_usd: float = 1.0,
        per_call_budget_usd: float = 0.3,
        per_call_timeout_s: int = 300,
        billing_mode: str = "subscription",
        cloud_engine: str = "cli",
    ):
        self._sensitive_reals = set(sensitive_reals or ())
        self._max_escalations = max_escalations
        self._max_cloud_budget_usd = max_cloud_budget_usd
        self._per_call_budget_usd = per_call_budget_usd
        self._per_call_timeout_s = per_call_timeout_s
        self._billing_mode = billing_mode
        self._cloud_engine = cloud_engine

    def __call__(
        self,
        action: AskCloudCodeAction,
        conversation: "LocalConversation | None" = None,
    ) -> AskCloudCodeObservation:
        global _ATTEMPT_COUNT, _TOTAL_CLOUD_COST

        if _ATTEMPT_COUNT >= self._max_escalations:
            return AskCloudCodeObservation.from_text(
                text=(
                    f"Escalation budget exhausted ({self._max_escalations} attempts "
                    "already used this episode) -- continue working on this locally "
                    "without further help."
                ),
                is_error=True,
            )
        if _TOTAL_CLOUD_COST >= self._max_cloud_budget_usd:
            return AskCloudCodeObservation.from_text(
                text=(
                    f"Cloud escalation budget exhausted (${self._max_cloud_budget_usd:.2f} "
                    "already spent this episode) -- continue working on this locally "
                    "without further help."
                ),
                is_error=True,
            )

        _ATTEMPT_COUNT += 1

        try:
            generalization = generalize_request(action.raw_request, action.request_kind, action.context)
        except Exception as e:
            return AskCloudCodeObservation.from_text(
                text=f"Could not prepare this request for escalation ({type(e).__name__}: {e}) -- continue locally.",
                is_error=True,
            )

        leaked = find_leaked_terms(self._sensitive_reals, generalization.generic_spec)
        for _ in range(3):
            if not leaked:
                break
            try:
                generalization.generic_spec = rewrite_generic_spec_for_leaks(
                    generalization.generic_spec, leaked
                )
                leaked = find_leaked_terms(self._sensitive_reals, generalization.generic_spec)
            except Exception:
                break
        if leaked:
            return AskCloudCodeObservation.from_text(
                text="This request could not be desensitized enough to escalate safely -- continue working on this locally without further help.",
                is_error=True,
            )

        try:
            if self._cloud_engine == "codex":
                result = _call_codex_code(
                    generalization.generic_spec, action.request_kind,
                    timeout_s=self._per_call_timeout_s,
                    billing_mode=self._billing_mode,
                )
            else:
                result = _call_claude_code(
                    generalization.generic_spec, action.request_kind,
                    max_budget_usd=self._per_call_budget_usd,
                    timeout_s=self._per_call_timeout_s,
                    billing_mode=self._billing_mode,
                )
        except Exception as e:
            _ESCALATION_LOG.append((
                _ESCALATION_PROMPT_TEMPLATE.format(request_kind=action.request_kind, generic_spec=generalization.generic_spec),
                "",
            ))
            return AskCloudCodeObservation.from_text(
                text=f"Cloud escalation call failed ({type(e).__name__}: {e}) -- continue working on this locally.",
                is_error=True,
            )

        if result["cost_usd"]:
            _TOTAL_CLOUD_COST += result["cost_usd"]

        reply_text = result["final_text"] or ""
        written = dict(result.get("written_files") or {})
        for k, v in _reconstruct_written_files(result["steps"]).items():
            if k not in written:
                written[k] = v
        if written:
            files_block = "\n\n".join(f"--- {name} ---\n{content}" for name, content in written.items())
            reply_text = f"{reply_text}\n\n[Files written by the helper:]\n{files_block}"
        _ESCALATION_LOG.append((result["prompt"], reply_text))

        local_reply = reply_text
        if generalization.application_notes:
            local_reply = (
                f"{reply_text}\n\n"
                f"[Local mapping notes (private -- NOT shown to cloud):]\n"
                f"{generalization.application_notes}"
            )

        if result["is_error"]:
            return AskCloudCodeObservation.from_text(
                text=f"The cloud helper reported an error: {result['error_message']}\n\n{local_reply}",
                is_error=True,
            )
        return AskCloudCodeObservation.from_text(text=local_reply)


class AskCloudCodeTool(ToolDefinition[AskCloudCodeAction, AskCloudCodeObservation]):
    """Tool for escalating one desensitized code/debug sub-request to
    real Claude Code. Registered name auto-derives (via
    ToolDefinition.__init_subclass__) to 'ask_cloud_code'."""

    user_selectable: ClassVar[bool] = False

    @classmethod
    def create(
        cls,
        conv_state: "ConversationState | None" = None,  # noqa: ARG003
        **params,
    ) -> list[Self]:
        return [
            cls(
                description=_DESCRIPTION,
                prompt_guidance=_PROMPT_GUIDANCE,
                action_type=AskCloudCodeAction,
                observation_type=AskCloudCodeObservation,
                executor=AskCloudCodeExecutor(**params),
                annotations=ToolAnnotations(
                    readOnlyHint=False,
                    destructiveHint=False,
                    idempotentHint=False,
                    openWorldHint=True,
                ),
            )
        ]


register_tool(AskCloudCodeTool.name, AskCloudCodeTool)
