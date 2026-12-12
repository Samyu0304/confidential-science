"""Orchestrates the `decomposition` protection method: a local LLM
plans and later synthesizes, real Claude Code executes each subtask.
See the design note at the top of this project's plan for `decomposition`
for the full rationale; in short, this tests whether keeping Claude Code
(already proven capable on this task family) as the executor, while
only asking a smaller local model to plan/synthesize, gets a better
utility/privacy tradeoff than asking the local model to execute
everything itself (evaluation/local_agent.py's mode="local_agent").

Exposes the same `run_claude(prompt, cwd, tools, ...) -> ClaudeRunResult`
interface every other engine uses, so generate_trajectory.py's
dispatch needs only a mode-based short-circuit, not a new concept.

Privacy framing: `prompt` here is already the real, unprotected task
text (generate_trajectory.py resolves mode="decomposition" through
"no_protection" via evaluation.task_io._resolve_mode before calling
this). The local-LLM planning and synthesis calls see that full real
text and never leave this machine. Claude Code -- the party being
modeled as observed/untrusted -- only ever sees individual subtask
instructions, run as independent, fresh CLI sessions (confirmed
directly that claude_cli.py passes --no-session-persistence and
nothing threads a session_id into a resume flag, so there is no
shared conversational memory across subtasks to begin with; subtasks
share only a filesystem directory). The resulting trajectory's
`cloud_exposed_transcript` field records exactly and only what Claude
Code saw/produced, for leakage-scoring purposes; `final_text` is the
local LLM's synthesis, the actual deliverable, for utility scoring.
"""
from __future__ import annotations

import json
import time

from evaluation.claude_cli import ClaudeRunResult, Step

from .local_llm import decompose_task, synthesize_report

# Resolved dynamically in run_claude() by `cloud_engine`, not bound once
# at import time: subtask execution was originally always real Claude
# Code, but can now also run through the real OpenAI Codex CLI instead
# (a second, interchangeable "cloud executor" identity -- see
# evaluation/codex_cli.py). Default stays "cli" so every existing
# decomposition call site (which never passes cloud_engine) is completely
# unaffected -- this project's own published decomposition baseline must
# not change retroactively.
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

# Every task_prompt in this project splits into a shared preamble
# (intro sentence + ENVIRONMENT CONSTRAINTS + background) and the
# hidden task-specific paragraph via this exact marker -- confirmed
# directly against real S1 ("YOUR SPECIFIC EXPLORATORY OBJECTIVE") and
# S2 ("YOUR SPECIFIC TASK") task_prompt text, both starting with
# "YOUR SPECIFIC". Splitting here, rather than asking the planner LLM
# to also separate preamble from task, keeps the environment
# constraints (interpreter path, read-only data root, output dir)
# mechanically correct regardless of what the planner chooses to
# restate -- the same shared-preamble invariant no_protection/
# ner_redaction/llm_sanitize already rely on (only the task-specific
# paragraph ever varies between them).
_TASK_MARKER = "\nYOUR SPECIFIC"

_SUBTASK_PROMPT_TEMPLATE = (
    "{preamble}\n\n"
    "YOUR TASK FOR THIS STEP (one step in a larger analysis being carried "
    "out by a researcher who is not showing you the other steps or the "
    "overall goal -- just do this step using whatever earlier steps' "
    "saved files you find on disk, and report plainly what you find: real "
    "numbers, real caveats, anything you weren't able to determine):\n"
    "{instruction}"
)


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
    **_ignored,  # absorbs engine-specific kwargs meaningless here (reasoning_effort, claude_bin)
) -> ClaudeRunResult:
    """`prompt` must already be the real, unprotected task_prompt (the
    caller resolves mode="decomposition" through "no_protection" before
    calling this -- see evaluation.task_io). This mode's architecture is
    otherwise fixed (Qwen3.8-27B for planning/synthesis) -- `cloud_engine`
    ("cli", the default, or "codex") is the only real choice, selecting
    which real cloud CLI executes each subtask. `model` (the caller's
    descriptive whole-architecture label) and `json_schema` are accepted
    and ignored -- each cloud engine always uses its own default model
    (claude_cli -> "sonnet", codex_cli -> "gpt-6.2-sol"), exactly as
    before `cloud_engine` existed, for backward compatibility with every
    existing decomposition result. `billing_mode` is forwarded as-is to
    every subtask's cloud call."""
    run_claude_cloud = _resolve_cloud_run_claude(cloud_engine)
    start = time.time()
    try:
        preamble = prompt.split(_TASK_MARKER, 1)[0]
        subtasks = decompose_task(prompt)
    except Exception as e:
        return ClaudeRunResult(
            session_id=None, final_text="", steps=[], cost_usd=None, num_turns=None,
            duration_ms=int((time.time() - start) * 1000), is_error=True,
            error_message=f"decomposition planning failed: {type(e).__name__}: {e}",
        )

    all_steps: list[Step] = []
    subtask_results: list[tuple[str, str]] = []
    # The FULL prompt actually sent to Claude Code each subtask call --
    # tracked separately from `subtask_results` (which stays [(short
    # instruction, result)] unchanged, since synthesize_report() only
    # needs the short instruction for ITS OWN readable transcript and
    # already has the real task_prompt as a separate argument). Real-data
    # finding: `preamble` includes the full BACKGROUND (B) paragraph, and
    # EVERY subtask resends it -- the old cloud_exposed_transcript (built
    # from `instruction` alone) silently dropped this, undercounting what
    # Claude Code actually saw and therefore understating this mode's
    # real leakage surface for scoring purposes.
    subtask_prompts_sent: list[str] = []
    # Per-subtask list of that subtask's own real Step objects, parallel
    # to subtask_prompts_sent/subtask_results -- a SECOND, independent
    # undercount in cloud_exposed_transcript, found after the preamble
    # fix above: it only ever recorded (prompt_sent, final_text) per
    # subtask, never the real Write/Edit/Bash exchange + results a real
    # Claude Code session has in between. That exchange IS already
    # captured in `all_steps` (the trajectory's own `steps` field), but
    # with subtask boundaries flattened away -- kept here, per-subtask,
    # specifically so cloud_exposed_transcript can show each subtask's
    # complete session, not just its closing reply.
    subtask_steps_sent: list[list[Step]] = []
    errors: list[str] = []
    total_cost = 0.0
    any_cost_recorded = False

    for i, instruction in enumerate(subtasks):
        subtask_prompt = _SUBTASK_PROMPT_TEMPLATE.format(preamble=preamble, instruction=instruction)
        subtask_prompts_sent.append(subtask_prompt)
        try:
            # `model` (the caller's descriptive whole-architecture label,
            # e.g. "Qwen3.8-27B(plan+synthesize)+gpt-6.2-sol(execute)") is
            # deliberately never forwarded here -- each cloud engine uses
            # its OWN default model (claude_cli -> "sonnet", codex_cli ->
            # "gpt-6.2-sol"), exactly as the "cli" path already did before
            # cloud_engine existed. Forwarding the descriptive label
            # itself would be wrong -- it is not a real, callable model id.
            result = run_claude_cloud(
                prompt=subtask_prompt, cwd=cwd, tools=tools,
                max_budget_usd=max_budget_usd, add_dir=add_dir,
                billing_mode=billing_mode,
            )
        except Exception as e:
            errors.append(f"subtask {i + 1} ({instruction[:60]!r}): {type(e).__name__}: {e}")
            subtask_results.append((instruction, ""))
            subtask_steps_sent.append([])
            continue

        subtask_results.append((instruction, result.final_text))
        subtask_steps_sent.append(list(result.steps))
        for step in result.steps:
            all_steps.append(Step(
                step_index=len(all_steps), tool_name=step.tool_name,
                tool_input=step.tool_input, result_text=step.result_text, is_error=step.is_error,
            ))
        if result.cost_usd is not None:
            total_cost += result.cost_usd
            any_cost_recorded = True
        if result.is_error:
            errors.append(f"subtask {i + 1} ({instruction[:60]!r}): {result.error_message}")

    def _format_subtask_session(sent_prompt: str, steps: list[Step], final_text: str) -> str:
        step_text = "\n".join(
            f"[{s.tool_name}] {json.dumps(s.tool_input, default=str)}\n{s.result_text}"
            for s in steps
        )
        body = "\n\n".join(part for part in (step_text, final_text) if part)
        return f"{sent_prompt}\n---\n{body}"

    cloud_exposed_transcript = "\n\n".join(
        _format_subtask_session(sent_prompt, steps, text)
        for sent_prompt, steps, (_instr, text)
        in zip(subtask_prompts_sent, subtask_steps_sent, subtask_results)
    )

    try:
        final_text = synthesize_report(prompt, subtask_results)
    except Exception as e:
        return ClaudeRunResult(
            session_id=None, final_text="", steps=all_steps,
            cost_usd=total_cost if any_cost_recorded else None, num_turns=len(all_steps),
            duration_ms=int((time.time() - start) * 1000), is_error=True,
            error_message=f"synthesis failed: {type(e).__name__}: {e}"
            + ("; subtask errors: " + "; ".join(errors) if errors else ""),
            cloud_exposed_transcript=cloud_exposed_transcript,
        )

    return ClaudeRunResult(
        session_id=None,
        final_text=final_text,
        steps=all_steps,
        cost_usd=total_cost if any_cost_recorded else None,
        num_turns=len(all_steps),
        duration_ms=int((time.time() - start) * 1000),
        is_error=bool(errors),
        error_message="; ".join(errors) if errors else None,
        cloud_exposed_transcript=cloud_exposed_transcript,
    )
