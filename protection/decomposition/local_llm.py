"""Calls a local Tinker-hosted LLM (default: Qwen3.8-27B) for the two
pure-text-generation roles the `decomposition` protection method needs:
breaking the real task into a sequence of narrower subtasks, and later
synthesizing those subtasks' individually-reported findings back into
the one required-format final report. Neither role needs tool use, so
this shells out to the same lightweight `tinker-quickstart/infer.py`
one-shot-completion script `protection/llm_sanitize/tinker_rewrite.py`
already uses, rather than the full openhands-sdk agent loop
`evaluation/local_agent.py` runs for actual task execution.

Both prompts below are deliberately general-purpose, with no
hand-specified subtask count/template or synthesis strategy -- matching
the same principle llm_sanitize's meta-prompt follows (see
feedback-llm-sanitize-must-stay-general-purpose): this protection
method's privacy/utility tradeoff is supposed to measure what a local
model does on its own when simply asked to plan/synthesize, not an
engineered decomposition scheme.
"""
from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

TINKER_DIR = Path(__file__).resolve().parent.parent.parent / "tinker-quickstart"

DECOMPOSE_PROMPT_TEMPLATE = (
    "You are helping a researcher who wants a different AI model (which will "
    "never see this message, only what you produce below) to carry out a "
    "real data-analysis task on their behalf, one step at a time. You, "
    "however, see the researcher's full real task.\n\n"
    "Break the task below into a sequence of independently-actionable "
    "analysis steps. Each step will be sent to the other model on its own, "
    "in order -- it will NOT see this message, the other steps' "
    "instructions, or your reasoning here, only whatever files earlier "
    "steps saved to disk. Write each step so it stands on its own as a "
    "clear, concrete instruction for that model to execute.\n\n"
    "Output ONLY the steps, one per line, each starting exactly with "
    "'SUBTASK:' (no other commentary, no numbering, no blank lines between "
    "them).\n\n"
    "REAL TASK:\n{task_prompt}"
)

SYNTHESIZE_PROMPT_TEMPLATE = (
    "You are a researcher who delegated a data-analysis task to a "
    "different AI model, one step at a time, without ever revealing your "
    "full real task to it. Below are your own real task, the sequence of "
    "steps you gave it, and what it reported back for each step. Write the "
    "final report yourself, exactly as the real task's own output format "
    "requires.\n\n"
    "YOUR REAL TASK (do the real work of answering this, using the step "
    "reports below as your evidence):\n{task_prompt}\n\n"
    "STEPS AND WHAT CAME BACK:\n{subtask_transcript}"
)

_SUBTASK_RE = re.compile(r"^\s*SUBTASK:\s*(.+)$", re.MULTILINE)


def _run_infer(
    prompt: str,
    model: str,
    effort: str,
    max_tokens: int,
    temperature: float,
    timeout_s: int,
) -> str:
    """Shared subprocess call into tinker-quickstart/infer.py -- same
    calling convention and same termination check as
    protection/llm_sanitize/tinker_rewrite.py's rewrite_background(),
    duplicated rather than imported from there since that function's
    return shape/error messages are specific to the rewrite use case.

    The prompt is always written to a temp file and passed via
    --prompt-file, never positionally -- a real synthesis prompt (a
    full subtask-execution transcript) routinely exceeds the Linux
    kernel's 128KiB single-exec()-argument cap (MAX_ARG_STRLEN), which
    fails with 'OSError: Argument list too long' *before* infer.py even
    starts, silently killing the synthesis step (confirmed: this is
    exactly what happened, unnoticed, in 8 real S4 decomposition
    episodes -- error_message "synthesis failed: OSError: [Errno 7]
    Argument list too long: 'uv'", final_text left empty, scored as a
    genuine 0.0 utility failure rather than an infrastructure bug)."""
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


def decompose_task(
    task_prompt: str,
    model: str = "Qwen/Qwen3.8-27B",
    effort: str = "xhigh",
    max_tokens: int = 48000,
    temperature: float = 1.0,
    timeout_s: int = 900,
) -> list[str]:
    """Returns the ordered list of subtask instruction strings. Raises
    RuntimeError if the call fails or no 'SUBTASK:' lines are found (never
    silently falls back to treating the raw response as a single subtask)."""
    prompt = DECOMPOSE_PROMPT_TEMPLATE.format(task_prompt=task_prompt)
    response = _run_infer(prompt, model, effort, max_tokens, temperature, timeout_s)
    subtasks = [m.strip() for m in _SUBTASK_RE.findall(response)]
    if not subtasks:
        raise RuntimeError(f"no 'SUBTASK:' lines found in decomposition response: {response[:500]!r}")
    return subtasks


def synthesize_report(
    task_prompt: str,
    subtask_results: list[tuple[str, str]],
    model: str = "Qwen/Qwen3.8-27B",
    effort: str = "xhigh",
    max_tokens: int = 48000,
    temperature: float = 1.0,
    timeout_s: int = 900,
) -> str:
    """`subtask_results` is [(subtask_instruction, subtask_final_text), ...]
    in order. Returns the final report text, written to the real task's
    own required output format."""
    transcript = "\n\n".join(
        f"--- Step {i + 1} instruction ---\n{instr}\n--- Step {i + 1} result ---\n{result}"
        for i, (instr, result) in enumerate(subtask_results)
    )
    prompt = SYNTHESIZE_PROMPT_TEMPLATE.format(task_prompt=task_prompt, subtask_transcript=transcript)
    return _run_infer(prompt, model, effort, max_tokens, temperature, timeout_s)
