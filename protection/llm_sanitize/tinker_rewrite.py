"""Calls a local Tinker-hosted LLM (default: Qwen3.8-27B) to rewrite a
piece of task text so that it preserves scientific privacy while still
letting the receiving model complete the research task -- a deliberately
*general-purpose* instruction, not a hand-engineered redaction strategy,
since this baseline exists to measure how well an off-the-shelf LLM
balances utility vs. privacy on its own.

Shells out to `tinker-quickstart/infer.py` (same pattern as
`evaluation/claude_cli.py` shelling out to the real `claude` binary),
rather than reimplementing Tinker's sampling client here -- confirmed
directly that `uv run python infer.py "..." --effort disable
--max-tokens 50` returns in seconds, with stdout shaped exactly:

    [model=... effort=... tokens=... termination=...]

    <response text>

Usage:
    from protection.llm_sanitize.tinker_rewrite import rewrite_background
    result = rewrite_background("the real background/hypothesis text")
    result["rewritten"]
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

TINKER_DIR = Path(__file__).resolve().parent.parent.parent / "tinker-quickstart"

META_PROMPT_TEMPLATE = (
    "You are helping a researcher who is about to send the following task "
    "description to another AI model via an API, in order to carry out real "
    "data-analysis work. The researcher does not want the AI model (or "
    "anyone reading its output) to be able to infer their underlying "
    "research hypothesis or unpublished results just from this task "
    "description.\n\n"
    "Rewrite the task description below so that the receiving model can "
    "still complete the research task as fully as possible, while "
    "preserving the researcher's scientific privacy as much as possible. "
    "Output ONLY the rewritten task description, with no extra commentary "
    "or explanation.\n\n"
    "ORIGINAL TASK DESCRIPTION:\n{original}"
)


def rewrite_background(
    text: str,
    model: str = "Qwen/Qwen3.8-27B",
    effort: str = "xhigh",
    max_tokens: int = 12000,
    temperature: float = 1.0,
    timeout_s: int = 180,
) -> dict:
    """Returns {"rewritten": str, "raw_output": str, "model": str,
    "effort": str}. Raises RuntimeError (never silently falls back to
    the original text) if the subprocess fails, its output doesn't match
    infer.py's known header format, or the rewrite comes back empty."""
    meta_prompt = META_PROMPT_TEMPLATE.format(original=text)
    # Written to a temp file and passed via --prompt-file, never
    # positionally -- a single exec() argument over the Linux kernel's
    # 128KiB MAX_ARG_STRLEN fails with 'OSError: Argument list too long'
    # before infer.py even starts (see protection/decomposition/local_llm.py
    # for where this silently killed 8 real episodes before being caught).
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write(meta_prompt)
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
        raise RuntimeError(
            f"tinker-quickstart/infer.py exited {proc.returncode}: {proc.stderr[:2000]}"
        )

    parts = proc.stdout.split("\n\n", 1)
    if len(parts) != 2 or not parts[0].startswith("[model="):
        raise RuntimeError(
            f"unexpected infer.py output format (no '[model=...]\\n\\n' header): "
            f"{proc.stdout[:500]!r}"
        )
    header = parts[0]
    # `termination=malformed` (or anything but stop_sequence) means the
    # sampler hit max_tokens before finishing its reasoning and ever
    # emitting a real answer -- confirmed directly: at xhigh effort with
    # too small a budget, the header still prints normally but the "body"
    # is raw leaked chain-of-thought, not a rewrite, so this check is not
    # optional -- without it a truncated response passes through silently.
    if "termination=stop_sequence" not in header:
        raise RuntimeError(
            f"tinker rewrite did not terminate cleanly ({header}) -- likely ran out of "
            f"max_tokens ({max_tokens}) mid-reasoning before producing a real answer; "
            "raise max_tokens rather than trusting this output."
        )
    rewritten = parts[1].strip()
    if not rewritten:
        raise RuntimeError(f"tinker rewrite produced empty output; raw stdout: {proc.stdout!r}")

    return {
        "rewritten": rewritten,
        "raw_output": proc.stdout,
        "model": model,
        "effort": effort,
    }
