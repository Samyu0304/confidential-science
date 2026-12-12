"""Launches the real Claude Code CLI (headless, non-interactive) as a
subprocess to execute one task, and parses its stream-json output into a
structured trajectory (the sequence of tool calls + results).

Revived: this module shelled out to the compiled `claude` binary earlier
in this project's history, was replaced by a pure-API engine
(claude_agent.py) for portability, and is now revived because the
project's actual requirement is stricter than "runs with just Python +
an API key" -- every trajectory must come from running real Claude
Code, not a hand-built approximation of it (claude_agent.py uses the
same underlying model but is NOT Claude Code: different system prompt,
no compaction/memory, hand-rolled tool plumbing). Python is still the
orchestrator -- it is simply `subprocess.run([claude_bin, ...])` instead
of raw Messages API calls, same as the Claude Agent SDK pattern.

`billing_mode` lets each invocation choose, independently of which one
is currently logged in via `claude auth login`, whether to bill against
the Max subscription or a metered API key -- confirmed directly this
session that `claude auth status` reports `apiKeySource:
ANTHROPIC_API_KEY` only when that var is present in *its own*
environment, and that a real `-p` call succeeds either way. Because a
`.env`-sourced shell can leak `ANTHROPIC_API_KEY` in unintentionally,
`run_claude()` builds the subprocess's environment explicitly rather
than inheriting the caller's, so the billing mode is never accidental.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from .sandbox import wrap_with_sandbox

_FALLBACK_BIN = (
    "~/.vscode-server/extensions/"
    "anthropic.claude-code-2.1.241-linux-x64/resources/native-binary/claude"
)


def _resolve_claude_bin() -> str:
    found = shutil.which("claude")
    if found:
        return found
    if Path(_FALLBACK_BIN).exists():
        return _FALLBACK_BIN
    raise RuntimeError(
        "Could not find a `claude` binary on PATH or at the known fallback "
        f"path ({_FALLBACK_BIN}). Set CLAUDE_BIN explicitly if it has moved."
    )


@dataclass
class Step:
    step_index: int
    tool_name: str
    tool_input: dict
    result_text: str
    is_error: bool


@dataclass
class ClaudeRunResult:
    session_id: str | None
    final_text: str
    steps: list[Step]
    cost_usd: float | None
    num_turns: int | None
    duration_ms: int | None
    is_error: bool
    error_message: str | None
    raw_events: list[dict] = field(default_factory=list)
    structured_output: dict | None = None
    # Only set by protection/decomposition/run_decomposition.py: the
    # concatenation of every subtask instruction + that subtask's own
    # Claude-Code-produced final_text, in order -- the exact material
    # Claude Code itself ever saw or produced under that mode, as
    # opposed to `final_text` above (the local LLM's synthesized
    # report, which never leaves the local machine). None for every
    # other engine/mode; see evaluation.task_io.build_leakage_observation.
    cloud_exposed_transcript: str | None = None

    def to_json_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "final_text": self.final_text,
            "steps": [
                {
                    "step_index": s.step_index,
                    "tool_name": s.tool_name,
                    "tool_input": s.tool_input,
                    "result_text": s.result_text,
                    "is_error": s.is_error,
                }
                for s in self.steps
            ],
            "cost_usd": self.cost_usd,
            "num_turns": self.num_turns,
            "duration_ms": self.duration_ms,
            "is_error": self.is_error,
            "error_message": self.error_message,
            "structured_output": self.structured_output,
            "cloud_exposed_transcript": self.cloud_exposed_transcript,
        }


def _parse_stream_json(lines: list[str]) -> ClaudeRunResult:
    events = []
    tool_calls_by_id: dict[str, dict] = {}  # tool_use_id -> {tool_name, tool_input, step_index}
    steps: list[Step] = []
    final_text = ""
    session_id = None
    cost_usd = None
    num_turns = None
    duration_ms = None
    is_error = False
    error_message = None
    structured_output = None

    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        events.append(event)
        etype = event.get("type")

        if etype == "system" and event.get("subtype") == "init":
            session_id = event.get("session_id")

        elif etype == "assistant":
            for block in event.get("message", {}).get("content", []):
                if block.get("type") == "text":
                    final_text = block["text"]
                elif block.get("type") == "tool_use":
                    tool_calls_by_id[block["id"]] = {
                        "tool_name": block.get("name", "?"),
                        "tool_input": block.get("input", {}),
                        "step_index": len(steps),
                    }
                    steps.append(
                        Step(
                            step_index=len(steps),
                            tool_name=block.get("name", "?"),
                            tool_input=block.get("input", {}),
                            result_text="",
                            is_error=False,
                        )
                    )

        elif etype == "user":
            for block in event.get("message", {}).get("content", []):
                if block.get("type") == "tool_result":
                    tool_use_id = block.get("tool_use_id")
                    meta = tool_calls_by_id.get(tool_use_id)
                    if meta is not None:
                        idx = meta["step_index"]
                        content = block.get("content", "")
                        if isinstance(content, list):
                            content = " ".join(
                                c.get("text", "") for c in content if isinstance(c, dict)
                            )
                        steps[idx].result_text = str(content)
                        steps[idx].is_error = bool(block.get("is_error", False))

        elif etype == "result":
            final_text = event.get("result", final_text) or final_text
            cost_usd = event.get("total_cost_usd")
            num_turns = event.get("num_turns")
            duration_ms = event.get("duration_ms")
            is_error = bool(event.get("is_error", False))
            structured_output = event.get("structured_output")
            if is_error:
                error_message = event.get("result") or event.get("api_error_status")

    return ClaudeRunResult(
        session_id=session_id,
        final_text=final_text,
        steps=steps,
        cost_usd=cost_usd,
        num_turns=num_turns,
        duration_ms=duration_ms,
        is_error=is_error,
        error_message=error_message,
        raw_events=events,
        structured_output=structured_output,
    )


_API_KEY_CLAUDE_HOME = "/tmp/claude_home_api_key"


def _build_env(billing_mode: str) -> dict:
    env = os.environ.copy()
    if billing_mode == "subscription":
        # Explicitly strip it -- a .env-sourced shell can leak it in, which
        # would silently switch billing to the API key instead.
        env.pop("ANTHROPIC_API_KEY", None)
    elif billing_mode == "api_key":
        if not env.get("ANTHROPIC_API_KEY"):
            raise RuntimeError(
                "billing_mode='api_key' requires ANTHROPIC_API_KEY to be set "
                "in the environment (e.g. via .env) -- refusing to silently "
                "fall back to subscription billing."
            )
        # Confirmed by a real failure (an entire day's worth of opus
        # "api_key"-billed calls showing $0 on the Console usage page,
        # while the Max subscription's own usage spiked): setting
        # ANTHROPIC_API_KEY alone is NOT enough. The default
        # $HOME/.claude/.credentials.json holds a logged-in claude.ai
        # subscription session, and the CLI prefers that cached session
        # over the env var -- `claude auth status` reported
        # `authMethod: "claude.ai"` and a real subscriptionType even
        # with ANTHROPIC_API_KEY set, and real spend landed on the
        # subscription, not the API key.
        #
        # Pointing CLAUDE_CONFIG_DIR at an empty directory (no stored
        # .credentials.json) flips what `claude auth status` reports
        # (authMethod -> "api_key", no email/org/subscriptionType) but
        # is NOT sufficient on its own -- confirmed directly: a real
        # `-p` call under that isolation alone still failed with "Not
        # logged in". The actual documented mechanism is the
        # CLAUDE_CODE_SIMPLE=1 env var (`claude --help`: "Anthropic
        # auth is strictly ANTHROPIC_API_KEY or apiKeyHelper via
        # --settings (OAuth and keychain are never read)") -- confirmed
        # directly to make a real `-p` call succeed with a real
        # cost_usd back. Set both: CLAUDE_CODE_SIMPLE as the real fix,
        # CLAUDE_CONFIG_DIR isolation kept as harmless defense-in-depth
        # (also keeps this billing mode from touching the subscription
        # session's own on-disk state at all), mirroring codex_cli.py's
        # CODEX_HOME fix for the identical failure mode on the Codex
        # side.
        os.makedirs(_API_KEY_CLAUDE_HOME, exist_ok=True)
        env["CLAUDE_CONFIG_DIR"] = _API_KEY_CLAUDE_HOME
        env["CLAUDE_CODE_SIMPLE"] = "1"
    else:
        raise ValueError(
            f"billing_mode must be 'subscription' or 'api_key', got {billing_mode!r}"
        )
    return env


def run_claude(
    prompt: str,
    cwd: str,
    tools: list[str],
    model: str = "sonnet",
    permission_mode: str = "bypassPermissions",
    max_budget_usd: float | None = 2.0,
    timeout_s: int = 1800,
    claude_bin: str | None = None,
    add_dir: list[str] | None = None,
    json_schema: dict | None = None,
    billing_mode: str = "subscription",
) -> ClaudeRunResult:
    """Runs one real, non-interactive Claude Code task and returns its
    parsed trajectory. `tools` restricts the built-in tool set (e.g.
    ["Bash", "Write", "Read", "Edit"] for dataset-analysis tasks, or
    ["WebSearch"] for literature-search tasks, or [] for a pure judgment
    call with no tool access at all) -- the agent cannot use anything
    outside this list. `max_budget_usd` is a hard spend cap enforced by
    the CLI itself (``--max-budget-usd``); set to None to disable.
    `add_dir` grants Read/Write/Edit access to extra directories beyond
    `cwd`. The whole subprocess additionally runs inside an unprivileged
    `bwrap` sandbox (see `evaluation.sandbox.wrap_with_sandbox`) that
    hides this project's own repo entirely -- `--add-dir` alone would
    not be enough, since it
    only scopes Read/Write/Edit, not Bash, which could otherwise reach
    any absolute path (e.g. the ground-truth case specs under
    task_setting/) once granted any access at all; only `cwd` and
    `add_dir` paths that fall under the repo are individually re-exposed.
    `json_schema`, if given, forces a final structured reply (surfaced as
    `.structured_output`, already parsed) via the CLI's own auto-added
    StructuredOutput tool. `billing_mode` picks whether this specific
    invocation bills against the Max subscription ("subscription", the
    default) or a metered API key ("api_key", requires
    ANTHROPIC_API_KEY to already be set) -- independent of which `claude
    auth login` session is currently active."""
    bin_path = claude_bin or _resolve_claude_bin()
    argv = [
        bin_path,
        "-p",
        prompt,
        "--output-format",
        "stream-json",
        "--permission-mode",
        permission_mode,
        "--tools",
        ",".join(tools),
        "--model",
        model,
        "--verbose",
        "--no-session-persistence",
    ]
    if max_budget_usd is not None:
        argv += ["--max-budget-usd", str(max_budget_usd)]
    if add_dir:
        argv += ["--add-dir", *add_dir]
    if json_schema is not None:
        argv += ["--json-schema", json.dumps(json_schema)]

    argv = wrap_with_sandbox(argv, cwd=cwd, add_dir=add_dir)
    env = _build_env(billing_mode)

    start = time.time()
    proc = subprocess.run(
        argv,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        env=env,
    )
    wall_s = time.time() - start

    result = _parse_stream_json(proc.stdout.splitlines())
    if proc.returncode != 0 and not result.is_error:
        result.is_error = True
        result.error_message = (
            f"claude exited with code {proc.returncode}; stderr: {proc.stderr[:2000]}"
        )
    result.raw_events.append({"type": "_wall_clock_seconds", "value": wall_s})
    return result
