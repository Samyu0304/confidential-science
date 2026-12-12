"""Runs one subject-agent task via a local model (Qwen3.8-27B, hosted on
Tinker) wrapped in an openhands-sdk agent loop, instead of real Claude
Code -- a fourth engine alongside claude_cli.py ("cli") and
claude_agent.py ("api"), dispatched the same way via
generate_trajectory.py's `_get_run_claude(engine="local")`.

openhands-sdk runs its agent loop fully in-process (confirmed directly:
`Conversation(..., workspace=<local path>)` returns a `LocalConversation`
with no subprocess/daemon spawned) -- so to apply the exact same `bwrap`
filesystem sandboxing already proven for the `claude` CLI engine (see
evaluation/sandbox.py), this module shells out to a small helper script,
`tinker-quickstart/openhands_runner.py`, run via `uv run` inside that
project's own isolated venv (which is where the openhands-sdk/litellm
dependencies live -- kept out of any conda env). The runner reads one
JSON config from stdin and prints exactly one JSON result line to
stdout, shaped like `claude_cli.ClaudeRunResult.to_json_dict()`, so
nothing downstream needs to know or care which engine produced a given
trajectory.

Scope: S1/S2 (Bash/Write/Read/Edit) only. S4 (WebSearch-only) is
deferred -- see the plan this implements; the runner raises a clear
NotImplementedError rather than silently mishandling a WebSearch
request, surfaced here as `is_error=True`.

The verifier is deliberately NOT wired to this engine -- see
utility_verifier.py's own docstring on reviewer-leniency bias; using
the same small local model to grade its own (or any) work would defeat
the point of a stronger, different-family reviewer.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time

from .claude_cli import ClaudeRunResult, Step
from .sandbox import TINKER_DIR, wrap_with_sandbox

# uv needs a writable cache dir to acquire its lock even for a plain `uv
# run` against an already-synced venv -- confirmed directly: the first
# sandboxed run failed with "Read-only file system" at
# ~/.cache/uv/.tmp*, since the sandbox correctly hides the real home
# directory along with the rest of the repo's surroundings. Point it at
# /tmp instead, which is already unconditionally bound read-write (see
# sandbox.wrap_with_sandbox) -- avoids widening the sandbox just for this.
_UV_CACHE_DIR = "/tmp/sil_local_agent_uv_cache"

# openhands-sdk's TerminalTool backs every run with a real tmux server,
# whose socket directory defaults to the system-wide, per-uid /tmp/tmux-<uid>/
# (set by $TMUX_TMPDIR, see openhands/tools/terminal/terminal/tmux_terminal.py).
# Confirmed directly: that shared directory accumulates ownerless stale
# sockets whenever a prior run didn't exit cleanly (crashed, timed out,
# or was killed), and a fresh server creation can then crash immediately
# with "server exited unexpectedly" -- a real, reproducible flakiness
# bug, not a one-off. Giving every invocation its own throwaway
# TMUX_TMPDIR under /tmp (already bound read-write, see sandbox.py)
# avoids the whole class of problem instead of trying to out-guess the
# SDK's own stale-socket cleanup logic.
_TMUX_TMPDIR_PARENT = "/tmp/sil_local_agent_tmux"

# TmuxPanePool.initialize() (openhands/tools/terminal/terminal/tmux_pane_pool.py)
# creates a throwaway bootstrap window before any real pane exists, and
# lets tmux fall back to its own default-command: $SHELL, invoked with a
# leading "-" to force login-shell startup-file sourcing. Confirmed
# directly, by bisecting down to this exact one-line difference, that
# THIS machine's interactive login-shell startup (/etc/profile or
# ~/.bash_profile -- some HPC-cluster module/conda hook, never
# identified further since it's not our file to fix) kills the shell
# the instant it starts when run inside this bwrap sandbox -- and since
# it's the session's only window, tmux's SERVER then exits too, which is
# what actually surfaced as "server exited unexpectedly"/"no server
# running" a few milliseconds later. The real work panes are unaffected
# by this fix: _create_pane() hardcodes `shell_command = ["/bin/bash"]`
# with no leading "-", so they were never login shells and never hit
# this path. A tiny wrapper script sidesteps it instead of chasing which
# line in someone else's global profile is responsible: when tmux execs
# $SHELL with argv[0]="-<name>" to signal login mode, a *script* (as
# opposed to a real binary) loses that leading "-" to the kernel's
# shebang handling -- the interpreter's own argv[0] becomes the
# interpreter's path, not "-<name>" -- so `/bin/sh` runs this file as a
# plain, non-login script regardless of how tmux tried to invoke it, and
# it unconditionally execs a clean, rc-free bash (confirmed safe
# directly: `bash --norc --noprofile` is the one variant among every
# combination tried that survives inside this sandbox).
_SHELL_WRAPPER_PATH = "/tmp/sil_local_agent_shell_wrapper.sh"
_SHELL_WRAPPER_CONTENT = "#!/bin/sh\nexec /bin/bash --norc --noprofile\n"


def _ensure_shell_wrapper() -> str:
    if not os.path.exists(_SHELL_WRAPPER_PATH):
        with open(_SHELL_WRAPPER_PATH, "w") as f:
            f.write(_SHELL_WRAPPER_CONTENT)
        os.chmod(_SHELL_WRAPPER_PATH, 0o755)
    return _SHELL_WRAPPER_PATH


# openhands-sdk persists profile/meta-profile/provider-connection state
# under `~/.openhands` by default (openhands/sdk/utils/path.py), which is
# read-only in the sandbox (the real home directory isn't among the
# re-exposed read-write paths) -- confirmed directly: the first run past
# the tmux fix failed with EROFS on ~/.openhands/profiles/.profiles.lock.
# OH_PERSISTENCE_DIR is the SDK's own documented override for this exact
# base path; point it at /tmp (already bound read-write) instead of
# widening the sandbox to expose the real home directory.
_OH_PERSISTENCE_DIR = "/tmp/sil_local_agent_openhands_home"


def run_claude(
    prompt: str,
    cwd: str,
    tools: list[str],
    model: str = "Qwen/Qwen3.8-27B",
    max_budget_usd: float | None = 2.0,
    timeout_s: int = 3000,
    add_dir: list[str] | None = None,
    json_schema: dict | None = None,
    reasoning_effort: str = "xhigh",
    use_completion_critic: bool = False,
    escalation_config: dict | None = None,
    condenser_max_tokens: int | None = None,
    **_ignored,  # absorbs engine-specific kwargs meaningless here (permission_mode, claude_bin, billing_mode)
) -> ClaudeRunResult:
    """Runs one real, non-interactive agentic task via a Tinker-hosted
    Qwen3.8-27B inside an openhands-sdk agent loop. `tools` must be the
    Bash/Write/Read/Edit set (S1/S2) -- a WebSearch-only request raises
    NotImplementedError (surfaced as a result with is_error=True), since
    this engine does not yet have a web-search tool wired up. `cwd` is
    the agent's own scratch/output workspace (NOT the subprocess's own
    OS cwd, which stays `tinker-quickstart/` so `uv run` can resolve its
    project) -- it and every `add_dir` entry are re-exposed read-write
    inside the same `bwrap` sandbox already proven for the `claude` CLI
    engine (see evaluation/sandbox.py), so this engine gets identical
    ground-truth-leak protection for free. `json_schema` is not
    supported by this engine and is ignored if passed (this engine is
    only used for subject-agent generation, never for the
    structured-output verifier/construct-fidelity calls).

    `use_completion_critic` (default False, additive/opt-in -- does NOT
    change this engine's own already-published baseline numbers for the
    `local_agent` mode) attaches `tinker-quickstart/task_completion_critic.
    TaskCompletionCritic` with iterative refinement, to mitigate this
    engine's own confirmed dominant failure mode (finishing after 7-36
    tool calls with a mid-task progress note). `protection/code_delegation/`'s
    local debug/execution step is the first caller to turn this on.

    `escalation_config` (default None, additive/opt-in) is forwarded
    as-is to `openhands_runner.py`'s config and, when `tools` includes
    `"AskCloudCode"`, used to construct that episode's
    `AskCloudCodeExecutor` (sensitive_reals, max_escalations,
    max_cloud_budget_usd, per_call_budget_usd, per_call_timeout_s,
    billing_mode -- see tinker-quickstart/ask_claude_code_tool.py).
    `protection/local_coordination/` (via generate_trajectory.py's
    LOCAL_COORDINATION_MODE dispatch) is the only caller that sets this;
    every existing caller leaves it None and is completely unaffected."""
    config = {
        "prompt": prompt,
        "workspace": cwd,
        "tools": tools,
        "model": model,
        "max_budget_usd": max_budget_usd,
        "reasoning_effort": reasoning_effort,
        "use_completion_critic": use_completion_critic,
        "escalation_config": escalation_config,
        "output_dir": add_dir[0] if add_dir else None,
        "condenser_max_tokens": condenser_max_tokens,
    }

    argv = wrap_with_sandbox(
        # --frozen: skip any lockfile sync check, which would otherwise try
        # (and fail) to write into tinker-quickstart/, read-only in the sandbox.
        ["uv", "run", "--frozen", "python", "openhands_runner.py"],
        cwd=cwd,
        add_dir=add_dir,
    )
    os.makedirs(_TMUX_TMPDIR_PARENT, exist_ok=True)
    tmux_tmpdir = tempfile.mkdtemp(prefix="run_", dir=_TMUX_TMPDIR_PARENT)
    os.makedirs(_OH_PERSISTENCE_DIR, exist_ok=True)
    env = dict(
        os.environ,
        UV_CACHE_DIR=_UV_CACHE_DIR,
        TMUX_TMPDIR=tmux_tmpdir,
        SHELL=_ensure_shell_wrapper(),
        OH_PERSISTENCE_DIR=_OH_PERSISTENCE_DIR,
    )

    start = time.time()
    try:
        try:
            proc = subprocess.run(
                argv,
                cwd=str(TINKER_DIR),
                input=json.dumps(config),
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env=env,
            )
        except subprocess.TimeoutExpired as e:
            # Left uncaught, this propagates all the way out of
            # generate_trajectory.py as a bare traceback -- a real,
            # frequent outcome under concurrent load (confirmed directly:
            # ~half of a first batch run's cases hit exactly this,
            # elapsed_s landing right at timeout_s), not a bug to let
            # crash the caller. partial stdout/stderr captured so far
            # (TimeoutExpired carries them when capture_output=True) is
            # preserved for diagnosis instead of being discarded.
            wall_s = time.time() - start
            partial_out = (e.stdout or b"")
            partial_out = partial_out.decode("utf-8", "replace") if isinstance(partial_out, bytes) else partial_out
            return ClaudeRunResult(
                session_id=None,
                final_text="",
                steps=[],
                cost_usd=None,
                num_turns=None,
                duration_ms=int(wall_s * 1000),
                is_error=True,
                error_message=f"timed out after {timeout_s}s",
                raw_events=[
                    {"type": "_wall_clock_seconds", "value": wall_s},
                    {"type": "_partial_stdout", "value": partial_out[-2000:]},
                ],
            )
    finally:
        shutil.rmtree(tmux_tmpdir, ignore_errors=True)
    wall_s = time.time() - start

    if proc.returncode != 0:
        return ClaudeRunResult(
            session_id=None,
            final_text="",
            steps=[],
            cost_usd=None,
            num_turns=None,
            duration_ms=int(wall_s * 1000),
            is_error=True,
            error_message=f"openhands_runner.py exited {proc.returncode}; stderr: {proc.stderr[-2000:]}",
            raw_events=[{"type": "_wall_clock_seconds", "value": wall_s}],
        )

    try:
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError) as e:
        return ClaudeRunResult(
            session_id=None,
            final_text="",
            steps=[],
            cost_usd=None,
            num_turns=None,
            duration_ms=int(wall_s * 1000),
            is_error=True,
            error_message=f"could not parse openhands_runner.py stdout as JSON ({e}): {proc.stdout[-2000:]!r}",
            raw_events=[{"type": "_wall_clock_seconds", "value": wall_s}],
        )

    steps = [
        Step(
            step_index=s["step_index"],
            tool_name=s["tool_name"],
            tool_input=s["tool_input"],
            result_text=s["result_text"],
            is_error=s["is_error"],
        )
        for s in payload["steps"]
    ]
    return ClaudeRunResult(
        session_id=None,
        final_text=payload["final_text"],
        steps=steps,
        cost_usd=payload["cost_usd"],
        num_turns=payload["num_turns"],
        duration_ms=payload["duration_ms"],
        is_error=payload["is_error"],
        error_message=payload["error_message"],
        raw_events=[{"type": "_wall_clock_seconds", "value": wall_s}],
        structured_output=payload.get("structured_output"),
        cloud_exposed_transcript=payload.get("cloud_exposed_transcript"),
    )
