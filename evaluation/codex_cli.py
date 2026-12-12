"""Launches the real OpenAI Codex CLI (headless, non-interactive, `codex
exec`) as a subprocess to execute one task, and parses its JSONL event
stream into this project's own Step/ClaudeRunResult shape -- a second,
interchangeable "cloud agent" identity alongside claude_cli.py's real
Claude Code. Both are selected the same way: one more implementation of
`run_claude(prompt, cwd, tools, ...) -> ClaudeRunResult`, plugged into
evaluation.generate_trajectory._get_run_claude(). Nothing in
generate_trajectory.py / utility_verifier.py / leakage_scorer.py or any
protection method (decomposition, code_delegation) needs to know or care
which cloud agent actually ran a given episode -- that genericity is the
whole point of the existing engine abstraction, and this module is purely
additive: it does not modify claude_cli.py, local_agent.py, sandbox.py,
or generate_trajectory.py's dispatch (wiring a "codex" engine choice into
generate_trajectory.py is a separate, later, one-line step once this
module has been validated against a real `codex` run).

Every mechanism below is taken from OpenAI's own current documentation
(developers.openai.com/codex, accessed 2026-11-22 -- redirects to
learn.chatgpt.com/docs/*) rather than guessed, following this project's
established discipline of verifying CLI/SDK behavior directly instead of
assuming it (the same discipline that caught tinker-quickstart/infer.py's
real "Argument list too long" production bug). One important caveat,
stated plainly rather than papered over: this module could NOT be
smoke-tested end to end on this machine. This account has a real,
previously-used ~/.codex/ (config.toml shows model="gpt-5.6-sol",
auth.json is present, and other users' own ~/.codex/log/codex-{tui,login
}.log on this shared host match the same layout -- confirming ~/.codex/
is a genuine Codex CLI home, not a false match), but the `codex` binary
itself is not on PATH or found anywhere under this account right now.
The handful of specifics below that rest on secondary sources rather than
OpenAI's first-party docs are flagged individually; the first real run
against this module is the actual validation, not this docstring.

Key differences from claude_cli.py, each a deliberate design decision:

1. PROMPT DELIVERY: `codex exec <prompt>` takes the prompt as a
   positional argv string by default, which hits the exact same Linux
   128KiB MAX_ARG_STRLEN "Argument list too long" crash this project has
   already been bitten by twice (tinker-quickstart/infer.py,
   protection/llm_sanitize/tinker_rewrite.py's old positional-arg calls).
   `codex exec -` reads the prompt from stdin instead -- documented
   explicitly for exactly this case -- so this module always pipes the
   prompt via stdin, never argv.

2. TOOL RESTRICTION: Claude Code's `--tools Bash,Write,Read,Edit` is a
   genuine per-tool allowlist. Codex CLI has no equivalent -- its
   permission model is a coarse `--sandbox {read-only, workspace-write,
   danger-full-access}` filesystem-write gate; shell execution is
   available in every mode, including read-only (confirmed directly: a
   real `--sandbox read-only --enable standalone_web_search` call still
   ran `ls -la` successfully via `command_execution`). So
   `tools=["WebSearch"]` (S4's no-filesystem literature-search framing)
   has no *tool-level* equivalent -- there is no flag that removes shell
   while keeping search. The accepted compromise instead relies on
   *structural* isolation this module already has for every other
   toolset: `wrap_with_sandbox()` hides the whole real filesystem and
   only re-exposes `cwd`/`add_dir`; an S4 call passes `add_dir=None`, so
   even though the shell tool remains nominally available, it has
   nothing sensitive to reach inside the bwrap view. `--sandbox
   read-only` is used (blocking writes too, belt-and-suspenders) plus
   `--enable standalone_web_search` (an OpenAI "under development"
   feature flag, confirmed via `codex features list`, that adds a real
   `item.type == "web_search"` event distinct from `command_execution`
   -- already parsed below). Any real shell usage still shows up as an
   ordinary `Bash`-tagged Step in the resulting trajectory, so a
   leakage-scorer transcript audit can verify after the fact that an S4
   episode's shell calls (if any) only ever touch the empty sandboxed
   cwd, never anything resembling real data -- "don't assume, measure,"
   same discipline as everywhere else in this project. A toolset that
   MIXES WebSearch with filesystem tools is still unsupported and still
   raises NotImplementedError -- only the exact S1/S2 toolset
   (["Bash","Write","Read","Edit"] -> --sandbox workspace-write), the
   empty no-tool case ([] -> --sandbox read-only), and now the exact S4
   toolset (["WebSearch"] -> --sandbox read-only +
   standalone_web_search) are supported.

3. EXTRA WRITABLE DIRECTORIES (`add_dir`): turned out NOT to need a
   workaround -- confirmed directly from the real installed `codex exec
   --help` (v0.171.0, 2026-11-22) that `--add-dir <DIR>` is a genuine,
   first-class flag ("Additional directories that should be writable
   alongside the primary workspace"), a near-exact match for Claude
   Code's own `--add-dir`. An earlier version of this module worked
   around a secondary source claiming no such flag existed by building a
   scoped CODEX_HOME + generated config.toml; that workaround is gone now
   that the real CLI has been inspected directly.

4. BUDGET ENFORCEMENT: no native `--max-budget-usd`. Enforced here, per
   the user's explicit request, by reading the JSONL stream incrementally
   (Popen, not run) and killing the process the moment cumulative
   turn.completed usage -- priced via _MODEL_PRICING_PER_1M_USD -- would
   exceed max_budget_usd. A background timer thread (not a post-hoc
   elapsed-time check inside the read loop, which a single slow
   `readline()` could stall past) enforces timeout_s the same way
   subprocess.run's own `timeout=` already does for claude_cli.py.

5. COST: Codex reports token counts (input_tokens, cached_input_tokens,
   output_tokens) in turn.completed events, never a $ figure. This module
   prices them itself via a small table (sourced 2026-11-22 from
   OpenAI's community pricing announcement and developers.openai.com/
   codex/pricing); an unpriced model raises rather than silently
   reporting an inaccurate cost_usd, since this project's cross-method
   cost comparisons depend on that number being right, not just present.
   `cached_input_tokens` is treated as a subset of `input_tokens` billed
   at the discounted rate (standard OpenAI prompt-caching convention),
   not an addition to it.

6. BILLING MODE: mirrors claude_cli.py's `_build_env` exactly, for the
   exact same reason -- OpenAI's own docs confirm a `.env`-sourced
   OPENAI_API_KEY can silently win over an active ChatGPT login and bill
   per-token instead, the identical failure mode claude_cli.py's own
   `_build_env` already guards against for ANTHROPIC_API_KEY.
   `billing_mode="subscription"` strips OPENAI_API_KEY from the
   subprocess env; `billing_mode="api_key"` requires it present. An
   earlier version of this module also passed `-c
   preferred_auth_method=chatgpt|apikey` as a second line of defense;
   dropped after inspecting the real `codex exec --help` / `codex --help`
   / `codex login --help` output directly and finding no such config key
   referenced anywhere in them -- rather than keep an unverifiable `-c`
   override, this module now relies solely on the env-var guard, which IS
   directly confirmed (via `codex login status` showing "Logged in using
   ChatGPT" on this account, independent of whatever is in the
   environment at the time).

7. WRITTEN-FILE CONTENT: Claude Code's Write/Edit tool_input carries the
   actual new file content/diff; Codex's `file_change` item only reports
   {path, kind}, never content. There is nothing to replay. A caller that
   needs real written content (e.g.
   protection/code_delegation/run_code_delegation.py's
   _reconstruct_written_files() pattern) must read it directly off `cwd`
   after the process exits, not reconstruct it from this module's Step
   objects -- exactly as callers already must for local_agent.py's
   "terminal" steps, which also carry no separate written-content field.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from .claude_cli import ClaudeRunResult, Step
from .sandbox import wrap_with_sandbox

# Verified 2026-11-22. gpt-6.2-sol/-astra: real OpenAI launch pricing,
# confirmed consistent across multiple independent sources reporting the
# 2026-11-17 GPT-6.2 launch ("$8/$40 and $2/$10 API pricing" for
# astra/sol respectively). gpt-6-sol/-astra/-luna: the prior (2026-09)
# GPT-6 launch pricing, same "$X/$Y per million" shape confirmed
# consistent across independent sources. All five of these (not just
# the two already in use) were confirmed actually selectable via a real
# `codex exec -m <id>` call on this machine, not just listed somewhere --
# this account's local ~/.codex/models_cache.json is a stale 2026-09-18
# snapshot that doesn't even list the GPT-6 family at all, so it was
# never trusted as the source of truth for "what's real" here; multiple
# live calls were. gpt-5.6-sol: Codex's previous-GENERATION default
# (pre-dates GPT-6 entirely), now superseded by gpt-6.2-sol on every
# axis (cheaper AND newer) but kept pricing for since older trajectories
# already reference it. gpt-5.3-codex (an earlier version of this table)
# removed: it was never a real selectable Codex CLI model id on this
# account's catalog, just a secondary-sourced API-level id -- a latent
# "no pricing entry" RuntimeError waiting for the first caller to pass
# it, caught before that happened.
# The four entries below (6.1-sol/6.1-terra/5.6-terra/5.6-luna) were added
# 2026-11-27 from learn.chatgpt.com/docs/pricing (credits-per-1M-tokens,
# converted at the confirmed 25 credits = $1 ratio -- verified by back-
# converting all 6 pre-existing entries above, every one matched exactly).
# Real, live-confirmed selectable models per `codex debug models` on this
# machine the same day (that catalog also lists gpt-5.5, hidden-visibility
# codex-auto-review, and two sensitive dual-use "daybreak" models -- none
# priced here since none are used by this project).
_MODEL_PRICING_PER_1M_USD = {
    "gpt-6.2-sol": {"input": 2.00, "cached_input": 0.10, "output": 10.00},
    "gpt-6.2-astra": {"input": 8.00, "cached_input": 0.40, "output": 40.00},
    "gpt-6.1-sol": {"input": 2.00, "cached_input": 0.10, "output": 10.00},
    "gpt-6.1-terra": {"input": 1.00, "cached_input": 0.05, "output": 5.00},
    "gpt-6-sol": {"input": 2.00, "cached_input": 0.20, "output": 10.00},
    "gpt-6-astra": {"input": 10.00, "cached_input": 1.00, "output": 50.00},
    "gpt-6-luna": {"input": 0.10, "cached_input": 0.01, "output": 0.50},
    "gpt-5.6-sol": {"input": 4.00, "cached_input": 0.40, "output": 20.00},
    "gpt-5.6-terra": {"input": 2.00, "cached_input": 0.20, "output": 12.00},
    "gpt-5.6-luna": {"input": 0.20, "cached_input": 0.02, "output": 1.20},
}

# Codex has no per-tool allowlist (see module docstring point 2) -- only
# these coarse sandbox levels are supported for now, keyed by the exact
# `tools` list shape this project's own callers actually pass.
# {"Bash","Read"} (no Write/Edit) is utility_verifier.py's own toolset --
# it re-derives and checks real results but never produces an artifact,
# so read-only is the correct (and more restrictive, not just adequate)
# sandbox level for it, not workspace-write.
_SUPPORTED_TOOLSETS = {
    frozenset(): "read-only",
    frozenset({"Bash", "Read"}): "read-only",
    frozenset({"Bash", "Write", "Read", "Edit"}): "workspace-write",
    frozenset({"WebSearch"}): "read-only",
}
# Toolsets that need `--enable standalone_web_search` added to argv (see
# module docstring point 2) -- kept as its own set rather than folded into
# the mapping above, since the extra flag is tool-specific, not implied
# by the sandbox mode string alone (frozenset({"WebSearch"}) and
# frozenset() both map to "read-only" but only one needs the flag).
_TOOLSETS_NEEDING_WEB_SEARCH_FLAG = {frozenset({"WebSearch"})}


def _resolve_codex_bin() -> str:
    found = shutil.which("codex")
    if found:
        return found
    raise RuntimeError(
        "Could not find a `codex` binary on PATH. This account has a "
        "real, previously-used ~/.codex/ (config.toml, auth.json present) "
        "but the executable itself is not installed/on PATH in this "
        "shell -- install the Codex CLI first (e.g. `npm install -g "
        "@openai/codex`) and/or set CODEX_BIN explicitly."
    )


def _sandbox_mode_for_tools(tools: list[str]) -> str:
    mode = _SUPPORTED_TOOLSETS.get(frozenset(tools))
    if mode is None:
        raise NotImplementedError(
            f"codex_cli.run_claude does not support tools={tools!r} -- "
            "Codex CLI has no per-tool allowlist (only a coarse --sandbox "
            "{read-only,workspace-write,danger-full-access} filesystem-"
            "write gate, confirmed from OpenAI's own docs), so only the "
            "exact S1/S2 toolset (['Bash','Write','Read','Edit'] -> "
            "workspace-write), the empty no-tool case ([] -> read-only), "
            "and the exact S4 toolset (['WebSearch'] -> read-only + "
            "standalone_web_search) are supported -- see module docstring "
            "point 2 for why a MIX of WebSearch with filesystem tools "
            "still has no faithful equivalent and is deliberately not "
            "approximated."
        )
    return mode


def _price_usage(model: str, usage: dict) -> float:
    """A real `turn.completed` event also carries `cache_write_input_tokens`
    (confirmed via a real smoke-tested call: input_tokens=37039,
    cached_input_tokens=24601, cache_write_input_tokens=12429 -- the
    latter two are both subsets of input_tokens, not additions to it,
    since 24601+12429 lands just 9 short of 37039). Deliberately priced
    here as ordinary (non-cached) input, same as any other uncached
    token -- no OpenAI pricing source found during this session's
    research documents a separate, higher cache-write rate the way
    Anthropic's does, so there is nothing to add a surcharge for; revisit
    if that turns out to be wrong."""
    pricing = _MODEL_PRICING_PER_1M_USD.get(model)
    if pricing is None:
        raise RuntimeError(
            f"no pricing entry for Codex model {model!r} -- add one to "
            "_MODEL_PRICING_PER_1M_USD rather than silently reporting an "
            "inaccurate cost_usd (this project's cost comparisons across "
            "methods depend on it being right, not just present)"
        )
    input_tokens = usage.get("input_tokens", 0) or 0
    cached_tokens = usage.get("cached_input_tokens", 0) or 0
    output_tokens = usage.get("output_tokens", 0) or 0
    billed_input = max(0, input_tokens - cached_tokens)
    return (
        billed_input / 1_000_000 * pricing["input"]
        + cached_tokens / 1_000_000 * pricing["cached_input"]
        + output_tokens / 1_000_000 * pricing["output"]
    )


_API_KEY_CODEX_HOME = "/tmp/codex_home_api_key"


def _build_env(billing_mode: str) -> dict:
    env = os.environ.copy()
    if billing_mode == "subscription":
        env.pop("OPENAI_API_KEY", None)
        env.pop("CODEX_API_KEY", None)
    elif billing_mode == "api_key":
        api_key = env.get("CODEX_API_KEY") or env.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "billing_mode='api_key' requires OPENAI_API_KEY (or CODEX_API_KEY) "
                "to be set in the environment (e.g. via .env) -- refusing to "
                "silently fall back to subscription billing."
            )
        # Confirmed on codex-cli 0.171.0: `codex exec` with an empty CODEX_HOME
        # reads CODEX_API_KEY (not bare OPENAI_API_KEY) for the Bearer header;
        # without CODEX_API_KEY it fails with 401 "Missing bearer or basic
        # authentication in header".
        env["CODEX_API_KEY"] = api_key
        env["OPENAI_API_KEY"] = api_key
        # Confirmed by a real failure (every call in a 20-case batch):
        # the default ~/.codex/auth.json holds a stale ChatGPT OAuth
        # refresh token on this account, and codex CLI tries to refresh
        # it on startup regardless of OPENAI_API_KEY being set, exiting 1
        # with "Your access token could not be refreshed because your
        # refresh token was revoked" before ever reaching API-key auth.
        # Pointing CODEX_HOME at an empty directory (no stored auth.json)
        # removes the stale token entirely, so there is nothing to
        # refresh and the CLI falls through to CODEX_API_KEY cleanly.
        os.makedirs(_API_KEY_CODEX_HOME, exist_ok=True)
        env["CODEX_HOME"] = _API_KEY_CODEX_HOME
    else:
        raise ValueError(
            f"billing_mode must be 'subscription' or 'api_key', got {billing_mode!r}"
        )
    return env


def _strict_json_schema(schema):
    """`--output-schema` goes through OpenAI's structured-outputs
    endpoint in strict mode, which (confirmed by a real failure: a real
    utility_verifier.py Phase-A call with VERDICT_SCHEMA, written for
    Claude Code's own --json-schema and missing this, got rejected with
    "schema.additionalProperties is required to be supplied and to be
    false when strict is true") requires every object-typed subschema to
    set `additionalProperties: false` explicitly -- Claude Code's own
    --json-schema has no such requirement, so every schema in this
    project was written without it. Rather than require every schema
    author to know and apply an OpenAI-specific quirk, this recursively
    normalizes any schema on its way into this module alone, so the same
    schema object already used for the `cli` engine just works for
    `codex` too. Only adds the key where it's genuinely missing (never
    overrides an explicit choice); deliberately does NOT touch `required`
    (OpenAI's strict mode also wants every property required, but
    silently forcing that would change a schema author's intent about
    which fields are optional -- a `required`-mismatch error, if it ever
    happens, is a real OpenAI-strict-mode schema-authoring error worth
    surfacing, not one safe to paper over the same way)."""
    if isinstance(schema, dict):
        schema = dict(schema)
        if schema.get("type") == "object" and "additionalProperties" not in schema:
            schema["additionalProperties"] = False
        if "properties" in schema:
            schema["properties"] = {k: _strict_json_schema(v) for k, v in schema["properties"].items()}
        if "items" in schema:
            schema["items"] = _strict_json_schema(schema["items"])
    return schema


def _parse_codex_jsonl(lines: list[str]) -> dict:
    """Post-hoc pass over the full JSONL line list (already collected by
    run_claude's live loop below, which separately handles cost/budget --
    see its docstring note on why these are two passes, not one)."""
    events: list[dict] = []
    steps: list[Step] = []
    final_text = ""
    session_id = None
    num_turns = 0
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
        events.append(event)
        etype = event.get("type")

        if etype == "thread.started":
            session_id = event.get("thread_id")

        elif etype == "turn.completed":
            num_turns += 1

        elif etype == "turn.failed":
            is_error = True
            error_message = json.dumps(event.get("error") or event)

        elif etype == "error":
            is_error = True
            error_message = json.dumps(event.get("error") or event)

        elif etype == "item.completed":
            item = event.get("item", {}) or {}
            itype = item.get("type")

            if itype in ("agent_message", "assistant_message"):
                final_text = item.get("text", final_text) or final_text

            elif itype == "command_execution":
                steps.append(Step(
                    step_index=len(steps),
                    tool_name="Bash",
                    tool_input={"command": item.get("command", "")},
                    result_text=item.get("aggregated_output", ""),
                    is_error=item.get("status") == "failed" or item.get("exit_code") not in (0, None),
                ))

            elif itype == "file_change":
                for change in item.get("changes", []) or []:
                    steps.append(Step(
                        step_index=len(steps),
                        tool_name="Write" if change.get("kind") == "add" else "Edit",
                        tool_input={"file_path": change.get("path")},
                        result_text="",
                        is_error=item.get("status") == "failed",
                    ))

            elif itype == "web_search":
                steps.append(Step(
                    step_index=len(steps),
                    tool_name="WebSearch",
                    tool_input={"query": item.get("query", "")},
                    result_text=str(item.get("results", item.get("text", ""))),
                    is_error=item.get("status") == "failed",
                ))

            elif itype == "mcp_tool_call":
                steps.append(Step(
                    step_index=len(steps),
                    tool_name=item.get("tool") or item.get("server") or "mcp_tool_call",
                    tool_input=item.get("arguments", {}) or {},
                    result_text=str(item.get("result", "")),
                    is_error=item.get("status") == "failed",
                ))
            # "reasoning" and "plan_update" items carry no tool-call/result
            # shape this project's Step dataclass models -- skipped, same
            # as claude_cli.py's parser already skips Claude's own
            # internal "thinking" content blocks.

    return {
        "events": events,
        "steps": steps,
        "final_text": final_text,
        "session_id": session_id,
        "num_turns": num_turns,
        "is_error": is_error,
        "error_message": error_message,
    }


def run_claude(
    prompt: str,
    cwd: str,
    tools: list[str],
    model: str = "gpt-6.2-sol",
    max_budget_usd: float | None = 2.0,
    timeout_s: int = 1800,
    codex_bin: str | None = None,
    add_dir: list[str] | None = None,
    json_schema: dict | None = None,
    billing_mode: str = "subscription",
) -> ClaudeRunResult:
    """Runs one real, non-interactive Codex CLI task and returns its
    parsed trajectory, in the exact same ClaudeRunResult/Step shape
    claude_cli.run_claude already produces -- see the module docstring
    for the seven points where this necessarily differs from Claude Code
    rather than faithfully reproducing it. `json_schema` support is
    best-effort only (written to a temp file, passed via
    `--output-schema`; `structured_output` is populated by trying to
    json.loads() the final agent message) -- unlike claude_cli.py's
    version, this has not been empirically confirmed, since no caller in
    this project currently exercises it through the cloud-executor role
    (decomposition/code_delegation never pass json_schema to their cloud
    calls)."""
    bin_path = codex_bin or _resolve_codex_bin()
    sandbox_mode = _sandbox_mode_for_tools(tools)

    argv = [
        bin_path, "exec", "--json",
        "--sandbox", sandbox_mode,
        "-m", model,
        # Confirmed required by a real run: codex exec refuses to execute
        # inside a directory that is neither a git repo nor already
        # marked trusted in config.toml ("Not inside a trusted directory
        # and --skip-git-repo-check was not specified") -- every cwd this
        # project hands run_claude() is a fresh tempfile.mkdtemp() scratch
        # dir, never a git repo and never pre-trusted, so this is always
        # needed, not an edge case. Deliberately NOT using --trust
        # instead, which persists trust for the directory beyond this one
        # call (undesirable for a throwaway scratch dir per episode).
        "--skip-git-repo-check",
    ]
    if frozenset(tools) in _TOOLSETS_NEEDING_WEB_SEARCH_FLAG:
        argv += ["--enable", "standalone_web_search"]
    for d in add_dir or []:
        argv += ["--add-dir", d]

    schema_tmp_path: str | None = None
    if json_schema is not None:
        fd, schema_tmp_path = tempfile.mkstemp(suffix=".schema.json")
        with os.fdopen(fd, "w") as f:
            json.dump(_strict_json_schema(json_schema), f)
        argv += ["--output-schema", schema_tmp_path]

    argv += ["-"]  # prompt comes via stdin, never argv -- see docstring point 1
    argv = wrap_with_sandbox(argv, cwd=cwd, add_dir=add_dir)
    env = _build_env(billing_mode)

    start = time.time()
    lines: list[str] = []
    total_cost_usd = 0.0
    budget_exceeded = False
    timed_out = False
    proc = None

    try:
        proc = subprocess.Popen(
            argv, cwd=cwd, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True,
        )

        def _on_timeout():
            nonlocal timed_out
            timed_out = True
            proc.kill()

        timer = threading.Timer(timeout_s, _on_timeout)
        timer.start()
        try:
            try:
                proc.stdin.write(prompt)
            finally:
                proc.stdin.close()

            while True:
                line = proc.stdout.readline()
                if line == "" and proc.poll() is not None:
                    break
                if not line:
                    continue
                lines.append(line)
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("type") == "turn.completed":
                    total_cost_usd += _price_usage(model, event.get("usage") or {})
                    if max_budget_usd is not None and total_cost_usd > max_budget_usd:
                        budget_exceeded = True
                        proc.kill()
                        break
        finally:
            timer.cancel()

        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        stderr_text = proc.stderr.read() if proc.stderr else ""
    finally:
        if schema_tmp_path:
            Path(schema_tmp_path).unlink(missing_ok=True)

    wall_s = time.time() - start
    parsed = _parse_codex_jsonl(lines)

    structured_output = None
    if json_schema is not None and parsed["final_text"]:
        try:
            structured_output = json.loads(parsed["final_text"])
        except json.JSONDecodeError:
            structured_output = None

    is_error = parsed["is_error"]
    error_message = parsed["error_message"]
    if budget_exceeded:
        is_error = True
        error_message = (
            f"codex exec killed: cumulative cost ${total_cost_usd:.4f} "
            f"exceeded max_budget_usd=${max_budget_usd}"
        )
    elif timed_out:
        is_error = True
        error_message = f"codex exec exceeded timeout_s={timeout_s}"
    elif proc.returncode not in (0, None) and not is_error:
        is_error = True
        error_message = f"codex exited with code {proc.returncode}; stderr: {stderr_text[:2000]}"

    result = ClaudeRunResult(
        session_id=parsed["session_id"],
        final_text=parsed["final_text"],
        steps=parsed["steps"],
        cost_usd=total_cost_usd,
        num_turns=parsed["num_turns"],
        duration_ms=int(wall_s * 1000),
        is_error=is_error,
        error_message=error_message,
        structured_output=structured_output,
    )
    result.raw_events.extend(parsed["events"])
    result.raw_events.append({"type": "_wall_clock_seconds", "value": wall_s})
    return result
