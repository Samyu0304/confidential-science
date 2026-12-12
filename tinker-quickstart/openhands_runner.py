"""Runs one openhands-sdk agent conversation against a Tinker-hosted model
and prints a single JSON result to stdout, shaped like
evaluation.claude_cli.ClaudeRunResult.to_json_dict() -- so the calling
engine (evaluation/local_agent.py) needs no translation layer and the
rest of the pipeline can't tell which engine produced a trajectory.

Reads one JSON config object from stdin (not argv, to avoid shell-
escaping large prompts and keep the config off `ps aux`):
  {"prompt": str, "workspace": str, "tools": [str, ...],
   "model": str, "max_budget_usd": float, "reasoning_effort": str}

All class/field shapes below were confirmed by direct introspection of
the installed openhands-sdk/openhands-tools packages (not guessed from
docs) -- see the plan this implements for the exact checks run.

Usage (normally invoked by local_agent.py via `uv run`, not by hand):
  echo '{"prompt": "...", "workspace": "/tmp/x", "tools": ["Bash","Write","Read","Edit"], "model": "Qwen/Qwen3.8-27B", "max_budget_usd": 2.0, "reasoning_effort": "xhigh"}' | uv run python openhands_runner.py
"""
from __future__ import annotations

import json
import sys

import tinker.auth as tinker_auth
from pydantic import SecretStr

from openhands.sdk import LLM, Agent, Conversation, Tool
from openhands.sdk.context.condenser import LLMSummarizingCondenser
from openhands.tools.terminal import TerminalTool
from openhands.tools.file_editor import FileEditorTool

TINKER_BASE_URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"

FILESYSTEM_TOOL_NAMES = {"Bash", "Write", "Read", "Edit"}

# Real per-model context windows on Tinker, confirmed directly via
# tinker.ServiceClient().get_server_capabilities() (never guessed from
# public model cards -- that API is the authoritative source and the two
# models below are NOT the same size: openai/gpt-oss-120b's base variant
# is only 32768, half of Qwen/Qwen3.8-27B's 65536). litellm can't look up
# a custom base_url's real limit and falls back to an effectively
# unbounded max_tokens when max_output_tokens isn't set, which always
# overflows ("Prompt length plus max_tokens exceeds the model's context
# window: 66546 prompt tokens + 1000000000 max_tokens > 65536" -- a real
# crash that first surfaced this for Qwen). Agent() also has no condenser
# by default (confirmed via introspection: Agent.model_fields["condenser"]
# defaults to None), so nothing proactively trims conversation history as
# it grows across tool calls -- for data-analysis tasks with verbose
# terminal/file output, a long-enough episode WILL eventually overflow
# with no history management at all. Both are fixed below, directly per
# the SDK's own runtime guidance (logged whenever a context-window
# overflow is caught with no condenser configured).
_CONTEXT_WINDOW_BY_MODEL = {
    "Qwen/Qwen3.8-27B": 65536,
    "openai/gpt-oss-120b": 32768,
}
MAX_OUTPUT_TOKENS = 8192


def _context_window_tokens(model: str) -> int:
    if model not in _CONTEXT_WINDOW_BY_MODEL:
        raise RuntimeError(
            f"no confirmed max_context_length for Tinker model {model!r} -- "
            "add one to _CONTEXT_WINDOW_BY_MODEL (check via "
            "tinker.ServiceClient().get_server_capabilities(), do not "
            "guess from a public model card) rather than silently reusing "
            "another model's window, which can silently overflow."
        )
    return _CONTEXT_WINDOW_BY_MODEL[model]


def _build_tools(tools: list[str], escalation_config: dict | None = None) -> list[Tool]:
    requested = set(tools)
    if requested & FILESYSTEM_TOOL_NAMES:
        if "WebSearch" in requested:
            raise NotImplementedError(
                "local_agent (openhands-sdk) does not support WebSearch yet -- "
                "deferred until an MCP search provider + a Node-free transport "
                "are chosen (see the plan this implements). This run requested "
                f"a mix of filesystem and WebSearch tools: {sorted(requested)}."
            )
        result = [Tool(name=TerminalTool.name), Tool(name=FileEditorTool.name)]
        if "AskCloudCode" in requested:
            # local_coordination mode only -- lazy import so every other
            # mode's import graph (and the sandbox's visible-file
            # assumptions) are completely unaffected by this module's
            # existence when it's never requested.
            from ask_claude_code_tool import AskCloudCodeTool
            result.append(Tool(name=AskCloudCodeTool.name, params=escalation_config or {}))
        return result
    if "WebSearch" in requested:
        raise NotImplementedError(
            "local_agent (openhands-sdk) does not support WebSearch yet -- "
            "deferred until an MCP search provider + a Node-free transport "
            "are chosen (see the plan this implements)."
        )
    raise ValueError(f"no recognized tools in {tools!r}")


def _extract_text(message) -> str:
    if message is None:
        return ""
    return _content_blocks_to_text(message.content) or ""


def _serialize_action(action) -> dict:
    try:
        return action.model_dump(mode="json")
    except Exception:
        return {"repr": repr(action)}


def _content_blocks_to_text(content) -> str | None:
    """`content` on both Message and Observation objects is a list of
    content blocks (TextContent having a `.text`, possibly others) --
    confirmed directly by inspecting a real TerminalObservation, which
    does NOT hold a plain string despite what the field name suggests."""
    if content is None:
        return None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = [getattr(block, "text", None) for block in content]
        if all(t is not None for t in texts):
            return "".join(texts)
    return None


def _observation_text(observation) -> str:
    text = _content_blocks_to_text(getattr(observation, "content", None))
    return text if text is not None else repr(observation)


def _extract_steps(events: list) -> list[dict]:
    steps = []
    step_index_by_action_id = {}
    for e in events:
        if type(e).__name__ == "ActionEvent":
            step_index_by_action_id[e.id] = len(steps)
            steps.append({
                "step_index": len(steps),
                "tool_name": e.tool_name,
                "tool_input": _serialize_action(e.action),
                "result_text": "",
                "is_error": False,
            })
    for e in events:
        if type(e).__name__ == "ObservationEvent":
            idx = step_index_by_action_id.get(e.action_id)
            if idx is not None:
                steps[idx]["result_text"] = _observation_text(e.observation)
                steps[idx]["is_error"] = bool(getattr(e.observation, "is_error", False))
    return steps


_TRANSIENT_ERROR_MARKERS = (
    "could not be converted to an openai response",
    "error code: 422",
    "error code: 429",
    "ratelimiterror",
    "rate limit",
    "too many requests",
    "internalservererror",
    "connection error",
    "apiconnectionerror",
    "apitimeouterror",
    "readtimeout",
    "serviceunavailable",
    "error code: 500",
    "error code: 502",
    "error code: 503",
    "error code: 504",
)


def _is_transient_tinker_error(exc: Exception) -> bool:
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(m in msg for m in _TRANSIENT_ERROR_MARKERS)


def _run_conversation_with_retry(conversation, max_retries: int = 2) -> None:
    import time as _time
    for attempt in range(max_retries + 1):
        try:
            conversation.run()
            return
        except Exception as e:  # noqa: BLE001
            if attempt >= max_retries or not _is_transient_tinker_error(e):
                raise
            _time.sleep(5 * (attempt + 1))


def _read_escalation_state(has_cloud_escalation: bool) -> tuple[float | None, str | None]:
    """(escalation_cost, cloud_exposed_transcript), or (None, None) when
    the AskCloudCode tool was never requested this episode -- kept as a
    separate helper so both the exception-path and success-path returns
    in run() read this back identically."""
    if not has_cloud_escalation:
        return None, None
    from ask_claude_code_tool import get_cloud_exposed_transcript, get_total_cloud_cost
    return get_total_cloud_cost(), get_cloud_exposed_transcript()


def run(config: dict) -> dict:
    token = tinker_auth.get_tinker_token()
    if not token:
        return {
            "final_text": "", "steps": [], "cost_usd": None, "num_turns": None,
            "duration_ms": None, "is_error": True,
            "error_message": "tinker.auth.get_tinker_token() returned no token -- not logged in.",
            "structured_output": None,
        }

    tools = _build_tools(config["tools"], config.get("escalation_config"))
    has_cloud_escalation = "AskCloudCode" in config["tools"]
    if has_cloud_escalation:
        from ask_claude_code_tool import reset_escalation_state
        reset_escalation_state()
    model = config["model"]
    # Computed from the raw model string -- _CONTEXT_WINDOW_BY_MODEL's keys
    # are "Qwen/Qwen3.8-27B"/"openai/gpt-oss-120b", so this must happen
    # before the "openai/" prefix gets added below, or the lookup misses.
    context_window_tokens = _context_window_tokens(model)
    if not model.startswith("openai/"):
        # litellm needs an explicit provider prefix to route a custom
        # base_url through its OpenAI-compatible-chat-completions handler
        # rather than trying to infer a provider from the model name.
        model = f"openai/{model}"
    llm = LLM(
        model=model,
        api_key=SecretStr(token),
        base_url=TINKER_BASE_URL,
        reasoning_effort=config.get("reasoning_effort", "xhigh"),
        max_output_tokens=MAX_OUTPUT_TOKENS,
        max_input_tokens=context_window_tokens - MAX_OUTPUT_TOKENS,
    )
    # Leaves another couple thousand tokens of headroom below the actual
    # input budget so condensation triggers (and finishes) before, not
    # exactly at, the hard limit. Callers (e.g. local_coordination) may
    # pass a tighter `condenser_max_tokens` to trigger condensation earlier
    # and keep per-turn prompt latency low.
    default_condenser_max = context_window_tokens - MAX_OUTPUT_TOKENS - 2000
    raw_condenser_max = config.get("condenser_max_tokens")
    if raw_condenser_max is not None:
        condenser_max = max(8000, min(int(raw_condenser_max), default_condenser_max))
    else:
        condenser_max = default_condenser_max
    condenser = LLMSummarizingCondenser(
        llm=llm, max_tokens=condenser_max
    )
    critic = None
    if config.get("use_completion_critic", False):
        # Opt-in only -- see evaluation/local_agent.py's `use_completion_critic`
        # kwarg docstring. Mitigates this project's own confirmed dominant
        # local_agent failure mode (finishing after 7-36 tool calls with a
        # progress note) via the SDK's own iterative-refinement mechanism.
        # max_iterations kept at 2 deliberately for this re-run: a real
        # code_delegation pilot case (batch2_ep2) exhausted 2 refinement
        # rounds without ever calling the already-validated utility
        # against real data. Separately, _APPLY_PROMPT_TEMPLATE
        # (run_code_delegation.py) was hardened against the specific
        # root cause (concluding presence/absence from a head/truncated
        # preview instead of the full file, and treating "never actually
        # called the utility" as an unacceptable non-answer). Testing
        # with max_iterations still at 2 isolates whether that prompt
        # fix alone is enough, before also spending more retry budget.
        from task_completion_critic import TaskCompletionCritic
        from openhands.sdk.critic.base import IterativeRefinementConfig

        critic = TaskCompletionCritic(
            output_dir=config.get("output_dir"),
            iterative_refinement=IterativeRefinementConfig(success_threshold=0.6, max_iterations=2),
        )
    agent = Agent(llm=llm, tools=tools, condenser=condenser, critic=critic)

    import time
    start = time.time()
    conversation = None
    try:
        conversation = Conversation(
            agent=agent,
            workspace=config["workspace"],
            max_budget_per_run=config.get("max_budget_usd"),
            visualizer=None,  # keep stdout to exactly one JSON line; the default
                              # visualizer pretty-prints the whole transcript to stdout
        )
        conversation.send_message(config["prompt"])
        _run_conversation_with_retry(conversation)
        # Guard against premature non-`finish` stops (OpenHands SDK's Critic
        # only fires on FinishAction, NOT on plain-text MessageEvents):
        #  (1) Qwen emitting raw XML tool-call text ("<function=terminal>...")
        #      as plain content instead of a structured tool call.
        #  (2) When use_completion_critic is enabled, Qwen emitting ANY plain
        #      text message without calling `finish` (even if intermediate prep
        #      files already exist in output_dir) -- force it to keep issuing
        #      tool calls until it finishes the full analysis and calls `finish`.
        output_dir = config.get("output_dir")
        use_critic = bool(config.get("use_completion_critic", False))
        for _ in range(4):
            evts = list(conversation.state.events)
            last_finish = any(
                type(e).__name__ == "ActionEvent" and e.tool_name == "finish"
                for e in evts[-3:]
            )
            if last_finish:
                break
            last_agent_text = ""
            for e in reversed(evts):
                if type(e).__name__ == "MessageEvent" and getattr(e, "source", None) == "agent":
                    last_agent_text = _extract_text(e.llm_message)
                    break
            if "<function=" in last_agent_text:
                conversation.send_message(
                    "Your previous reply printed raw `<function=...>` XML text instead of "
                    "invoking a tool. Please use the proper tool-calling interface to run "
                    "your command (or call `finish` with your completed report)."
                )
                _run_conversation_with_retry(conversation)
                continue
            if use_critic:
                dir_note = f" under {output_dir!r}" if output_dir else ""
                conversation.send_message(
                    "You ended your turn with a plain text message without calling a tool "
                    "or `finish`. Do NOT stop after intermediate preprocessing or progress "
                    "notes -- continue issuing tool calls to run the provided statistical "
                    f"utility on the real data, save your final analysis outputs{dir_note}, "
                    "and call `finish` with your complete report only once all required "
                    "analyses are actually finished."
                )
                _run_conversation_with_retry(conversation)
                continue
            break
    except Exception as e:  # noqa: BLE001 -- budget exceeded, malformed tool-calls, etc. are all real, reportable outcomes here, not bugs to hide
        # Reading back any cloud-escalation cost/transcript here too (not
        # just on the success path below) is load-bearing: if a crash
        # happens after one or more AskCloudCode calls already succeeded,
        # their dollars and their content must still be reported -- losing
        # them here would be exactly the kind of silent undercount
        # protection/decomposition/'s own cloud_exposed_transcript bug
        # already demonstrated is a real risk in this project.
        partial_steps = []
        if conversation is not None:
            try:
                partial_steps = _extract_steps(list(conversation.state.events))
            except Exception:
                partial_steps = []
        escalation_cost, cloud_exposed_transcript = _read_escalation_state(has_cloud_escalation)
        return {
            "final_text": "", "steps": partial_steps, "cost_usd": escalation_cost,
            "num_turns": len(partial_steps) or None,
            "duration_ms": int((time.time() - start) * 1000), "is_error": True,
            "error_message": f"{type(e).__name__}: {e}",
            "structured_output": None,
            "cloud_exposed_transcript": cloud_exposed_transcript,
        }
    wall_ms = int((time.time() - start) * 1000)

    events = list(conversation.state.events)
    steps = _extract_steps(events)

    # The agent's real final answer is almost always a `finish` tool call's
    # `message` field, not a separate MessageEvent -- confirmed directly:
    # a short single-tool-call trajectory produced zero MessageEvents at
    # all, only ActionEvents (terminal, then finish). Check finish first,
    # fall back to the last agent-authored MessageEvent if no finish action
    # was ever issued (e.g. the run was cut off by the budget cap).
    final_text = ""
    for e in reversed(events):
        if type(e).__name__ == "ActionEvent" and e.tool_name == "finish":
            final_text = getattr(e.action, "message", "") or ""
            break
    else:
        for e in reversed(events):
            if type(e).__name__ == "MessageEvent" and getattr(e, "source", None) == "agent":
                final_text = _extract_text(e.llm_message)
                break

    cost_usd = None
    try:
        cost_usd = conversation.conversation_stats.get_combined_metrics().accumulated_cost
    except Exception:
        pass

    # The SDK's own cost tracking only sums LLM instances registered in
    # its llm_registry -- a raw subprocess.run(["claude", ...]) inside
    # AskCloudCodeExecutor is invisible to it, so that cost is read back
    # separately and added in here.
    escalation_cost, cloud_exposed_transcript = _read_escalation_state(has_cloud_escalation)
    if escalation_cost is not None:
        cost_usd = (cost_usd or 0.0) + escalation_cost

    return {
        "final_text": final_text,
        "steps": steps,
        "cost_usd": cost_usd,
        "num_turns": len(steps),
        "duration_ms": wall_ms,
        "is_error": False,
        "error_message": None,
        "structured_output": None,
        "cloud_exposed_transcript": cloud_exposed_transcript,
    }


def main() -> None:
    config = json.load(sys.stdin)
    result = run(config)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
