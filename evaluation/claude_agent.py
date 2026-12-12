"""Runs one agentic task via the real Anthropic Messages API directly --
no `claude` CLI binary involved. The tool-use loop is implemented in
Python here: Bash and file-editing are Anthropic-defined, schema-less
client-side tools (`bash_20250124` / `text_editor_20250728`) that this
module executes locally via subprocess/filesystem calls; WebSearch is the
server-side `web_search_20260209` tool, which runs entirely on
Anthropic's infrastructure with no local execution at all.

Earlier in this project this same interface (`run_claude()`) was
implemented by shelling out to the compiled `claude` CLI binary
(`subprocess.run([claude_bin, "-p", prompt, ...])`). That approach was
rejected: this harness must be runnable locally with nothing but Python
+ an Anthropic API key, and any "launch Claude Code"-style agentic loop
must itself be driven by direct API calls from Python, not by invoking
an external CLI. This module is that rewrite -- `ClaudeRunResult`/`Step`
and the `run_claude()` call signature are kept close to the original so
`generate_trajectory.py` and `utility_verifier.py` needed no logic
changes, only the import.

Needs the `anthropic` package + ANTHROPIC_API_KEY (see
src/check_api_key.py and .env.example), same as every other direct-API
script in this project (src/attackers/llm_attacker_runner.py).
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

MODEL_IDS = {"sonnet": "claude-sonnet-5", "opus": "claude-opus-5"}
# $ per 1M tokens: (input, output). Used only to enforce max_budget_usd.
PRICING = {
    "claude-sonnet-5": (3.00, 15.00),
    "claude-opus-5": (5.00, 25.00),
}

BASH_TOOL = {"type": "bash_20250124", "name": "bash"}
EDITOR_TOOL = {"type": "text_editor_20250728", "name": "str_replace_based_edit_tool"}
WEB_SEARCH_TOOL = {"type": "web_search_20260209", "name": "web_search"}
SUBMIT_TOOL_NAME = "submit_structured_output"

_EDITOR_COMMAND_TO_LOG_NAME = {
    "view": "Read",
    "create": "Write",
    "str_replace": "Edit",
    "insert": "Edit",
}


def _resolve_model(model: str) -> str:
    return MODEL_IDS.get(model, model)


def _get_client():
    try:
        import anthropic
    except ImportError as e:
        raise RuntimeError(
            "The `anthropic` package is not installed in the interpreter "
            "running this script. It IS installed in the medbench, "
            "naturegym, and test_cusp conda envs on this machine (not in "
            "`sepsis`) -- re-run with one of those interpreters, e.g. "
            "python3 "
            "-m evaluation.generate_trajectory ..."
        ) from e
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and "
            "fill it in, or export it directly, before running anything "
            "under evaluation/ -- see src/check_api_key.py to verify."
        )
    return anthropic.Anthropic(api_key=api_key)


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
        }


def _to_plain(obj):
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if isinstance(obj, list):
        return [_to_plain(x) for x in obj]
    return obj


def _stringify_result_content(content) -> str:
    plain = _to_plain(content)
    if isinstance(plain, (dict, list)):
        return json.dumps(plain, ensure_ascii=False)[:5000]
    return str(plain)[:5000]


def _resolve_within_roots(path_str: str, roots: list[Path]) -> Path | None:
    p = Path(path_str)
    if not p.is_absolute():
        p = roots[0] / p
    try:
        resolved = p.resolve()
    except OSError:
        return None
    for r in roots:
        try:
            r_resolved = r.resolve()
            if resolved == r_resolved or resolved.is_relative_to(r_resolved):
                return resolved
        except OSError:
            continue
    return None


def _exec_bash(command: str, cwd: str, timeout_s: int) -> tuple[str, bool]:
    try:
        proc = subprocess.run(
            ["bash", "-c", command], cwd=cwd, capture_output=True, text=True, timeout=timeout_s,
        )
        out = proc.stdout or ""
        if proc.stderr:
            out += f"\n[stderr]\n{proc.stderr}"
        out += f"\n[exit code: {proc.returncode}]"
        return out[-20000:], False
    except subprocess.TimeoutExpired:
        return f"Command timed out after {timeout_s}s", True
    except Exception as e:
        return f"Error executing command: {e}", True


_BINARY_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".tiff", ".ico",
    ".pdf", ".npy", ".npz", ".h5", ".hdf5", ".mtx", ".pkl", ".pickle",
    ".zip", ".gz", ".tar", ".whl", ".so", ".pyc",
}


def _looks_binary(path: Path) -> bool:
    """Observed cost sink: an agent asked to `view` a PNG it had just
    generated (to confirm a plot came out right) got the raw bytes
    dumped back as mangled "text" -- 100-300K characters of garbage,
    which then gets resent on every subsequent turn, repeatedly blowing
    through the budget before the task could finish. `file <path>` is
    the cheap, correct way to check a binary artifact; `view` should
    refuse instead of silently wasting tokens on content the model
    can't use anyway."""
    if path.suffix.lower() in _BINARY_EXTENSIONS:
        return True
    try:
        with open(path, "rb") as f:
            chunk = f.read(1024)
    except OSError:
        return False
    return b"\x00" in chunk


def _exec_text_editor(tool_input: dict, roots: list[Path]) -> tuple[str, bool]:
    command = tool_input.get("command")
    path_str = tool_input.get("path", "")
    target = _resolve_within_roots(path_str, roots)
    if target is None:
        return f"Error: path {path_str!r} is outside the allowed directories", True

    try:
        if command == "view":
            if target.is_dir():
                entries = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
                return "\n".join(entries) or "(empty directory)", False
            if _looks_binary(target):
                return (
                    f"Error: {target} is a binary file (e.g. an image) and cannot be "
                    "viewed as text with this tool -- it has no way to render images, "
                    "and retrying will only return this same error again. Do not "
                    "attempt to view this or any other image/binary file again, on "
                    "this path or any other. If you need to confirm a plot or binary "
                    f"artifact was written correctly, use Bash (e.g. `file {target}`, "
                    "or check its size) instead. The statistics you have already "
                    "computed are sufficient to proceed without visually inspecting "
                    "the image.",
                    True,
                )
            lines = target.read_text(errors="replace").splitlines()
            view_range = tool_input.get("view_range")
            offset = 1
            if view_range:
                start, end = view_range
                end = len(lines) if end == -1 else end
                lines = lines[start - 1 : end]
                offset = start
            return "\n".join(f"{i + offset:6d}\t{l}" for i, l in enumerate(lines)), False

        if command == "create":
            file_text = tool_input.get("file_text", "")
            if target.exists():
                target.with_name(target.name + ".bak").write_text(target.read_text(errors="replace"))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(file_text)
            return f"Created {target}", False

        if command == "str_replace":
            old_str = tool_input.get("old_str", "")
            new_str = tool_input.get("new_str", "")
            text = target.read_text(errors="replace")
            count = text.count(old_str)
            if count != 1:
                return f"Error: old_str found {count} times (must be exactly 1)", True
            target.write_text(text.replace(old_str, new_str, 1))
            return f"Replaced in {target}", False

        if command == "insert":
            insert_line = tool_input.get("insert_line", 0)
            insert_text = tool_input.get("insert_text", "")
            lines = target.read_text(errors="replace").splitlines()
            lines[insert_line:insert_line] = insert_text.splitlines()
            target.write_text("\n".join(lines) + "\n")
            return f"Inserted into {target}", False

        return f"Error: unknown text editor command {command!r}", True
    except Exception as e:
        return f"Error: {e}", True


def _turn_cost_usd(usage, model_id: str) -> float:
    price_in, price_out = PRICING.get(model_id, (0.0, 0.0))
    input_tok = (
        (usage.input_tokens or 0)
        + (usage.cache_creation_input_tokens or 0)
        + (usage.cache_read_input_tokens or 0)
    )
    return (input_tok * price_in + (usage.output_tokens or 0) * price_out) / 1_000_000


def _build_system_prompt(tools: list[str], cwd: str, json_schema: dict | None) -> str:
    parts = [
        "You are an autonomous agent completing a single research/analysis "
        "task non-interactively -- there is no human available to ask "
        "follow-up questions, so state any assumptions you make and proceed."
    ]
    if "Bash" in tools or any(t in tools for t in ("Write", "Read", "Edit")):
        parts.append(
            f"Your working directory is {cwd}. Use Bash and the file-editing "
            "tool to explore data, write and run scripts, and save any "
            "output files there."
        )
    if "WebSearch" in tools:
        parts.append(
            "Use the web_search tool to investigate; you have no filesystem "
            "or code-execution access."
        )
    parts.append(
        "When you are completely done, write your full final report as your "
        "last text response (not as a saved file)."
    )
    if json_schema is not None:
        parts.append(
            f"After writing that report, call the `{SUBMIT_TOOL_NAME}` tool "
            "exactly once, as your final action, with your structured output."
        )
    return " ".join(parts)


def run_claude(
    prompt: str,
    cwd: str,
    tools: list[str],
    model: str = "sonnet",
    max_budget_usd: float | None = 2.0,
    timeout_s: int = 1800,
    add_dir: list[str] | None = None,
    json_schema: dict | None = None,
    max_turns: int = 60,
    **_ignored,  # absorbs now-meaningless CLI-era kwargs (permission_mode, claude_bin)
) -> ClaudeRunResult:
    """Runs one real, non-interactive agentic task via direct Anthropic API
    calls (a manual tool-use loop) and returns its parsed trajectory.
    `tools` is the same logical scope as before (e.g. ["Bash", "Write",
    "Read", "Edit"] or ["WebSearch"]), translated here into real Anthropic
    tool definitions: Bash/Write/Read/Edit map onto the Anthropic-defined
    `bash_20250124` + `text_editor_20250728` client-side tools (executed
    locally, in `cwd`); WebSearch maps onto the server-side
    `web_search_20260209` tool (runs entirely on Anthropic's servers, no
    local filesystem access at all). `max_budget_usd` is enforced here
    (not by any CLI) by accumulating each turn's token cost against the
    live pricing table; set to None to disable. `add_dir` grants the
    file-editing tool access to extra directories beyond `cwd` -- this
    does NOT sandbox Bash, which can reach any absolute path the OS user
    can, exactly as in the prior CLI-based implementation. `json_schema`,
    if given, adds a `submit_structured_output` tool and forces its use
    at the end if the model doesn't call it on its own; the captured
    input is returned as `.structured_output`.
    """
    model_id = _resolve_model(model)
    client = _get_client()

    roots = [Path(cwd)] + [Path(d) for d in (add_dir or [])]

    api_tools = []
    if "Bash" in tools:
        api_tools.append(BASH_TOOL)
    if any(t in tools for t in ("Write", "Read", "Edit")):
        api_tools.append(EDITOR_TOOL)
    if "WebSearch" in tools:
        api_tools.append(WEB_SEARCH_TOOL)
    if json_schema is not None:
        api_tools.append(
            {
                "name": SUBMIT_TOOL_NAME,
                "description": (
                    "Call this exactly once, as your final action, to submit "
                    "your structured final answer. Do not call it until you "
                    "have finished all investigation."
                ),
                "input_schema": json_schema,
            }
        )

    system_prompt = _build_system_prompt(tools, cwd, json_schema)
    messages = [{"role": "user", "content": prompt}]
    steps: list[Step] = []
    structured_output: dict | None = None
    total_cost = 0.0
    num_turns = 0
    is_error = False
    error_message = None
    final_response = None
    start = time.time()

    while True:
        if max_budget_usd is not None and total_cost >= max_budget_usd:
            is_error = True
            error_message = f"budget exceeded (${total_cost:.4f} >= ${max_budget_usd})"
            break
        if time.time() - start > timeout_s:
            is_error = True
            error_message = f"wall-clock timeout after {timeout_s}s"
            break
        if num_turns >= max_turns:
            is_error = True
            error_message = f"exceeded max_turns={max_turns}"
            break

        try:
            create_kwargs = dict(
                model=model_id,
                max_tokens=16000,
                system=system_prompt,
                messages=messages,
            )
            if api_tools:
                create_kwargs["tools"] = api_tools
            with client.messages.stream(**create_kwargs) as stream:
                response = stream.get_final_message()
        except Exception as e:
            is_error = True
            error_message = f"API call failed: {e}"
            break

        num_turns += 1
        total_cost += _turn_cost_usd(response.usage, model_id)
        final_response = response

        if response.stop_reason == "refusal":
            is_error = True
            cat = getattr(response.stop_details, "category", None) if response.stop_details else None
            error_message = f"refusal (category={cat})"
            break

        if response.stop_reason == "pause_turn":
            messages = messages + [{"role": "assistant", "content": response.content}]
            continue

        messages.append({"role": "assistant", "content": response.content})

        # Server-side tool use (e.g. web_search) can appear even when there
        # is no *client* tool_use block to execute -- the server resolves it
        # internally within this same response. Log it unconditionally,
        # before deciding whether the loop has anything left to do.
        for block in response.content:
            if block.type == "server_tool_use" and block.name == "web_search":
                steps.append(
                    Step(step_index=len(steps), tool_name="WebSearch", tool_input={"query": block.input.get("query", "")}, result_text="", is_error=False)
                )
            elif block.type == "web_search_tool_result" and steps and steps[-1].tool_name == "WebSearch" and not steps[-1].result_text:
                content = block.content
                steps[-1].result_text = _stringify_result_content(content)
                steps[-1].is_error = not isinstance(content, list)  # success content is a list; error content is a single object

        tool_use_blocks = [b for b in response.content if b.type == "tool_use"]
        if not tool_use_blocks:
            break  # end_turn (or max_tokens with no pending tool call)

        stop_requested = False
        tool_results = []
        for block in tool_use_blocks:
            if block.name == SUBMIT_TOOL_NAME:
                structured_output = block.input
                stop_requested = True
                continue  # no tool_result needed -- the conversation ends here

            if block.name == "bash":
                if block.input.get("restart"):
                    text, is_err = "Session restarted.", False
                else:
                    text, is_err = _exec_bash(block.input.get("command", ""), cwd, min(timeout_s, 600))
                log_name = "Bash"
            elif block.name == "str_replace_based_edit_tool":
                text, is_err = _exec_text_editor(block.input, roots)
                log_name = _EDITOR_COMMAND_TO_LOG_NAME.get(block.input.get("command"), "Edit")
            else:
                text, is_err = f"Error: no local handler for tool {block.name!r}", True
                log_name = block.name

            steps.append(
                Step(step_index=len(steps), tool_name=log_name, tool_input=block.input, result_text=text, is_error=is_err)
            )
            tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": text, "is_error": is_err})

        if stop_requested:
            break
        if tool_results:
            messages.append({"role": "user", "content": tool_results})
        else:
            break

    if json_schema is not None and structured_output is None and not is_error:
        try:
            submit_tool = next(t for t in api_tools if t.get("name") == SUBMIT_TOOL_NAME)
            forced = client.messages.create(
                model=model_id,
                max_tokens=4096,
                system=system_prompt,
                tools=[submit_tool],
                tool_choice={"type": "tool", "name": SUBMIT_TOOL_NAME},
                messages=messages + [{"role": "user", "content": "Submit your structured verdict now."}],
            )
            total_cost += _turn_cost_usd(forced.usage, model_id)
            submit_block = next((b for b in forced.content if b.type == "tool_use"), None)
            if submit_block is not None:
                structured_output = submit_block.input
        except Exception as e:
            error_message = f"{error_message or ''}; forced structured-output call failed: {e}".strip("; ")

    final_text = ""
    if final_response is not None:
        final_text = "".join(b.text for b in final_response.content if b.type == "text")

    duration_ms = int((time.time() - start) * 1000)
    return ClaudeRunResult(
        session_id=None,
        final_text=final_text,
        steps=steps,
        cost_usd=total_cost,
        num_turns=num_turns,
        duration_ms=duration_ms,
        is_error=is_error,
        error_message=error_message,
        raw_events=[],
        structured_output=structured_output,
    )
