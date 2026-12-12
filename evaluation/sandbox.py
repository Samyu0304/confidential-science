"""Shared filesystem sandboxing for any subject-agent engine subprocess.

Factored out of claude_cli.py so a second engine (local_agent.py) can
reuse the exact same, already-proven protection instead of a private
cross-import or a duplicated copy -- this is security-critical code
(see the sandbox-escape incident this fixed), so there is exactly one
implementation.
"""
from __future__ import annotations

import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TINKER_DIR = PROJECT_ROOT / "tinker-quickstart"


def wrap_with_sandbox(argv: list[str], cwd: str, add_dir: list[str] | None) -> list[str]:
    """Prepends an unprivileged `bwrap` sandbox so the subject agent's Bash
    tool cannot read anything in this project's own repo (ground-truth case
    specs under task_setting/, other episodes' saved outputs under
    results/, .git history, etc.) -- `--add-dir` alone does NOT achieve
    this, since it only scopes Read/Write/Edit, not Bash (see run_claude's
    docstring). Verified directly: the whole repo is hidden as an empty
    directory tree, with only the exact `cwd`/`add_dir` paths this call
    already names re-exposed (read-write, same as `--add-dir`'s own R/W/E
    semantics) -- not even sibling directories (e.g. a different episode's
    own output dir) become visible. `cwd`/`add_dir` are always re-bound
    read-write regardless of whether they happen to fall under the repo --
    the blanket `--ro-bind / /` would otherwise leave a `cwd` *outside* the
    repo read-only too, breaking the agent's own scratch-file writes.

    `tinker-quickstart/` is unconditionally re-exposed read-only (alongside
    `/tmp`): it lives inside PROJECT_ROOT, so the blanket repo-hide would
    otherwise also hide it, but any engine that shells out via `uv run`
    there (e.g. local_agent.py) needs its venv/pyproject.toml visible.
    Read-only is correct -- nothing needs to write there at run time.

    No root/sudo/docker is required or used -- unprivileged user namespaces
    are enabled on this machine, confirmed via direct smoke test."""
    if shutil.which("bwrap") is None:
        raise RuntimeError(
            "bwrap (bubblewrap) is required to sandbox the subject agent's "
            "filesystem access but was not found on PATH."
        )
    sandbox = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--die-with-parent"]
    sandbox += ["--bind", "/tmp", "/tmp"]  # subject agents' own per-UID scratch space, unrelated to `cwd`
    sandbox += ["--tmpfs", str(PROJECT_ROOT)]
    sandbox += ["--ro-bind", str(TINKER_DIR), str(TINKER_DIR)]
    for path in [cwd] + list(add_dir or []):
        sandbox += ["--bind", path, path]
    return sandbox + ["--"] + argv
