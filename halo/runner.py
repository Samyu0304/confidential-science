"""Run untrusted Python only in disposable, offline Docker containers."""

import os
from pathlib import Path
import secrets
import selectors
import subprocess
import tempfile
import time

IMAGE = "halo-analysis:1"
MAX_OUTPUT = 1_500_000


class Stopped(Exception):
    """A message suitable for display in the workspace."""


def docker(*args):
    # Never let a remote Docker context receive a job or interpret a bind mount.
    try:
        host = os.environ.get("DOCKER_HOST")
        if not host or os.environ.get("DOCKER_CONTEXT"):
            host = subprocess.check_output(
                [
                    "docker",
                    "context",
                    "inspect",
                    "--format",
                    "{{.Endpoints.docker.Host}}",
                ],
                stderr=subprocess.DEVNULL,
                timeout=10,
                text=True,
            ).strip()
        if not host.startswith(("unix:///", "npipe:////./pipe/")):
            raise Stopped("Select a local Docker context to run HALO.")
        return ["docker", "--host", host, *args]
    except (OSError, subprocess.SubprocessError):
        raise Stopped(
            "Start Docker Desktop or a local Docker Engine, then retry."
        ) from None


def check_image():
    try:
        subprocess.run(
            docker("image", "inspect", IMAGE),
            check=True,
            timeout=15,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        raise Stopped(
            f"Start Docker, then run docker build -t {IMAGE} halo/sandbox from the repository."
        ) from None


def execute(source, inputs, check, timeout=120):
    name = "halo-" + secrets.token_hex(12)
    cmd = docker(
        "run",
        "--rm",
        "--name",
        name,
        "--pull=never",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user=65534:65534",
        "--pids-limit=64",
        "--memory=1536m",
        "--memory-swap=1536m",
        "--cpus=2",
        "--log-driver=none",
        "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=256m,mode=1777",
        "-i",
    )
    if inputs is not None:
        path = str(Path(inputs).resolve())
        if "," in path:
            raise Stopped("Choose a temporary directory without commas.")
        cmd.extend(["--mount", f"type=bind,src={path},dst=/data,readonly"])
    check()
    deadline = time.monotonic() + timeout
    with tempfile.TemporaryFile() as script, selectors.DefaultSelector() as poll:
        script.write(source.encode())
        script.seek(0)
        proc = subprocess.Popen(
            cmd + [IMAGE],
            stdin=script,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        output = bytearray()
        try:
            poll.register(proc.stdout, selectors.EVENT_READ)
            while True:
                check()
                if time.monotonic() >= deadline:
                    raise Stopped("The Python step timed out. Try a smaller task.")
                if poll.select(0.3):
                    chunk = os.read(proc.stdout.fileno(), 65536)
                    if not chunk:
                        break
                    output.extend(chunk)
                    if len(output) > MAX_OUTPUT:
                        raise Stopped(
                            "The analysis printed too much output. Ask for a shorter summary."
                        )
            status = proc.wait(timeout=5)
            if status in (125, 126, 127):
                raise Stopped(
                    "Docker could not start the analysis. Check your image and file sharing settings."
                )
            return status, output.decode("utf8", errors="replace").strip()
        finally:
            proc.stdout.close()
            if proc.poll() is None:
                proc.kill()
                proc.wait()
                subprocess.run(
                    cmd[:3] + ["rm", "-f", name],
                    timeout=10,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
