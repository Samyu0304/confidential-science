"""A single active analysis per server. Only a per-run capability can read it."""

import secrets
import threading
import time

from .live import files_from, research
from .runner import Stopped


class Job:
    def __init__(self, port, local_model, provider, model):
        self.inference = None
        self.port, self.local_model = port, local_model
        self.provider, self.model = provider, model
        self.id = secrets.token_urlsafe(24)
        self.changed = threading.Condition()
        self.stopped = False
        self.deadline = time.monotonic() + 3600
        self.state = {
            "id": self.id,
            "stage": "starting",
            "status": "running",
            "requests": [],
        }

    def check(self):
        if self.stopped or time.monotonic() > self.deadline:
            raise Stopped("Analysis stopped or expired.")

    def stage(self, name):
        with self.changed:
            self.check()
            self.state.update(stage=name, status="running")

    def review(self, body):
        with self.changed:
            self.check()
            token = secrets.token_urlsafe(20)
            self.state.update(status="review", pending={"token": token, "body": body})
            if not self.changed.wait_for(
                lambda: self.stopped or "pending" not in self.state, timeout=600
            ):
                raise Stopped("The request expired without approval.")
            self.check()

    def update(self, action, request):
        with self.changed:
            if action == "approve":
                pending = self.state.get("pending")
                if not pending or request.get("token") != pending["token"]:
                    raise ValueError
                self.check()
                self.state["requests"].append(self.state.pop("pending")["body"])
                self.state.update(status="running")
                self.changed.notify_all()
            elif action == "cancel":
                if hasattr(self, "timer"):
                    self.timer.cancel()
                self.stopped = True
                self.state = {
                    "status": "cancelled",
                    "id": self.id,
                    "requests": self.state["requests"],
                }
                self.changed.notify_all()
            elif action != "status":
                raise ValueError
            return {**self.state, "requests": list(self.state["requests"])}

    def run(self, task, files):
        try:
            output = research(self, task, files)
            final = {"status": "done", **output}
        except Stopped as e:
            final = {"status": "error", "message": str(e)}
        except Exception:
            final = {
                "status": "error",
                "message": "This stage failed. Check the model response, Docker and input format.",
            }
        with self.changed:
            self.state.pop("pending", None)
            if not self.stopped:
                self.state.update(final)
            self.deadline = time.monotonic() + 900
            if not self.stopped:
                timer = threading.Timer(900, self.expire)
                timer.daemon = True
                self.timer = timer
                timer.start()

    def expire(self):
        with self.changed:
            self.state = {
                "id": self.id,
                "status": "error",
                "requests": [],
                "message": "This run expired.",
            }


class Jobs:
    def __init__(self, port, local_model, provider, model):
        self.port, self.local_model = port, local_model
        self.provider, self.model = provider, model
        self.lock = threading.Lock()
        self.current = None
        self.inference = None

    def dispatch(self, action, request):
        with self.lock:
            if action == "start":
                if self.current and self.current.state["status"] in (
                    "running",
                    "review",
                ):
                    return 409, {
                        "message": "Another analysis is running. Finish or stop it first."
                    }
                task, files = files_from(request)
                cloud = request.get("cloud", False)
                if type(cloud) is not bool or (cloud and not self.provider):
                    raise ValueError
                job = Job(
                    self.port,
                    self.local_model,
                    self.provider if cloud else None,
                    self.model,
                )
                if self.current:
                    self.current.update("cancel", {})
                job.inference = self.inference
                self.current = job
                threading.Thread(
                    target=job.run, args=(task, files), daemon=True
                ).start()
                return 202, job.update("status", {})
            job = self.current
            if not job or request.get("id") != job.id:
                return 404, {}
            if action == "forget":
                job.update("cancel", {})
                self.current = None
                return 200, {}
            return 200, job.update(action, request)
