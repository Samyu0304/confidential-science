import base64
import http.client
import json
import os
from pathlib import Path
import threading
import time
import unittest
from unittest.mock import patch

from halo.__main__ import server
from halo.jobs import Job, Jobs
from halo.live import files_from, research
from halo.runner import Stopped, execute

TASK = "Which group has the largest spread of Nebula42?"
DATA = b"team,Nebula42\na,1\na,7\nb,3\nb,4\n"
FILES = [{"name": "secret.csv", "data": base64.b64encode(DATA).decode()}]
INSPECT = "import pandas as pd\nprint(pd.read_csv('/data/secret.csv').columns)"
PLAN = "GENERIC_SPEC: Find the range per group.\nAPPLICATION_NOTES: Use Nebula42."
MODULE = """def analyze(x):
    return x.max()-x.min()
def self_test():
    import numpy as np
    assert analyze(np.array([2,8,4])) == 6
"""
DRIVER = """import pandas as pd
from utility import analyze
df = pd.read_csv('/data/secret.csv')
print({k:int(analyze(g.Nebula42)) for k,g in df.groupby("team")})
"""
REPORT = "Group a has the largest range (6)."


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.jobs = Jobs(8080, "test-local", "openai", "test-cloud")
        self.cloud = self.enter("halo.live.complete", return_value=MODULE)
        self.local = self.enter(
            "halo.live.chat", side_effect=[INSPECT, PLAN, DRIVER, REPORT]
        )
        self.enter("halo.live.check_image")
        self.run_code = self.enter(
            "halo.live.execute",
            side_effect=[
                (0, "Nebula42"),
                (0, "HALO_TEST_OK"),
                (0, "__HALO_CALLED__\n{'a': 6, 'b': 1}"),
            ],
        )

    def enter(self, path, **kw):
        mock = patch(path, **kw)
        self.addCleanup(mock.stop)
        return mock.start()

    def wait(self, status):
        end = time.monotonic() + 4
        while time.monotonic() < end:
            _, state = self.jobs.dispatch("status", {"id": self.id})
            if state["status"] == status:
                return state
            time.sleep(0.01)
        self.fail(str(state))

    def start(self, cloud=True):
        status, state = self.jobs.dispatch(
            "start", {"task": TASK, "files": FILES, "cloud": cloud}
        )
        self.assertEqual(status, 202)
        self.id = state["id"]
        self.addCleanup(self.jobs.dispatch, "forget", {"id": self.id})

    def test_real_coordinator_and_exact_review(self):
        self.start()
        draft = self.wait("review")["pending"]
        self.cloud.assert_not_called()
        for term in (TASK, "secret.csv", "Nebula42", "APPLICATION_NOTES"):
            self.assertNotIn(term, json.dumps(draft))
        self.assertEqual(self.jobs.dispatch("status", {"id": "other"})[0], 404)
        self.assertEqual(self.jobs.dispatch("start", {})[0], 409)
        with self.assertRaises(ValueError):
            self.jobs.dispatch("approve", {"id": self.id, "token": "wrong"})
        request = {"id": self.id, "token": draft["token"], "body": "tamper"}
        self.jobs.dispatch("approve", request)
        state = self.wait("done")
        self.cloud.assert_called_once_with("openai", draft["body"], timeout=180)
        self.assertEqual(state["report"], REPORT)
        self.assertEqual(state["utility"], MODULE)
        self.assertIn(state["output"], self.local.call_args.args[2])
        self.assertIsNone(self.run_code.call_args_list[1].args[1])
        self.assertFalse(Path(self.run_code.call_args.args[1]).exists())
        with self.assertRaises(ValueError):
            self.jobs.dispatch("approve", request)

    def test_reactive_debug_requires_another_approval(self):
        self.local.side_effect = [
            INSPECT,
            PLAN,
            DRIVER,
            DRIVER,
            DRIVER,
            "GENERIC_SPEC: Support arrays with missing values.\nAPPLICATION_NOTES: Nebula42",
            DRIVER,
            REPORT,
        ]
        self.run_code.side_effect = (
            [(0, "schema"), (0, "HALO_TEST_OK")]
            + [(1, "PrivateTraceback 42")] * 3
            + [(0, "HALO_TEST_OK"), (0, "__HALO_CALLED__\n6")]
        )
        self.start()
        first = self.wait("review")["pending"]
        approve = {"id": self.id, "token": first["token"]}
        self.jobs.dispatch("approve", approve)
        second = self.wait("review")["pending"]
        self.cloud.assert_called_once()
        self.assertNotEqual(first["token"], second["token"])
        self.assertIn("missing values", json.dumps(second))
        self.assertNotIn("PrivateTraceback", json.dumps(second))
        self.assertNotIn("Nebula42", json.dumps(second))
        with self.assertRaises(ValueError):
            self.jobs.dispatch("approve", approve)
        self.jobs.dispatch("approve", {"id": self.id, "token": second["token"]})
        self.assertEqual(self.wait("done")["requests"], [first["body"], second["body"]])
        self.assertEqual(self.cloud.call_count, 2)

    def test_local_model_failure_is_redacted(self):
        self.local.side_effect = RuntimeError("private error detail")
        self.start()
        state = self.wait("error")
        self.assertNotIn("private error", json.dumps(state))
        self.cloud.assert_not_called()

    def test_cancel_before_send(self):
        self.start()
        pending = self.wait("review")["pending"]
        self.jobs.dispatch("cancel", {"id": self.id})
        self.wait("cancelled")
        with self.assertRaises(ValueError):
            self.jobs.dispatch("approve", {"id": self.id, "token": pending["token"]})
        self.cloud.assert_not_called()

    def test_disclosure_blocked_after_repairs(self):
        leaky = PLAN.replace("range", "range for Nebula42")
        self.local.side_effect = [INSPECT, leaky] + ["GENERIC_SPEC: Nebula42"] * 3
        self.start()
        self.assertIn("blocked", self.wait("error")["message"])
        self.cloud.assert_not_called()

    def test_local_only_has_no_cloud_fallback(self):
        self.local.side_effect = [INSPECT, PLAN, MODULE, DRIVER, REPORT]
        self.start(False)
        self.assertEqual(self.wait("done")["requests"], [])
        self.cloud.assert_not_called()

    def test_no_report_from_failed_synthetic_checks(self):
        self.run_code.side_effect = [(0, "schema")] + [(1, "bad test")] * 3
        self.local.side_effect = [INSPECT, PLAN] + [MODULE] * 3
        self.start(False)
        state = self.wait("error")
        self.assertNotIn("report", state)
        self.assertIn("synthetic tests", state["message"])

    def test_invalid_uploads(self):
        for name in [
            "../.env",
            "/secret.csv",
            "..\\secret.csv",
            "x.py",
            "x.csv\n",
            "x,src=bad.csv",
        ]:
            with self.assertRaises(ValueError):
                files_from({"task": TASK, "files": [{**FILES[0], "name": name}]})
        for files in [[], FILES * 2, [{"name": "x.tsv", "data": "!"}]]:
            with self.assertRaises(ValueError):
                files_from({"task": TASK, "files": files})

    def test_research_route_requires_origin_token_and_job_id(self):
        with server(local_model="test") as app:
            thread = threading.Thread(
                target=app.serve_forever, kwargs={"poll_interval": 0.01}
            )
            thread.start()
            try:
                headers = {
                    "X-Halo-Token": app.config["token"],
                    "Origin": "http://" + app.address,
                }
                for override, expected in [
                    ({"Origin": "null"}, 403),
                    ({"X-Halo-Token": "x"}, 403),
                    ({}, 404),
                ]:
                    conn = http.client.HTTPConnection(app.address, timeout=3)
                    conn.request(
                        "POST", "/research/status", "{}", {**headers, **override}
                    )
                    res = conn.getresponse()
                    self.assertEqual(res.status, expected)
                    res.read()
                    conn.close()
            finally:
                app.shutdown()
                thread.join()


@unittest.skipUnless(
    os.getenv("HALO_TEST_DOCKER") == "1", "build the sandbox image first"
)
class ContainerTests(unittest.TestCase):
    def test_analysis_and_synthetic_checks(self):
        job = Job(8080, "fixture", None, None)
        with patch(
            "halo.live.chat", side_effect=[INSPECT, PLAN, MODULE, DRIVER, REPORT]
        ):
            result = research(job, TASK, {"secret.csv": DATA})
        self.assertEqual(result["output"], "{'a': 6, 'b': 1}")

    def test_runtime_limits(self):
        code = """import os
assert os.getuid() != 0
assert not os.path.exists('/data')
assert 'OPENAI_API_KEY' not in os.environ
assert not open('/proc/net/route').read().splitlines()[1:]
if os.path.exists('/proc/net/ipv6_route'):
    assert all(row.split()[-1]=='lo' for row in open('/proc/net/ipv6_route') if row.strip())
print('ok')"""
        self.assertEqual(execute(code, None, lambda: None), (0, "ok"))
        with self.assertRaises(Stopped):
            execute("import time; time.sleep(20)", None, lambda: None, timeout=1)
