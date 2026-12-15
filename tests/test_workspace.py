import http.client
import json
import os
import threading
import unittest
from unittest.mock import Mock, patch

from halo.__main__ import server
from halo.bridge import generate, payload
from halo.planner import Planner


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.app = server(provider="openai", model="fixture")
        worker = threading.Thread(
            target=self.app.serve_forever, kwargs={"poll_interval": 0.01}
        )
        worker.start()
        self.addCleanup(self.app.server_close)
        self.addCleanup(worker.join)
        self.addCleanup(self.app.shutdown)
        self.headers = {
            "Origin": "http://" + self.app.address,
            "X-Halo-Token": self.app.config["token"],
        }

    def call(self, path, data=None, **headers):
        client = http.client.HTTPConnection(self.app.address, timeout=3)
        client.request(
            "GET" if data is None else "POST", path, data, {**self.headers, **headers}
        )
        result = client.getresponse()
        body = result.read()
        client.close()
        return result.status, body

    def test_static_and_origin(self):
        self.assertIn(b"HALO", self.call("/")[1])
        self.assertEqual(self.call("/.env")[0], 404)
        self.assertEqual(self.call("/config", Host="other")[0], 403)
        self.assertEqual(self.call("/program/summary", "", Origin="null")[0], 403)
        self.assertEqual(
            self.call("/program/summary", "", **{"X-Halo-Token": ""})[0], 403
        )

    @patch("halo.__main__.generate")
    def test_only_approved_operations(self, mock):
        mock.return_value = {"mean": ["mean", "x"]}
        for path, body in [
            ("/program/summary", "private"),
            ("/program/private", ""),
            ("/program/summary?file=x", ""),
        ]:
            self.assertEqual(self.call(path, body)[0], 400)
        mock.assert_not_called()
        self.assertEqual(self.call("/program/summary", "")[0], 200)
        mock.assert_called_once_with("openai", "fixture", "summary")
        self.app.config["provider"] = None
        self.assertEqual(self.call("/program/summary", "")[0], 403)

    @patch("halo.__main__.generate", side_effect=RuntimeError("PRIVATE"))
    def test_errors_are_redacted(self, mock):
        self.assertEqual(self.call("/program/change", ""), (502, b"{}"))

    @patch.dict(os.environ, OPENAI_API_KEY="secret", ANTHROPIC_API_KEY="secret")
    @patch("halo.bridge.http.client.HTTPSConnection")
    def test_cloud_preview_equals_sent_body(self, client):
        for provider, fixture in [
            ("openai", {"choices": [{"message": {"content": '{"r":["mean","x"]}'}}]}),
            (
                "anthropic",
                {"content": [{"type": "text", "text": '{"r":["mean","x"]}'}]},
            ),
        ]:
            response = client.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = json.dumps(fixture).encode()
            self.assertEqual(
                generate(provider, "fixture", "pearson"), {"r": ["mean", "x"]}
            )
            actual = client.return_value.request.call_args.args[2]
            self.assertEqual(
                json.loads(actual), payload(provider, "fixture", "pearson")
            )
            self.assertNotIn("secret", actual)

    @patch("halo.__main__.generate")
    def test_local_planner_is_separate(self, cloud):
        model = Mock()
        self.app.planner = Planner(model)
        for selection in [
            {"method": "pearson", "x": 0, "y": 1},
            {"method": "summary", "x": 100},
            {"method": "invalid"},
            {"method": "change", "x": 0, "y": 0},
        ]:
            model.create_chat_completion.return_value = {
                "choices": [{"message": {"content": json.dumps(selection)}}]
            }
            _, data = self.call(
                "/suggest", json.dumps({"columns": ["A", "B"], "question": "Compare"})
            )
            self.assertEqual(
                json.loads(data), selection if selection["method"] == "pearson" else {}
            )
        cloud.assert_not_called()


class DistributionTests(unittest.TestCase):
    def test_offline_download_is_current(self):
        from pathlib import Path
        from halo.offline import build

        root = Path(__file__).resolve().parents[1]
        html = build()
        self.assertIn("connect-src 'none'", html)
        self.assertIn("window.HALO_SAMPLE=", html)
        self.assertNotIn('src="/', html)
        self.assertEqual(html, (root / "downloads/HALO.html").read_text(encoding="utf-8"))
