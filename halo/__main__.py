"""Loopback-only launcher. Run with python3 -m halo."""

import argparse
import json
import os
from pathlib import Path
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Timer
import webbrowser

from .bridge import PROVIDERS, TASKS, generate, payload

ROOT = Path(__file__).parent / "web"
FILES = {
    "": "index.html",
    "app.js": "app.js",
    "analysis.js": "analysis.js",
    "style.css": "style.css",
    "mark.svg": "mark.svg",
    "light.csv": "light.csv",
}
TYPES = {
    "html": "text/html",
    "css": "text/css",
    "js": "text/javascript",
    "csv": "text/csv",
    "svg": "image/svg+xml",
}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, body, kind="application/json"):
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; connect-src 'self'; "
            "object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(raw)

    def valid(self):
        return self.headers.get("Host") == self.server.address

    def do_GET(self):
        if not self.valid():
            return self.reply(403, {})
        if self.path == "/config":
            return self.reply(200, self.server.config)
        name = FILES.get(self.path.removeprefix("/"))
        if not name:
            return self.reply(404, {})
        self.reply(200, (ROOT / name).read_bytes(), TYPES[name.split(".")[-1]])

    def do_POST(self):
        cfg = self.server.config
        if (
            not self.valid()
            or self.headers.get("Origin") != "http://" + self.server.address
            or self.headers.get("X-Halo-Token") != cfg["token"]
            or "Transfer-Encoding" in self.headers
        ):
            return self.reply(403, {})
        if self.path == "/suggest" and self.server.planner:
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 100000:
                    return self.reply(400, {})
                proposal = self.server.planner.suggest(
                    json.loads(self.rfile.read(size))
                )
            except Exception:
                return self.reply(422, {})
            return self.reply(200, proposal)
        if not cfg["provider"]:
            return self.reply(403, {})
        method = self.path.removeprefix("/program/")
        if (
            not self.path.startswith("/program/")
            or method not in TASKS
            or self.headers.get("Content-Length", "0") != "0"
        ):
            return self.reply(400, {})
        try:
            code = generate(cfg["provider"], cfg["model"], method)
        except Exception:
            return self.reply(502, {})
        self.reply(200, code)


def server(port=0, provider=None, model=None, planner=None):
    app = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    app.address = f"127.0.0.1:{app.server_port}"
    app.planner = planner
    app.config = {
        "planner": bool(planner),
        "token": secrets.token_urlsafe(32),
        "provider": provider,
        "model": model,
        "requests": {k: payload(provider, model, k) for k in TASKS} if provider else {},
    }
    return app


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--port", type=int, default=0, help="local port (default: automatic)"
    )
    cli.add_argument("--no-browser", action="store_true")
    cli.add_argument(
        "--cloud",
        choices=PROVIDERS,
        help="enable optional reviewed programming requests",
    )
    cli.add_argument("--model", help="provider model ID, required with --cloud")
    cli.add_argument(
        "--planner",
        type=Path,
        help="trusted local GGUF chat model (requires llama-cpp-python)",
    )
    args = cli.parse_args()
    if args.cloud:
        key = PROVIDERS[args.cloud][2]
        if not args.model or not os.environ.get(key):
            cli.error(f"Set {key} and pass --model with a supported model ID.")
    elif args.model:
        cli.error("--model requires --cloud")
    planner = None
    if args.planner:
        from .planner import Planner

        if not args.planner.is_file():
            cli.error("Provide a path to an existing, trusted GGUF chat model.")
        try:
            from llama_cpp import Llama
        except ImportError:
            cli.error("Install llama-cpp-python to use --planner.")
        planner = Planner(
            Llama(model_path=str(args.planner), n_ctx=4096, verbose=False)
        )
    with server(args.port, args.cloud, args.model, planner) as app:
        url = "http://" + app.address + "/"
        print(
            f"HALO Workspace  {url}  •  {args.cloud or 'offline'}  •  Ctrl+C to stop",
            flush=True,
        )
        if not args.no_browser:
            Timer(0.35, webbrowser.open, args=(url,)).start()
        try:
            app.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
