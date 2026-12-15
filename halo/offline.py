"""Bundle the workspace into a self-contained, offline HTML file."""

import base64
import json
from pathlib import Path

from .__main__ import ROOT


def build():
    def read(name):
        return (ROOT / name).read_text(encoding="utf-8")

    icon = (
        "data:image/svg+xml;base64,"
        + base64.b64encode((ROOT / "mark.svg").read_bytes()).decode()
    )
    page = read("index.html")
    # This standalone build deliberately contains no server configuration or keys.
    policy = (
        "default-src 'none'; connect-src 'none'; img-src data:; "
        "script-src 'unsafe-inline'; style-src 'unsafe-inline'; form-action 'none'; base-uri 'none'"
    )
    page = page.replace(
        "<head>",
        f'<head><meta http-equiv="Content-Security-Policy" content="{policy}">',
    )
    page = page.replace(
        '<link rel="stylesheet" href="/style.css" />',
        "<style>" + read("style.css") + "</style>",
    )
    engine = (
        read("analysis.js")
        .replace("export function ", "function ")
        .replace("export const ", "const ")
    )
    client = read("app.js").split('from "./analysis.js";', 1)[1]
    sample = json.dumps(read("light.csv")).replace("<", r"\u003c")
    script = f'<script type="module">window.HALO_SAMPLE={sample};\n{engine}\n{client}</script>'
    page = page.replace('<script type="module" src="/app.js"></script>', script)
    return page.replace("/mark.svg", icon)


if __name__ == "__main__":
    dest = Path("HALO.html")
    with dest.open("x", encoding="utf-8") as f:
        f.write(build())
    print(f"Open {dest.resolve()} in a browser.")
