# Contributing to HALO

Use public or synthetic fixtures. Never include real participant data, private prompts, API keys or unredacted logs in a contribution.

## Development

Run `python3 -m halo` from the repository root. The workspace has no frontend build step. The optional integrations are described in the [workspace guide](guides/workspace.md).

- [Web agent](halo/live.py) connects the [coordinator](protection/local_coordination/run_local_coordination.py) to [job control](halo/jobs.py), [Docker](halo/runner.py) and the [research UI](halo/web/research.js). See the [agent guide](guides/agent.md).
- [Analysis engine](halo/web/analysis.js) handles parsing, statistics and program validation.
- [Browser client](halo/web/app.js) owns conversation state, charts and export.
- [Launcher](halo/__main__.py), [planner](halo/planner.py) and [provider bridge](halo/bridge.py) handle the local server and optional models.
- [Research setup](guides/research.md) covers the separate evaluation pipeline.

## Before opening a pull request

Run the following with Python 3.10+ and Node 22.12+ from the repository root. Tests use synthetic inputs and mocked providers. They require no credentials.

```sh
python3 -m unittest discover -s tests
node --test tests/analysis.test.mjs
```

For real container checks, build the image and run the suite with the integration flag.

```sh
docker build -t halo-analysis:1 halo/sandbox
HALO_TEST_DOCKER=1 python3 -m unittest discover -s tests
```

After changing browser files, rebuild the offline download and check the example in both editions.

```sh
python3 -c "from halo.offline import build; from pathlib import Path; Path('downloads/HALO.html').write_text(build(), encoding='utf-8')"
```

For a new analysis, include reference calculations, missing values, invalid inputs and at least one failure case. Explain any change to what data leaves the browser. For interface changes, show the desktop and mobile layouts. For suspected privacy issues, contact the maintainers privately at junchi.yu@eng.ox.ac.uk before sharing details publicly.
