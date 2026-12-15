# From a question to a report

[HALO](../README.md) · [Quick calculations](workspace.md) · [Benchmark](research.md)

Attach data and describe what to investigate in your own words. HALO inspects the files, drafts a generic programming task and runs generated Python in Docker. It returns a report, the printed evidence, the module and the analysis script. You can also ask for a plot.

Use public or synthetic data to start. Generated code, tests and scientific claims can be wrong. Inspect the output and assumptions before using a finding.

## Apple silicon

Install [uv](https://docs.astral.sh/uv/) and start Docker Desktop using its local Linux engine. From the repository root, run

```sh
uv run --no-project --python 3.12 --with mlx-lm==0.32.2 python -m halo --mlx
```

The first launch builds the [Python analysis image](../halo/sandbox/Dockerfile) if missing and loads the public 4-bit Qwen3 4B Instruct model (roughly 2.2 GB for the weights). Keep the terminal open. Use Ctrl+C to stop. You can substitute a trusted local MLX model directory after `--mlx`. Rebuild the image if the Dockerfile changes.

## Linux or Mac with a local model server

Use Python 3.10+, a local Docker engine and a trusted model server implementing `POST /v1/chat/completions` on 127.0.0.1 without authentication. Use a code-capable instruction model with room for the prompt and up to 5,000 output tokens. A 16k or larger context is a sensible starting point. Verify your server runs inference locally. A loopback address could also point to a remote proxy.

```sh
docker build -t halo-analysis:1 halo/sandbox
python3 -m halo --local-model YOUR_MODEL_ID --local-port 8080
```

Replace the ID and port with those of your running model. For Docker Desktop, allow access to the system temporary directory. The agent uses POSIX pipes and local Docker sockets. The browser-only [quick calculations](workspace.md) also work on Windows.

## Try a task

1. Select an example to attach the synthetic greenhouse table and fill the composer. Edit the question or send it as written. For your own files, drag them into the page or select **Attach files**.
2. State the outcome, comparison, and any assumptions you want checked. For example, ask “Fit a linear model of growth using sunlight and water. Report the adjusted sunlight slope and its 95% confidence interval. Plot the relationship.”
3. Allow several minutes for local inference. Stop the job if needed. **Code & output** shows what actually ran. Compare the answer against the measurements, data preparation and methods. For the example, a least-squares model with intercept and both predictors on all 48 rows gives a sunlight coefficient of about 1.265 cm per hour and a conventional 95% interval of 0.963 to 1.568.
4. Download a report as Markdown, the code as text or a generated figure as PNG. The header download includes every completed report in the current conversation. A follow-up runs a new analysis on the same files with an excerpt of the last question and output. Restate important details.

The app accepts up to 12 files totalling 32 MB. Formats include UTF-8 CSV and TSV, JSON, TXT, Parquet, Matrix Market and HDF5 (including H5AD via h5py). The model writes the reader. Unusual layouts may need explicit instructions or preprocessing. The container has 1.5 GB RAM, two CPUs and a 120-second limit per Python invocation. Large benchmark cohorts may exceed these limits.

## Add a cloud coder

Supply `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` in the launcher environment. Add one of the following flag pairs to either launch command, replacing the model variable with an available model ID.

```sh
--cloud openai --model "$OPENAI_MODEL"
--cloud anthropic --model "$ANTHROPIC_MODEL"
```

The agent uses OpenAI Chat Completions or Anthropic Messages. A paid provider can write a generic Python module and synthetic tests. The local model handles file inspection, the private mapping, execution, repairs and report writing. **Models** switches code generation back to the local model. The offline HTML file and the quick calculation picker do not run this agent.

Each proposed cloud request pauses for up to ten minutes. Inspect the entire JSON body. Select **Send once** only if it is appropriate to share. **Stop task** declines. Retries and debug requests each require fresh approval. A task can request up to three coding attempts plus three more after a private debug rewrite. Charges may apply to every approved attempt. A stop cannot recall a request that has already gone out.

## What stays where

- The browser submits the task and attachments to the Python service on this computer. Files are copied to a private temporary directory for the run. The local model can see file names, preview data, errors and results. Only use a trusted machine and model. Do not expose the app as a shared service.
- The [HALO coordinator](../protection/local_coordination/run_local_coordination.py) checks a generated specification for recognised terms and attempts local rewrites. The web adapter samples table headers and text values and checks filenames. The check is incomplete, especially for binary files, short names, common words, numbers and semantic clues. The request can still disclose details. Review it yourself.
- Generated code runs in disposable Docker containers with networking disabled. Synthetic checks receive no task file mounts. Inspection and analysis receive read-only copies of attachments. Errors and measured outputs can inform a local rewrite. Only approved request bodies are passed to the configured provider. The privacy log records approvals, not other traffic or the provider's retention practices.
- Sessions are temporary. The browser keeps an active run ID in session storage for reconnection on reload. Save completed work before refreshing. The server discards a fetched result after the browser acknowledges it, on replacement, or after 15 minutes. A disconnected job may continue. Exiting abruptly can leave temporary files. Copies, downloads, model-server logs and provider records are separate.
- Review the code before running it elsewhere. Synthetic tests catch some execution errors. They cannot establish scientific validity. A generated report can misinterpret or omit evidence.

## Relationship to the benchmark

Both paths use `protection.local_coordination.run_local_coordination.run_claude`, generalisation, disclosure checks, staged code transfer and report synthesis. The [web runtime](../halo/live.py) uses bounded Python calls in Docker and local inference. The [benchmark](research.md) uses OpenHands, Tinker and the Claude Code or Codex CLI. Published scores apply only to the benchmark configuration. The app does not run the independent verifier or leakage scorer, which can expose sensitive context to other services.
