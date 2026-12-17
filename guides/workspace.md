# Quick calculations

[← Overview](../README.md) · [Research benchmark](research.md)

This guide covers the built-in calculations. For open-ended tasks and generated Python, see the [research agent guide](agent.md).

## Start locally

Open the downloaded [offline file](../downloads/HALO.html) directly in your browser, or run `python3 -m halo` from the repository root. The Python launcher serves the app at a random port on 127.0.0.1 and opens your default browser. Stop it with Ctrl+C. Use `python3 -m halo --no-browser --port 8791` to select a port and open the printed address yourself.

The server uses only the Python standard library. You do not need the research dependencies in `requirements.txt`. For the offline edition, use **Download raw file**, not the GitHub file viewer or the single source file under `halo/web/`.

## Try your data

Use a UTF-8 CSV or TSV with a header row, unique column names and one observation per row. Up to 5 MB, 50,000 rows, 150 columns and one million cells are supported. At least two usable values or pairs are required. Numeric fields use decimal points. Blank and nonnumeric values in the selected columns are omitted together for each calculation. Check the excluded count and column order before interpreting a result.

Try these questions with the [included synthetic data](../halo/web/light.csv).

| Question | Calculation |
| --- | --- |
| Correlate sunlight and growth | Pearson's linear correlation |
| Try Spearman | Rank correlation for the last pair, using average ranks for ties |
| Predict growth from sunlight | Ordinary least squares with sunlight as x and growth as y |
| Summarise water | Mean, median, minimum, maximum and sample standard deviation |

For a paired change, use a file with two measurements of the same quantity per row. Ask `Paired change from before to after`. HALO subtracts the first column from the second within each row. The app cannot tell whether two columns have compatible units or whether subjects are correctly matched.

```csv
before,after
4,5
6,9
8,10
```

For this example the average change is 2 and the sample standard deviation is 1. Pearson correlation includes a locally computed two-sided p-value for at least three complete pairs. The null assumes independent observations from a bivariate normal population with zero correlation. No other significance tests, causal inference, adjustment for missingness or multiple-comparison correction are performed. Scatterplots display up to 1,000 evenly sampled points. Calculations use all complete rows.

## Optional models

The two integrations are independent. Use either, both, or neither. Both require the Python launcher. The browser-only download cannot contact models.

### Local planning

The default parser recognises keywords and column names. To interpret questions with a local language model, supply a trusted GGUF instruction model with a supported chat template and install [llama-cpp-python](https://llama-cpp-python.readthedocs.io/) in a dedicated environment.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install llama-cpp-python
python -m halo --planner /path/to/local-instruct-model.gguf
```

When prompted, approve sending the question and numeric headers to the process on your own computer. The model proposes a method and column indices. Check them in the picker. Use **Analysis** for manual selection if the model is unavailable or the request is ambiguous. The local model uses a 4,096-token context. Long column names or many columns can exceed it. Model runtime and memory requirements depend on your file.

### Reviewed cloud programs

Set either `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` in the launch environment using your usual secret manager. The server does not read dotenv files. Replace the example model variable below with a supported model ID available on your account. Use an OpenAI Chat Completions model with JSON object output or an Anthropic Messages model. These are API integrations independent of any Claude Code or Codex CLI subscriptions.

```sh
python3 -m halo --cloud openai --model "$OPENAI_MODEL"
# Or, with an Anthropic key
python3 -m halo --cloud anthropic --model "$ANTHROPIC_MODEL"
```

1. Open **Personal workspace** and choose the provider. The app always starts in local mode.
2. Run a supported analysis. Check the local column binding and the outgoing JSON. Select **Send once** to approve a potentially billable request, **Run locally instead** to skip it or close to cancel.
3. Review **Method & code** and **Privacy log**. If a response fails validation, HALO offers local execution. It does not retry automatically.

The server maps a method identifier to a fixed request in [bridge.py](../halo/bridge.py). The returned program can use a small vocabulary of arithmetic and statistical operations. For example, the program below computes the average paired change and its sample standard deviation.

```json
{"mean":["mean",["sub","y","x"]],"sd":["sd",["sub","y","x"]]}
```

The [interpreter](../halo/web/analysis.js) limits expression depth and size, validates output keys and checks results against built-in formulas on two synthetic cases and on the selected data. A successful check shows agreement within numerical tolerance. It does not prove that the method suits your question. The built-in methods already cover every supported operation. The cloud integration demonstrates controlled code delegation.

## Privacy boundaries

- The offline file embeds all assets and blocks network connections. The launcher binds only to IPv4 loopback and serves a fixed list of app files. Do not expose the local service through a public tunnel or deploy it as a shared server.
- Dataset rows stay in browser memory. An optional local planner can receive questions and headers, which may themselves contain private information. Only load models you trust. Stop the server to release the planner process.
- Provider keys stay in the Python process. An approved request includes the model ID, generic method instructions and API options. A provider may infer research intent from the method, request timing, network address or account. Review the provider’s retention settings and your organisation’s policies.
- The log reports app-initiated cloud attempts for this session. Browser extensions, OS services, hosted research tools, clipboard sync and exported files are outside this boundary. A shared computer or compromised browser is not a trusted environment.
- Reloading clears the app session. Use the title menu to delete a conversation or **Personal workspace → Clear workspace** to remove all conversations, datasets and log entries. Save reports before closing.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Browser does not open | Use the URL printed by the launcher, including the port. Keep the terminal open. |
| Incorrect column or method | Choose **Adjust** and explicitly set the variables. Follow-up calculations use the previous pair. |
| Undefined correlation | Check for constant columns, extreme numeric scales or too few complete pairs. |
| Cloud option missing | Run the Python launcher with both flags and an environment key. The standalone edition is offline. |
| Cloud request failed | Check account access, model compatibility and quotas. Try the built-in method. |
