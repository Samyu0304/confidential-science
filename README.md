<p align="center">
  <img src="halo/web/mark.svg" alt="" width="68">
</p>

<h1 align="center">HALO</h1>

<p align="center">
  <strong>Ask a research question. Get a report you can check.</strong><br>
  HALO writes and tests Python, runs it locally, and shows you the code and results.
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="guides/agent.md">Research agent</a> ·
  <a href="downloads/HALO.html">Offline calculator</a> ·
  <a href="guides/research.md">Benchmark</a> ·
  <a href="#citation">Citation</a>
</p>

![HALO research workspace with open-ended tasks on a synthetic greenhouse dataset](guides/agent.png)

## Quick start

### Run the research agent

On Apple silicon, start Docker Desktop and run this command from the repository root with [uv](https://docs.astral.sh/uv/) installed.

```sh
uv run --no-project --python 3.12 --with mlx-lm==0.32.2 python -m halo --mlx
```

The first launch builds a Python image and downloads a local Qwen model. The browser opens on your machine. No cloud account is required for this configuration.

On Linux or Mac with an existing local model server, replace the model ID and port below.

```sh
docker build -t halo-analysis:1 halo/sandbox
python3 -m halo --local-model YOUR_MODEL_ID --local-port 8080
```

Select a greenhouse example or attach your own files. Try asking

> Does sunlight predict growth after accounting for water? Give the adjusted slope, its 95% confidence interval and a plot.

Follow progress in the conversation. Open **Code & output** to inspect the evidence. Ask a follow-up or download the report and figure. Allow several minutes for local inference.

[Setup, optional OpenAI or Anthropic coding, supported data and limits →](guides/agent.md)

### Try quick calculations without installation

Download [HALO.html](downloads/HALO.html) using **Download raw file** and open it in a browser. It supports five built-in calculations on CSV and TSV files. You can also run this edition with `python3 -m halo`. [Read the quick calculation guide](guides/workspace.md).

## What does the cloud see?

The research agent can run with just a local model. When you enable cloud coding, HALO separates the computational problem from its application to your data.

| Stage | What happens | Where |
| --- | --- | --- |
| Inspect | Examine the files and map the research question to a generic programming task. | Local model |
| Write and test | Generate a reusable Python module and test it on synthetic inputs. | Local or approved cloud model, tests in Docker |
| Analyse and report | Apply the module to your files, check output and write the report. | Local model and Docker |

You review each proposed cloud request, including retries. A generic coding request may still reveal the study design or contain sensitive terms. Review it carefully. No automated filter guarantees confidentiality.

> [!IMPORTANT]
> Use public or synthetic data while evaluating this research software. Generated code and reports can be wrong. The local model can see private context and outputs. Review [how the agent handles your files](guides/agent.md#what-stays-where) before use.

## The research

HALO stands for *Hybrid Agent via Local–Cloud Orchestration*. This repository accompanies **The confidentiality of scientific discovery in the age of AI**.

The web agent runs the same three-stage HALO coordinator with desktop model and execution adapters. The scores below measure the paper’s OpenHands, Tinker and CLI configuration. We have not benchmarked the desktop adapters on those tasks.

| Mean score across 55 tasks | Direct access | HALO |
| --- | ---: | ---: |
| Result leakage · Claude Code | 94.3 | 0.73 |
| Result leakage · Codex | 92.4 | 0.55 |
| Analysis quality · Claude Code | 81.8 | 72.4 |
| Analysis quality · Codex | 96.7 | 64.0 |

Scores range from 0 to 100. Lower leakage and higher quality are better. The release includes [10 curated tasks](task_setting/), with the original datasets obtained separately.

[Read the research release](https://samyu0304.github.io/confidential-science/) · [Run the benchmark](guides/research.md) · [View the workflow animation](docs/assets/halo_demo.gif)

The benchmark defaults to hosted Tinker for the planning role and can share sensitive context with outside services. Review the [research setup](guides/research.md) before running it.

## Contributing

Improvements to analysis methods, privacy controls, accessibility and reproducibility are welcome. Start with the [contributor guide](CONTRIBUTING.md). Please use synthetic data in issues, tests and screenshots.

## Citation

```bibtex
@article{yu2026scientific,
  title   = {The confidentiality of scientific discovery in the age of AI},
  author  = {Yu, Junchi and Hong, Guanzhe and Wu, Sean and Chen, Yupeng and Chen, Yongqiang and Lin, Kevin Qinghong and Zhou, Hongjian and Qu, Sisi and Zhang, Ping and Zou, James and Knight, Julian C. and Torr, Philip},
  year    = {2026},
  note    = {Research Release}
}
```

## License

This repository (code, curated benchmark tasks, and research release materials) is licensed under the **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)** license — see [LICENSE](LICENSE) for details. Non-commercial academic and research use is permitted with attribution; commercial use requires prior written permission from the authors (`junchi.yu@eng.ox.ac.uk`).
