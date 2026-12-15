<p align="center">
  <img src="halo/web/mark.svg" alt="" width="68">
</p>

<h1 align="center">HALO</h1>

<p align="center">
  <strong>Get help writing an analysis without giving the cloud your data.</strong><br>
  Ask questions about a CSV, inspect the calculation and review every cloud request.
</p>

<p align="center">
  <a href="downloads/HALO.html">Offline app</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="guides/workspace.md">Model setup</a> ·
  <a href="guides/research.md">Research benchmark</a> ·
  <a href="#citation">Citation</a>
</p>

![A real HALO session showing a scatterplot and Pearson correlation calculated from the included synthetic greenhouse data](guides/workspace.png)

## Quick start

**Open the offline app.** Select [HALO.html](downloads/HALO.html), click **Download raw file** on GitHub, then open the downloaded file in a modern browser. It works without a server, account, API key or package installation.

**Or run from source** with Python 3.10 or later. From the root of the repository, run one command.

```sh
python3 -m halo
```

On Windows use `py -m halo`. The launcher opens a browser on your computer. Only the optional model integrations need extra setup.

[View the phone layout](guides/mobile.png)

### Your first minute

1. Start with the synthetic greenhouse example. Ask `Predict growth from sunlight` to fit a line, then try `Summarise growth`.
2. Choose **Add dataset** for a CSV or TSV. Select **Analysis** to pick the method and columns, or ask a supported question using your column names.
3. Open **Method & code** to check the calculation. Use **Privacy log** to inspect cloud requests. Export a chart or the conversation before you reload.

The workspace supports Pearson and Spearman correlations, simple linear regression, paired changes and descriptive statistics. The built-in parser recognises common requests for these five methods. Unrecognised questions open the method picker. [Examples, file limits and troubleshooting →](guides/workspace.md)

## What does the cloud see?

In the default mode, nothing leaves the browser for analysis. You can also ask a cloud model to write a generic numerical program. Here’s what happens when you ask whether sunlight and plant growth are correlated.

| Stage | What happens | Where |
| --- | --- | --- |
| Plan | Select the sunlight and growth columns. Choose Pearson correlation. | Your device |
| Write the formula | Generate a correlation program for two unnamed arrays. | Built in, or a provider you approve |
| Run and check | Verify the program, compute the coefficient and draw the chart. | Your browser |

The optional cloud request uses a fixed template for each method. You review the full request body before sending. The provider can learn the method, along with account and network metadata. HALO checks the returned arithmetic on synthetic inputs and compares the result with a built-in calculation. It never runs provider-supplied Python, JavaScript or shell commands.

[Set up a local GGUF model or an optional OpenAI or Anthropic provider →](guides/workspace.md#optional-models)

> [!IMPORTANT]
> This is a research release. Use synthetic or public data until you have reviewed the [privacy boundaries](guides/workspace.md#privacy-boundaries) for your setting. The workspace keeps its session in memory. Exported files and clipboard copies can contain private information.

## The research

HALO stands for *Hybrid Agent via Local–Cloud Orchestration*. This repository accompanies **The confidentiality of scientific discovery in the age of AI**.

The browser app implements a constrained version of this design for tabular analysis. The paper evaluates a separate agent harness that can inspect files, delegate code generation and execute multi-step research tasks. Its scores do not measure the browser app.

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
  author  = {Yu, Junchi and Hong, Guanzhe and Wu, Sean and Chen, Yupeng and Chen, Yongqiang and Lin, Kevin Qinghong and Zhou, Hongjian and Qu, Sisi and Zhang, Ping and Knight, Julian and Torr, Philip},
  year    = {2026},
  note    = {Research Release}
}
```

## License

This repository (code, curated benchmark tasks, and research release materials) is licensed under the **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)** license — see [LICENSE](LICENSE) for details. Non-commercial academic and research use is permitted with attribution; commercial use requires prior written permission from the authors (`junchi.yu@eng.ox.ac.uk`).
