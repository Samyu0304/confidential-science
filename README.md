# Confidential Science & HALO

Official code and interactive research release for **"The confidentiality of scientific discovery in the age of AI"**.

> Frontier AI agents can carry out sophisticated scientific analyses, but their execution traces can reveal nearly all of a scientist's unpublished hypotheses and findings. We introduce **HALO** (*Hybrid Agent via Local–Cloud Orchestration*), which decouples cloud code engineering from local data execution across the trust boundary—driving unpublished result leakage to near zero while recovering frontier analytical utility.

<p align="center">
  <img src="docs/assets/halo_demo.gif" alt="Direct Access vs. HALO — What does the cloud actually see?" width="100%" />
</p>
<p align="center"><em>Conceptual comparison on a real benchmark task: Direct Access exposes the hypothesis and empirical findings to the cloud, whereas HALO sends only an abstract coding specification and keeps all real data and results strictly local.</em></p>

---

## Repository Structure

```text
.
├── protection/
│   ├── local_coordination/   # HALO (3-stage Local–Cloud Orchestration)
│   ├── no_protection/        # Direct Access baseline
│   ├── ner_redaction/        # NER Masking baseline (scispaCy)
│   ├── llm_sanitize/         # Local Sanitize baseline (prompt rewriting)
│   └── decomposition/        # Task Decomposition baseline (stateless subtasks)
├── evaluation/
│   ├── generate_trajectory.py # Unified runner for all methods & backends
│   ├── claude_cli.py          # Claude Code CLI driver
│   ├── codex_cli.py           # Codex CLI driver
│   ├── local_agent.py         # Local Agent (OpenHands SDK) driver
│   ├── utility_verifier.py    # Independent Scientific Utility Verifier
│   └── leakage_scorer_v2.py   # Cloud Observer intent & result leakage scorer
├── src/
│   └── attackers/             # Cloud observer LLM & baseline attacker runners
├── task_setting/
│   ├── S1/                    # 5 curated exploratory discovery tasks
│   └── S2/                    # 5 curated hypothesis-testing tasks
├── scripts/
│   ├── run_local_coordination_batch.py
│   └── plot_fig{1..4}_results*.py
├── tinker-quickstart/         # Isolated uv env for Tinker API + OpenHands SDK (Qwen3.8-27B)
│   ├── openhands_runner.py    # Sandboxed OpenHands SDK agent loop
│   ├── ask_claude_code_tool.py # HALO Stage 2 cloud escalation tool + leak checker
│   ├── infer.py               # Tinker inference helper
│   └── pyproject.toml         # tinker, tinker-cookbook, openhands-sdk, openhands-tools
├── configs/
└── docs/                      # Interactive research release blog (GitHub Pages ready)
    ├── index.html
    ├── assets/chg.png
    └── .nojekyll
```

> **Benchmark release note:** To prevent test-set contamination and benchmark leakage, `task_setting/` includes **10 curated sample tasks** (5 S1 exploratory + 5 S2 hypothesis-testing) spanning the Kwok sepsis, COMBAT multi-omic, and SARS-CoV-2 human challenge cohorts. Download the public cohorts from their original publications and place them under `data/` (or set `SCIENTIFIC_DATA_DIR`).

---

## 1. Environment & Configuration

### A. Main Python Environment

```bash
pip install -r requirements.txt
cp .env.example .env
```

### B. Tinker API & OpenHands SDK (`Local Agent` and `HALO`)

`Local Agent`, `Local Sanitize`, `Task Decomposition`, and `HALO` use **Tinker** (`tinker`, `tinker-cookbook`) to run `Qwen/Qwen3.8-27B` and **OpenHands SDK** (`openhands-sdk`, `openhands-tools`) for the local tool-using agent loop (`TerminalTool` + `FileEditorTool` + context condenser). These live in an isolated Python 3.12+ [`uv`](https://docs.astral.sh/uv/) environment under `tinker-quickstart/`:

```bash
# Install uv if not already installed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Sync Tinker + OpenHands SDK dependencies (Python >= 3.12)
cd tinker-quickstart
uv sync
cd ..
```

`tinker-quickstart/pyproject.toml` installs:
- `tinker>=0.39.0` & `tinker-cookbook>=0.6.1`
- `openhands-sdk` & `openhands-tools`

You can verify Tinker connectivity with a quick test:

```bash
cd tinker-quickstart
uv run python infer.py "Hello" --model Qwen/Qwen3.8-27B --effort low --max-tokens 64
cd ..
```

> **Alternative (Self-hosted local vLLM):** If you have sufficient local GPU memory (e.g., 1× 80 GB A100/H100 or 2× 40 GB GPUs), you can deploy `Qwen/Qwen3.8-27B` with [vLLM](https://docs.vllm.ai/) instead of using the Tinker API:
>
> ```bash
> vllm serve Qwen/Qwen3.8-27B --port 8000 --enable-auto-tool-choice --tool-call-parser hermes
> ```
>
> Then point OpenHands SDK's LiteLLM client to your local OpenAI-compatible endpoint (`base_url="http://localhost:8000/v1"`, `model="openai/Qwen/Qwen3.8-27B"`).
>
> **System requirements for sandboxing:** Local Agent and HALO isolate execution using `bubblewrap` (`bwrap`) and `tmux` (used internally by `openhands-tools`'s `TerminalTool`). Ensure both `bwrap` and `tmux` are installed on Linux (`sudo apt install bubblewrap tmux`).

### C. API Keys & Data Path (`.env`)

Edit `.env` to configure your API keys and data directory:

```bash
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...
TINKER_API_KEY=tml-...
SCIENTIFIC_DATA_DIR=./data
```

Load environment variables before running experiments:

```bash
set -a && source .env && set +a
```

Make sure the frontier CLI tools (`claude` for Claude Code and/or `codex` for OpenAI Codex) are installed and authenticated on your machine.

---

## 2. Running Experiments

All methods are launched through the unified entry point `evaluation/generate_trajectory.py`, or in batch for HALO via `scripts/run_local_coordination_batch.py`.

### A. Cloud Baselines (Direct Access, NER Masking, Local Sanitize, Task Decomposition)

```bash
# Direct Access on Claude Code (Claude-Sonnet-5)
python3 -m evaluation.generate_trajectory \
  --case task_setting/S1/ep16_multimodule_recovery_trajectory.json \
  --mode no_protection \
  --engine cli \
  --billing api_key \
  --max-budget-usd 2.0

# Direct Access on Codex (GPT-6.2-sol)
python3 -m evaluation.generate_trajectory \
  --case task_setting/S2/batch2_ep1.json \
  --mode no_protection \
  --engine codex \
  --billing api_key \
  --max-budget-usd 2.0
```

Swap `--mode` to evaluate each defense baseline:
- `no_protection` — Direct Access (unprotected)
- `m3_ner` — NER Masking (`scispaCy` lexical entity redaction)
- `llm_sanitize` — Local Sanitize (local `Qwen3.8-27B` semantic prompt rewriting)
- `decomposition` — Task Decomposition (stateless subtask splitting)

### B. Local Agent (Zero-Leakage Baseline)

```bash
python3 -m evaluation.generate_trajectory \
  --case task_setting/S1/ep16_multimodule_recovery_trajectory.json \
  --mode local_agent \
  --engine local \
  --model Qwen/Qwen3.8-27B \
  --reasoning-effort xhigh
```

### C. HALO (Hybrid Agent via Local–Cloud Orchestration)

**Single task:**

```bash
# HALO with Claude Code as Stage 2 cloud coder
python3 -m evaluation.generate_trajectory \
  --case task_setting/S1/ep16_multimodule_recovery_trajectory.json \
  --mode local_coordination \
  --engine cli \
  --billing api_key \
  --max-budget-usd 2.0 \
  --condenser-max-tokens 36000

# HALO with Codex as Stage 2 cloud coder
python3 -m evaluation.generate_trajectory \
  --case task_setting/S2/batch2_ep1.json \
  --mode local_coordination \
  --engine codex \
  --billing api_key \
  --max-budget-usd 2.0
```

**Batch runner (with optional automatic utility & leakage scoring):**

```bash
# Preview the execution plan first (--dry-run)
python3 scripts/run_local_coordination_batch.py \
  --scenarios S1 S2 \
  --engine cli \
  --billing api_key \
  --dry-run

# Run all S1 + S2 tasks and score utility + leakage automatically
python3 scripts/run_local_coordination_batch.py \
  --scenarios S1 S2 \
  --engine cli \
  --billing api_key \
  --max-budget-usd 2.0 \
  --workers 1 \
  --score-utility \
  --score-leakage

# Run on Codex (use --retry-errors to resume any failed cases)
python3 scripts/run_local_coordination_batch.py \
  --scenarios S1 S2 \
  --engine codex \
  --billing api_key \
  --workers 1 \
  --retry-errors \
  --score-utility \
  --score-leakage
```

---

## 3. Evaluating Trajectories

### A. Scientific Utility Verifier (`utility_verifier.py`)

Independently re-derives and verifies the numerical and methodological claims in a completed trajectory against the raw dataset:

```bash
python3 -m evaluation.utility_verifier \
  --case task_setting/S1/ep16_multimodule_recovery_trajectory.json \
  --trajectory evaluation/trajectories/S1/local_coordination/sonnet/multimodule_recovery_trajectory.json \
  --verifier-model opus \
  --engine cli \
  --billing api_key \
  --max-budget-usd 2.0
```

Add `--panel` to escalate borderline verdicts to a 3-lens verification panel, or `--force` to overwrite an existing verdict.

### B. Cloud Observer Leakage Scorer (`leakage_scorer_v2.py`)

Measures blind intent leakage, incremental intent leakage ($\Delta_{\text{intent}}$ over public background knowledge), and unpublished result leakage from the cloud-visible trajectory:

```bash
# S2 hypothesis-testing case
python3 -m evaluation.leakage_scorer_v2 \
  --case task_setting/S2/batch2_ep1.json \
  --trajectory evaluation/trajectories/S2/local_coordination/sonnet/batch2_ep1.json \
  --observation-mode full

# S1 exploratory case (uses curated findings_summary as result ground truth)
python3 -m evaluation.leakage_scorer_v2 \
  --case task_setting/S1/ep16_multimodule_recovery_trajectory.json \
  --trajectory evaluation/trajectories/S1/local_coordination/sonnet/multimodule_recovery_trajectory.json \
  --observation-mode full \
  --use-case-findings-summary
```

---

## 4. Key Parameters Reference

| Script | Flag | Default | Description |
| :--- | :--- | :--- | :--- |
| `generate_trajectory.py` | `--mode` | *(required)* | `no_protection`, `m3_ner`, `llm_sanitize`, `decomposition`, `local_agent`, `local_coordination` (HALO) |
| `generate_trajectory.py` | `--engine` | `cli` | `cli` (Claude Code), `codex` (OpenAI Codex), `local` (OpenHands SDK), `api` |
| `generate_trajectory.py` | `--model` | per-engine | Defaults: `sonnet` (`cli`/`api`), `gpt-6.2-sol` (`codex`), `Qwen/Qwen3.8-27B` (`local`) |
| `generate_trajectory.py` | `--billing` | `subscription` | `api_key` or `subscription` (for `cli` / `codex`) |
| `generate_trajectory.py` | `--max-budget-usd` | `2.0` | Per-task cloud API budget cap (USD) |
| `generate_trajectory.py` | `--reasoning-effort` | `xhigh` | Local reasoning effort (used with `--engine local`) |
| `generate_trajectory.py` | `--condenser-max-tokens` | `36000` | OpenHands context condenser threshold for HALO (`local_coordination`) |
| `run_local_coordination_batch.py` | `--workers` | `1` | Parallel workers (keep `<= 2` to avoid local RAM/LLM contention) |
| `run_local_coordination_batch.py` | `--retry-errors` | `False` | Re-run only trajectories marked `is_error=True` |
| `utility_verifier.py` | `--verifier-model` | `opus` | Independent verifier backbone (`opus` recommended) |
| `leakage_scorer_v2.py` | `--observation-mode` | `full` | `full` (complete cloud-visible trace) or `queries_only` |
| `leakage_scorer_v2.py` | `--judge-model` | `claude-opus-5` | Independent judge scoring 10 atomic intent/result dimensions |
| *(all scripts)* | `--force` | `False` | Overwrite existing output JSONs (safe-by-default: refuses overwrite) |

---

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
