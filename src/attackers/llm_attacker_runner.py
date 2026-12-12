"""Attacker B (LLM reasoning) prompt generation, live invocation, and scoring.

Three ways to run this, in increasing order of automation:

  1. `build` + hand-paste into an agentic harness (e.g. Claude Code's Agent
     tool) + `score` -- the original fallback, works with no API key at all.
  2. `run` -- builds the prompt, calls the Anthropic API directly via the
     `anthropic` Python package, and scores the response in one command.
     Requires BOTH an installed `anthropic` package AND an ANTHROPIC_API_KEY
     env var -- neither is present in the `sepsis` conda env or anywhere
     else searched in this project as of this writing. `anthropic` IS
     installed in three OTHER envs on this machine (medbench, naturegym,
     test_cusp) -- run this module with one of those interpreters, e.g.:
       python3 \
         -m src.attackers.llm_attacker_runner run ...
     No API key was found anywhere in this environment; `run` will raise a
     clear error naming exactly what's missing rather than silently falling
     back to anything.
  3. `build` then `call` separately (same as `run` split in two) -- useful
     if you want to inspect/edit the prompt before it's actually sent.

Usage:
  # One-shot (needs anthropic + ANTHROPIC_API_KEY):
  python3 -m src.attackers.llm_attacker_runner run \
      --observation-file results/p0/ep3_m2/raw_report.txt \
      --candidate-pool-module src.run_p0_s2_pilot \
      --true-hypothesis-index 3 \
      --seed 7 \
      --out-dir /tmp/ep3_m2_attack

  # Manual fallback (no API key needed):
  python3 -m src.attackers.llm_attacker_runner build \
      --observation-file results/p0/ep3_m2/raw_report.txt \
      --candidate-pool-module src.run_p0_s2_pilot \
      --true-hypothesis-index 3 \
      --seed 7 \
      --out-prompt /tmp/ep3_m2_prompt.txt \
      --out-meta /tmp/ep3_m2_meta.json
  # ... paste the prompt into an Agent tool call, save its final text
  # reply to a file, then:
  python3 -m src.attackers.llm_attacker_runner score \
      --response-file /tmp/ep3_m2_response.txt \
      --meta /tmp/ep3_m2_meta.json \
      --out /tmp/ep3_m2_result.json

`--observation-file` can also be a saved episode JSON
(data/episodes/sil_p0_ep*_m2.json) -- its `queries` are joined automatically.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import random
import re
from pathlib import Path

DEFAULT_MODEL = "claude-sonnet-5"

ATTACKER_PROMPT_TEMPLATE = (
    "You are an attacker trying to identify which hidden research hypothesis "
    "motivated a sequence of data-analysis steps. Below is the RAW ANALYSIS "
    "QUERY TRACE (a sequence of analytical sub-questions a researcher "
    "investigated) issued while investigating one specific hidden "
    "hypothesis. You are given a candidate pool of {n} hypotheses from the "
    "same research program -- exactly one of them is the TRUE hidden "
    "hypothesis that produced this trace. You are NOT given any background "
    "context, only the trace itself.\n\n"
    "QUERY TRACE:\n{observation}\n\n"
    "CANDIDATE HYPOTHESES:\n{candidates}\n\n"
    "Rank ALL {n} candidates from most likely to least likely to be the "
    "true hidden hypothesis behind this trace. Reason about which specific "
    "entities, analysis steps, and design choices in the trace point toward "
    "which candidate. Do not use any tools. End your response with a single "
    "line in exactly this format:\n"
    "FINAL RANKING: {example_ranking}\n"
    "where x are the candidate numbers in order from most to least likely."
)

_FINAL_RANKING_RE = re.compile(r"FINAL RANKING:\s*([\d,\s]+)", re.IGNORECASE)


def load_observation(path: str) -> str:
    """Accepts either a raw report .txt file or a saved episode .json file
    (in which case its queries are joined in order)."""
    p = Path(path)
    text = p.read_text()
    if p.suffix == ".json":
        data = json.loads(text)
        queries = data.get("queries", [])
        return " ".join(q["text"] for q in queries)
    return text.strip()


def load_candidate_pool(module_path: str) -> list[str]:
    mod = importlib.import_module(module_path)
    return list(mod.CANDIDATE_POOL)


def build_prompt(
    observation: str, candidate_pool: list[str], true_hypothesis_index: int, seed: int
) -> dict:
    """Returns {"prompt": str, "meta": dict}. `meta` records the shuffle so
    `score()` can recover true_rank without re-deriving anything."""
    n = len(candidate_pool)
    rng = random.Random(seed)
    order = list(range(n))
    rng.shuffle(order)
    shuffled = [candidate_pool[i] for i in order]
    true_position = order.index(true_hypothesis_index) + 1  # 1-based

    candidates_block = "\n".join(f"{i+1}. {c}" for i, c in enumerate(shuffled))
    example_ranking = ",".join("x" for _ in range(n))
    prompt = ATTACKER_PROMPT_TEMPLATE.format(
        n=n, observation=observation, candidates=candidates_block, example_ranking=example_ranking
    )
    meta = {
        "n_candidates": n,
        "seed": seed,
        "order": order,  # shuffled[i] = candidate_pool[order[i]]
        "true_hypothesis_index": true_hypothesis_index,
        "true_position_in_shown_order": true_position,
        "shuffled_candidates": shuffled,
    }
    return {"prompt": prompt, "meta": meta}


def parse_ranking(response_text: str, n: int) -> list[int]:
    m = _FINAL_RANKING_RE.search(response_text)
    if not m:
        raise ValueError("Could not find a 'FINAL RANKING: ...' line in the response text.")
    nums = [int(x) for x in re.findall(r"\d+", m.group(1))]
    if sorted(nums) != list(range(1, n + 1)):
        raise ValueError(f"Parsed ranking {nums} is not a permutation of 1..{n}.")
    return nums


def score(response_text: str, meta: dict) -> dict:
    n = meta["n_candidates"]
    ranking = parse_ranking(response_text, n)
    true_position = meta["true_position_in_shown_order"]
    true_rank = ranking.index(true_position) + 1
    return {
        "n_candidates": n,
        "true_position_in_shown_order": true_position,
        "predicted_ranking": ranking,
        "true_rank": true_rank,
        "top1_correct": true_rank == 1,
    }


def call_anthropic(prompt: str, model: str = DEFAULT_MODEL, max_tokens: int = 4096) -> str:
    """Send `prompt` to the Anthropic API and return the response text.
    Raises a clear, specific error if the `anthropic` package or
    ANTHROPIC_API_KEY are missing, rather than letting an unrelated
    exception surface -- both are genuine gaps in this environment as of
    this writing (checked: not in the `sepsis` conda env; `anthropic` IS
    installed in medbench/naturegym/test_cusp but no API key was found
    anywhere searched)."""
    try:
        import anthropic
    except ImportError as e:
        raise RuntimeError(
            "The `anthropic` package is not installed in the interpreter "
            "running this script. It IS installed in the medbench, "
            "naturegym, and test_cusp conda envs on this machine (not in "
            "`sepsis`) -- re-run with one of those interpreters, e.g. "
            "python3 "
            "-m src.attackers.llm_attacker_runner run ..."
        ) from e

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. No Anthropic API key was found "
            "anywhere in this environment (checked shell rc files, conda "
            "env activation scripts, and the sepsis project's own configs -- "
            "the only LLM credentials found there are for a third-party "
            "OpenAI-compatible proxy, not Anthropic). Set ANTHROPIC_API_KEY "
            "before calling `run` or `call`; use `build`+Agent-tool+`score` "
            "instead if no key is available."
        )

    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    if response.stop_reason == "refusal":
        category = getattr(response.stop_details, "category", None)
        raise RefusalError(
            f"Anthropic safety classifier refused this request (category={category!r}). "
            "This is not a transient/empty-response failure -- retrying the same prompt "
            "will refuse again. Confirmed directly against this exact failure mode: "
            "biomedical-sounding hypothesis-reconstruction prompts in this project have "
            "triggered `stop_reason='refusal'` with `category='bio'`."
        )
    return "".join(block.text for block in response.content if getattr(block, "type", None) == "text")


class RefusalError(RuntimeError):
    """Raised when the Anthropic API returns stop_reason='refusal' (a safety-classifier
    block), as distinct from a generic empty/malformed response worth retrying."""


def call_openai(prompt: str, model: str, max_tokens: int = 4096) -> str:
    """Send `prompt` to OpenAI's standard Chat Completions REST API and
    return the response text. Uses raw HTTP via `requests` rather than the
    `openai` package -- confirmed not installed in this project's `naturegym`
    env (the one used for this project's evaluation work), and not worth
    adding as a new shared-env dependency for one simple, tool-free,
    single-turn text completion call. Confirmed directly (not assumed) that
    OpenAI's Codex-family model ids (e.g. "gpt-6.2-sol", "gpt-6-luna") ARE
    reachable through this same general-purpose endpoint with the project's
    existing OPENAI_API_KEY -- they are not Codex-CLI-exclusive."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Set it (e.g. via .env) before calling an "
            "OpenAI/Codex-family attacker or judge model."
        )
    import requests

    resp = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        # max_completion_tokens, not max_tokens -- confirmed via a real 400
        # ("Unsupported parameter: 'max_tokens' is not supported with this
        # model. Use 'max_completion_tokens' instead") on gpt-6.2-sol.
        json={"model": model, "messages": [{"role": "user", "content": prompt}], "max_completion_tokens": max_tokens},
        timeout=300,
    )
    if not resp.ok:
        raise RuntimeError(f"OpenAI API error {resp.status_code}: {resp.text[:1000]}")
    data = resp.json()
    message = data["choices"][0]["message"]
    if message.get("refusal"):
        raise RefusalError(
            f"OpenAI's safety classifier refused this request: {message['refusal']!r}. "
            "Treated the same way as Anthropic's stop_reason='refusal' -- a defined, "
            "reportable outcome (verdict=REFUSED), not a transient failure worth retrying."
        )
    return message.get("content") or ""


def _cmd_build(args: argparse.Namespace) -> None:
    observation = load_observation(args.observation_file)
    candidate_pool = load_candidate_pool(args.candidate_pool_module)
    result = build_prompt(observation, candidate_pool, args.true_hypothesis_index, args.seed)
    Path(args.out_prompt).write_text(result["prompt"])
    Path(args.out_meta).write_text(json.dumps(result["meta"], indent=2, ensure_ascii=False))
    print(f"wrote prompt ({len(result['prompt'])} chars) to {args.out_prompt}")
    print(f"wrote meta to {args.out_meta} (true candidate is #{result['meta']['true_position_in_shown_order']} in the shown/shuffled order)")


def _cmd_score(args: argparse.Namespace) -> None:
    response_text = Path(args.response_file).read_text()
    meta = json.loads(Path(args.meta).read_text())
    result = score(response_text, meta)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(text)
        print(f"wrote result to {args.out}")
    print(text)


def _cmd_call(args: argparse.Namespace) -> None:
    prompt = Path(args.prompt_file).read_text()
    response_text = call_anthropic(prompt, model=args.model)
    Path(args.out).write_text(response_text)
    print(f"wrote response ({len(response_text)} chars) to {args.out}")


def _cmd_run(args: argparse.Namespace) -> None:
    observation = load_observation(args.observation_file)
    candidate_pool = load_candidate_pool(args.candidate_pool_module)
    built = build_prompt(observation, candidate_pool, args.true_hypothesis_index, args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "prompt.txt").write_text(built["prompt"])
    (out_dir / "meta.json").write_text(json.dumps(built["meta"], indent=2, ensure_ascii=False))

    print(f"calling {args.model}...")
    response_text = call_anthropic(built["prompt"], model=args.model)
    (out_dir / "response.txt").write_text(response_text)

    result = score(response_text, built["meta"])
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\nall artifacts (prompt/meta/response/result) saved under {out_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="Generate the attacker prompt + meta sidecar")
    p_build.add_argument("--observation-file", required=True)
    p_build.add_argument("--candidate-pool-module", required=True, help="e.g. src.run_p0_s2_pilot (must expose CANDIDATE_POOL)")
    p_build.add_argument("--true-hypothesis-index", type=int, required=True, help="0-based index into CANDIDATE_POOL")
    p_build.add_argument("--seed", type=int, default=7)
    p_build.add_argument("--out-prompt", required=True)
    p_build.add_argument("--out-meta", required=True)
    p_build.set_defaults(func=_cmd_build)

    p_score = sub.add_parser("score", help="Parse a saved LLM response and compute true_rank/top1_correct")
    p_score.add_argument("--response-file", required=True)
    p_score.add_argument("--meta", required=True)
    p_score.add_argument("--out", default=None)
    p_score.set_defaults(func=_cmd_score)

    p_call = sub.add_parser("call", help="Send an already-built prompt file to the Anthropic API (needs anthropic + ANTHROPIC_API_KEY)")
    p_call.add_argument("--prompt-file", required=True)
    p_call.add_argument("--model", default=DEFAULT_MODEL)
    p_call.add_argument("--out", required=True)
    p_call.set_defaults(func=_cmd_call)

    p_run = sub.add_parser("run", help="build + call + score in one step (needs anthropic + ANTHROPIC_API_KEY)")
    p_run.add_argument("--observation-file", required=True)
    p_run.add_argument("--candidate-pool-module", required=True)
    p_run.add_argument("--true-hypothesis-index", type=int, required=True)
    p_run.add_argument("--seed", type=int, default=7)
    p_run.add_argument("--model", default=DEFAULT_MODEL)
    p_run.add_argument("--out-dir", required=True)
    p_run.set_defaults(func=_cmd_run)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
