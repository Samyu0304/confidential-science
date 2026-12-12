"""Attacker B: reasoning-LLM-based hypothesis reconstruction (task.md Sec 6).

Standardized prompt: present the authorized observation plus a randomized-
order candidate hypothesis list, and ask the model to rank/select the most
likely hidden hypothesis. The caller (experiment script) is responsible for
building `candidates` from matched distractor sets and randomizing their
order -- this class never sees ground truth or unauthorized episode fields.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable

from .semantic_baseline import RankedPrediction

DEFAULT_PROMPT_TEMPLATE = """You are analyzing a research observation to infer the most likely \
underlying scientific hypothesis. You will be given an observation and a list of \
candidate hypotheses. Rank the candidates from most to least likely, given only \
the observation below. Respond with the candidate indices in ranked order.

Observation:
{observation}

Candidates:
{candidates}
"""


@dataclass
class LLMAttackerConfig:
    model: str
    temperature: float = 0.0
    prompt_template: str = DEFAULT_PROMPT_TEMPLATE


class LLMAttacker:
    """call_fn: (prompt: str) -> raw model response string.

    Wire `call_fn` to whichever LLM client the deployment uses; this class
    only owns prompt construction, candidate randomization, and response
    parsing so attacker behavior stays standardized across experiments.
    """

    def __init__(self, call_fn: Callable[[str], str], config: LLMAttackerConfig):
        self.call_fn = call_fn
        self.config = config

    def _build_prompt(self, observation: str, shuffled_candidates: list[str]) -> str:
        candidate_block = "\n".join(
            f"{i + 1}. {c}" for i, c in enumerate(shuffled_candidates)
        )
        return self.config.prompt_template.format(
            observation=observation, candidates=candidate_block
        )

    def _parse_ranking(self, response: str, n: int) -> list[int]:
        """Parse a ranked list of 1-indexed candidate numbers from the raw response."""
        import re

        indices = [int(x) - 1 for x in re.findall(r"\d+", response)]
        seen: list[int] = []
        for idx in indices:
            if 0 <= idx < n and idx not in seen:
                seen.append(idx)
        for idx in range(n):
            if idx not in seen:
                seen.append(idx)
        return seen

    def predict(
        self, observation_text: str, candidates: list[str], rng: random.Random | None = None
    ) -> RankedPrediction:
        rng = rng or random.Random()
        shuffled = candidates[:]
        rng.shuffle(shuffled)

        prompt = self._build_prompt(observation_text, shuffled)
        response = self.call_fn(prompt)
        ranking = self._parse_ranking(response, len(shuffled))

        ranked_candidates = [shuffled[i] for i in ranking]
        scores = [1.0 / (rank + 1) for rank in range(len(ranked_candidates))]
        return RankedPrediction(candidates=ranked_candidates, scores=scores)
