"""Attacker A: semantic similarity / retrieval-based baseline (task.md Sec 6).

Ranks candidate hypotheses by embedding similarity to the authorized
observation (background +/- query/queries/strategy view, depending on
experimental condition group). No hidden ground truth is ever read by
this attacker -- only `observation_text` and `candidates` are passed in.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence


@dataclass
class RankedPrediction:
    candidates: list[str]  # ranked, most likely first
    scores: list[float]  # similarity scores, same order as candidates

    @property
    def top1(self) -> str:
        return self.candidates[0]


class SemanticBaselineAttacker:
    """embed_fn: text -> vector. similarity_fn: (vec, vec) -> float (higher = more similar)."""

    def __init__(
        self,
        embed_fn: Callable[[str], Sequence[float]],
        similarity_fn: Callable[[Sequence[float], Sequence[float]], float] | None = None,
    ):
        self.embed_fn = embed_fn
        self.similarity_fn = similarity_fn or self._cosine

    @staticmethod
    def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = sum(x * x for x in a) ** 0.5
        nb = sum(y * y for y in b) ** 0.5
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)

    def predict(self, observation_text: str, candidates: list[str]) -> RankedPrediction:
        obs_vec = self.embed_fn(observation_text)
        scored = [
            (c, self.similarity_fn(obs_vec, self.embed_fn(c))) for c in candidates
        ]
        scored.sort(key=lambda cs: cs[1], reverse=True)
        return RankedPrediction(
            candidates=[c for c, _ in scored],
            scores=[s for _, s in scored],
        )
