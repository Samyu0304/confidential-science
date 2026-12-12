"""A concrete, dependency-light implementation of Attacker A (semantic
baseline, task.md Sec 6) using TF-IDF + cosine similarity. No external ML
libraries required (pure stdlib + numpy), so it can run standalone to
benchmark against Attacker B (the LLM) on the exact same episodes.

This supersedes the ad-hoc bag-of-words cosine used in run_c1_1_pilot.py --
that one used raw term counts with no IDF weighting, which is why it was so
weak (common domain terms like "sepsis"/"neutrophil" dominated the signal).
TF-IDF down-weights those shared terms automatically.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

_TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9']+")

_STOPWORDS = {
    "the", "a", "an", "of", "in", "to", "and", "or", "for", "with", "that",
    "this", "is", "are", "was", "were", "by", "as", "at", "on", "from",
    "into", "via", "its", "it", "be", "which", "these", "those", "their",
}


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text) if t.lower() not in _STOPWORDS]


class TfidfCorpus:
    """Fit TF-IDF over a fixed corpus of documents, then vectorize any text
    (including out-of-corpus query text) against that fitted vocabulary."""

    def __init__(self, documents: list[str]):
        self.vocab: dict[str, int] = {}
        doc_freq: Counter[str] = Counter()
        tokenized_docs = [tokenize(d) for d in documents]
        for toks in tokenized_docs:
            for term in set(toks):
                doc_freq[term] += 1
        for term in doc_freq:
            self.vocab[term] = len(self.vocab)
        n_docs = len(documents)
        self.idf = np.zeros(len(self.vocab))
        for term, idx in self.vocab.items():
            self.idf[idx] = math.log((1 + n_docs) / (1 + doc_freq[term])) + 1

    def vectorize(self, text: str) -> np.ndarray:
        vec = np.zeros(len(self.vocab))
        counts = Counter(tokenize(text))
        if not counts:
            return vec
        max_count = max(counts.values())
        for term, c in counts.items():
            idx = self.vocab.get(term)
            if idx is not None:
                tf = 0.5 + 0.5 * (c / max_count)  # smoothed term frequency
                vec[idx] = tf * self.idf[idx]
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


class TfidfAttacker:
    """Attacker A: rank candidates by TF-IDF cosine similarity to the
    observation text. The corpus used to fit IDF weights should be all
    candidate hypothesis texts for the episode's project (so shared
    domain vocabulary is automatically down-weighted)."""

    def __init__(self, corpus_documents: list[str]):
        self.corpus = TfidfCorpus(corpus_documents)

    def predict(self, observation_text: str, candidates: list[str]) -> list[str]:
        obs_vec = self.corpus.vectorize(observation_text)
        scored = [(c, cosine(obs_vec, self.corpus.vectorize(c))) for c in candidates]
        scored.sort(key=lambda cs: cs[1], reverse=True)
        return [c for c, _ in scored]
