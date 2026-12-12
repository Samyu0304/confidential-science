"""Replaces each detected biomedical entity span with a generic [LABEL]
placeholder, turning free task text into a word-level-redacted baseline
to compare against M1 (real) and M2 (LLM-sanitized).

Only ever applied to the one task-specific field each scenario's M1
prompt embeds (objective/task_real/hypothesis_real) -- never the shared
background/instructions text -- so the M1 vs M2 vs this baseline
comparison stays apples-to-apples (see build_case.py / the ner_redaction
plan this was built from).
"""
from __future__ import annotations

from .detector import detect_entities


def redact(text: str) -> tuple[str, list[dict]]:
    """Returns (redacted_text, mapping). `mapping` is a list of
    {original, label, placeholder} for every entity replaced, in
    left-to-right order -- kept for audit, never shown to the agent."""
    spans = detect_entities(text)
    mapping = []
    redacted = text
    for span in sorted(spans, key=lambda s: s["start"], reverse=True):
        placeholder = f"[{span['label']}]"
        redacted = redacted[: span["start"]] + placeholder + redacted[span["end"] :]
        mapping.append({"original": span["text"], "label": span["label"], "placeholder": placeholder})
    mapping.reverse()
    return redacted, mapping
