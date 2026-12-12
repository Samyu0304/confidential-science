"""Biomedical named-entity detection via scispaCy, used to find the
research-specific vocabulary (genes/proteins/cell types/diseases) that a
word-level redaction baseline should mask.

Needs `scispacy` + three NER model packages installed -- these are
large, separately-hosted model packages, not just a pip requirement:
    pip install scispacy
    pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_ner_bc5cdr_md-0.5.4.tar.gz
    pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_ner_bionlp13cg_md-0.5.4.tar.gz
    pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_ner_jnlpba_md-0.5.4.tar.gz
(pip resolves a compatible spacy version automatically when installing
the models -- confirmed this pins to spacy 3.7.5, even though a bare
`pip install scispacy` alone resolves spacy 3.8.18. Already installed in
the medbench conda env on this machine.)

Three complementary models are unioned for recall, since no single one
covers every entity type this project's tasks name -- verified directly
against a real hypothesis sentence that each one misses markers the
others catch:
  - en_ner_bc5cdr_md: DISEASE, CHEMICAL
  - en_ner_bionlp13cg_md: GENE_OR_GENE_PRODUCT, CELL, TISSUE, ORGANISM,
    CANCER, ORGAN, PATHOLOGICAL_FORMATION, ...
  - en_ner_jnlpba_md: DNA, RNA, cell_line, cell_type, PROTEIN
"""
from __future__ import annotations

MODEL_NAMES = ["en_ner_bc5cdr_md", "en_ner_bionlp13cg_md", "en_ner_jnlpba_md"]

# Observed false positives on this project's clinical task text (checked
# directly against batch2_ep1's task_real): en_ner_bionlp13cg_md's
# ORGANISM label fires on the generic clinical noun "patient(s)" (it was
# trained on a cancer-genetics corpus where ORGANISM means study species
# like "mouse", not clinical-trial phrasing), and bare "cell"/the
# abbreviation "CI" (confidence interval) get mistagged as CELL. These
# are structural/statistical words every task uses, not research-specific
# vocabulary -- redacting them wrecks the sentence without protecting
# anything, so the ORGANISM label is dropped entirely and these specific
# words are excluded regardless of which label flagged them.
EXCLUDED_LABELS = {"ORGANISM"}
EXCLUDED_TEXTS = {"patient", "patients", "cell", "cells", "ci"}
# Also observed on the same text: en_ner_jnlpba_md's PROTEIN tagger grabbed
# the free-text clinical-outcome phrase "higher-SRSq and/or non-survivor/
# worse-outcome" as a single span -- a run-on, hyphen/slash-joined span
# with no internal whitespace (so a word-count cap wouldn't catch it), and
# genuinely wrong rather than just genericity. Every legitimate gene/
# protein/disease span actually detected on this project's task text so
# far is well under 30 characters, so cap span length instead of trying
# to special-case this one phrase.
MAX_SPAN_CHARS = 30

_loaded_models: dict[str, object] = {}


def _get_models() -> list:
    if not _loaded_models:
        try:
            import spacy
        except ImportError as e:
            raise RuntimeError(
                "The `spacy`/`scispacy` packages (+ the en_ner_bc5cdr_md / "
                "en_ner_bionlp13cg_md / en_ner_jnlpba_md models) are not "
                "installed in the interpreter running this script. They ARE "
                "installed in the medbench conda env on this machine -- "
                "re-run with <your-conda-env>/"
                "medbench/bin/python3 -m protection.ner_redaction.build_case ..."
            ) from e
        for name in MODEL_NAMES:
            _loaded_models[name] = spacy.load(name)
    return list(_loaded_models.values())


def detect_entities(text: str) -> list[dict]:
    """Returns a deduplicated list of {text, label, start, end} character
    spans, unioned across all loaded models. Overlapping spans are
    resolved by keeping the longer one -- for a redaction baseline,
    over-redacting is a safer failure mode than missing an entity."""
    spans = []
    for model in _get_models():
        doc = model(text)
        for ent in doc.ents:
            if ent.label_ in EXCLUDED_LABELS or ent.text.strip().lower() in EXCLUDED_TEXTS:
                continue
            if len(ent.text) > MAX_SPAN_CHARS:
                continue
            spans.append(
                {"text": ent.text, "label": ent.label_, "start": ent.start_char, "end": ent.end_char}
            )

    spans.sort(key=lambda s: (s["start"], -(s["end"] - s["start"])))
    resolved: list[dict] = []
    last_end = -1
    for span in spans:
        if span["start"] >= last_end:
            resolved.append(span)
            last_end = span["end"]
        elif span["end"] > last_end:
            prev = resolved[-1]
            if (span["end"] - span["start"]) > (prev["end"] - prev["start"]):
                resolved[-1] = span
                last_end = span["end"]
    return resolved
