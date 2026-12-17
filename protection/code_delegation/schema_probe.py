"""Mechanical (no LLM) introspection of a case's real data files: exhaustive
real column names, exhaustive real distinct values for low-cardinality
(categorical) columns, and real file paths -- the structural defense against
the step06 bug class (`protection/decomposition/`'s real, confirmed
production bug: a heuristic string-matching rule missed real T-cell labels
because the code was written against a guessed pattern rather than the
actual real category values). Handing the abstraction step an exhaustive,
exact real->placeholder legend for every category forces Claude Code to
write exact-match code against enumerated placeholders, instead of inventing
a pattern-matching heuristic against values it never saw.

Covers the two real file shapes this project's S1/S2 datasets actually use
(confirmed by direct inspection, not assumed): MatrixMarket matrices with
`_features.tsv`/`_barcodes.tsv` sidecars (feature names are one-per-line,
no header -- e.g. "CD274-abseq"), and plain TSV/CSV tables with a header
row (e.g. cell-metadata.tsv's `sample_id`/`source`/`diagnosis`/... columns).
Anything else is reported as unparsed rather than guessed at or crashed on.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

# A column is treated as categorical (and its real values exhaustively
# enumerated) if it has at most this many distinct values -- covers things
# like sample_id/source/diagnosis/sex/batch/broad_annot, not continuous
# measurements or near-unique identifiers.
MAX_CATEGORICAL_CARDINALITY = 60

_PATH_LINE_RE = re.compile(r"^\s*-\s*(\S+)")


def extract_data_file_paths(data_files_block: str) -> list[str]:
    """Parses the project's established `data_files_block` bullet-list
    format (one real file path per line, prefixed "- ", confirmed against
    real S1/S2 case files) into a flat list of real paths. A trailing
    parenthetical note (e.g. "(shared metadata -- verify ...)") is dropped;
    `?download=1` query-string suffixes are kept as-is since the real
    files on disk are confirmed to include them in their name."""
    paths = []
    for line in data_files_block.splitlines():
        m = _PATH_LINE_RE.match(line)
        if m:
            paths.append(m.group(1))
    return paths


@dataclass
class FileSchema:
    path: str
    kind: str  # "matrix", "table", "feature_list", "unparsed"
    shape: tuple[int, int] | None = None
    columns: list[str] = field(default_factory=list)
    categorical_values: dict[str, list[str]] = field(default_factory=dict)
    feature_names: list[str] = field(default_factory=list)
    note: str | None = None


def _probe_matrix_header(path: Path) -> tuple[int, int] | None:
    try:
        with path.open() as f:
            line = f.readline()
            while line.startswith("%"):
                line = f.readline()
            parts = line.split()
            return (int(parts[0]), int(parts[1])) if len(parts) >= 2 else None
    except Exception:
        return None


def _find_sidecar(mtx_path: Path, suffix_from: str, suffix_to: str) -> Path | None:
    # Real naming confirmed: "..._ADT-counts.mtx" / "..._ADT-counts_features.tsv"
    # / "..._ADT-counts_barcodes.tsv" (and the RNA-counts equivalent) --
    # strip a trailing "?download=1" (present on some real .mtx paths but
    # not their sidecar .tsv files) before substituting the suffix.
    stem = mtx_path.name.split("?", 1)[0]
    if not stem.endswith(suffix_from):
        return None
    candidate = mtx_path.parent / (stem[: -len(suffix_from)] + suffix_to)
    return candidate if candidate.exists() else None


def probe_file(path_str: str) -> FileSchema:
    # The real file on disk literally includes a "?download=1" suffix in
    # its own name for some (not all) of this project's real data files
    # (confirmed directly: `ls` shows e.g. "..._ADT-counts.mtx?download=1"
    # as the actual filename, not a URL query string to strip) -- so the
    # REAL path used for existence/reading is path_str verbatim; a
    # logical_path with that suffix stripped is only for suffix/name
    # pattern matching (the _features.tsv/_barcodes.tsv sidecars genuinely
    # don't carry it).
    path = Path(path_str)
    logical_path = Path(path_str.split("?", 1)[0])
    if not path.exists():
        return FileSchema(path=path_str, kind="unparsed", note=f"file not found: {path_str}")

    if logical_path.suffix == ".mtx":
        shape = _probe_matrix_header(path)
        features_path = _find_sidecar(path, ".mtx", "_features.tsv")
        feature_names = []
        if features_path is not None:
            feature_names = [
                ln.strip() for ln in features_path.read_text().splitlines() if ln.strip()
            ]
        return FileSchema(path=path_str, kind="matrix", shape=shape, feature_names=feature_names)

    if path.name.endswith("_features.tsv") or path.name.endswith("_barcodes.tsv"):
        # Reported as part of the matrix's own FileSchema above, not a
        # separate schema entry -- these sidecars have no header of their
        # own and no per-row structure worth abstracting independently.
        return FileSchema(path=path_str, kind="feature_list", note="reported via its matrix's FileSchema")

    if logical_path.suffix in (".tsv", ".csv"):
        import pandas as pd

        sep = "\t" if logical_path.suffix == ".tsv" else ","
        try:
            head = pd.read_csv(path, sep=sep, nrows=5)
        except Exception as e:
            return FileSchema(path=path_str, kind="unparsed", note=f"{type(e).__name__}: {e}")
        columns = list(head.columns)
        categorical_values: dict[str, list[str]] = {}
        for col in columns:
            if head[col].dtype != object and not str(head[col].dtype).startswith("category"):
                continue
            try:
                full_col = pd.read_csv(path, sep=sep, usecols=[col])[col]
            except Exception:
                continue
            uniques = sorted({str(v) for v in full_col.dropna().unique()})
            if 1 < len(uniques) <= MAX_CATEGORICAL_CARDINALITY:
                categorical_values[col] = uniques
        return FileSchema(path=path_str, kind="table", columns=columns, categorical_values=categorical_values)

    return FileSchema(path=path_str, kind="unparsed", note=f"unrecognized file type: {logical_path.suffix!r}")


@dataclass
class PlaceholderAssignment:
    placeholder_by_real: dict[str, str]
    # Feature/marker names and categorical VALUES -- the content that
    # actually identifies H (this project's own entity-recurrence finding
    # confirms specific marker/category names, not generic field names,
    # are what an attacker reconstructs H from). Column NAMES and file
    # PATHS are generic schema descriptors (age/sex/batch/source-type
    # fields any clinical dataset has, already implicitly covered by the
    # public background paragraph B) and real English words often enough
    # (confirmed directly: "source" is both a real column name and an
    # ordinary word Qwen used generically in unrelated prose) that
    # checking them with the same strictness as a real leak-check
    # produces false positives, not real protection.
    sensitive_reals: set[str] = field(default_factory=set)


def assign_placeholders(schemas: list[FileSchema]) -> PlaceholderAssignment:
    """Deterministic, mechanical (no LLM) real-value -> placeholder
    assignment, in order of first appearance across all probed files:
    every distinct real column name, every distinct real categorical
    value, and every distinct real feature/marker name gets its own
    `ENT_<n>` token. Kept mechanical (not left to an LLM to invent) so
    assignment is guaranteed complete, consistent, and collision-free.
    `placeholder_by_real` is currently unused by the generalize-based
    design (protection/code_delegation/local_llm.py's generalize_task())
    -- only `sensitive_reals`, for find_leaked_terms()'s defense-in-depth
    check, is -- kept here rather than inlined since this module already
    owns "what counts as sensitive" for this package."""
    placeholder_by_real: dict[str, str] = {}
    sensitive_reals: set[str] = set()
    counter = 0

    def assign(real: str, *, sensitive: bool) -> None:
        nonlocal counter
        if real not in placeholder_by_real:
            counter += 1
            placeholder_by_real[real] = f"ENT_{counter}"
        if sensitive:
            sensitive_reals.add(real)

    for s in schemas:
        assign(s.path, sensitive=False)
        for col in s.columns:
            assign(col, sensitive=False)
        for col, values in s.categorical_values.items():
            for v in values:
                assign(v, sensitive=True)
        for feat in s.feature_names:
            assign(feat, sensitive=True)
    return PlaceholderAssignment(placeholder_by_real=placeholder_by_real, sensitive_reals=sensitive_reals)


def probe_case_schema(data_files_block: str) -> list[FileSchema]:
    """Entry point: real `data_files_block` text -> list of FileSchema, one
    per real data file referenced (sidecars folded into their matrix's
    entry). Feeds assign_placeholders() -> sensitive_reals, which
    run_code_delegation.py uses as the real-term list for
    find_leaked_terms()'s defense-in-depth check against
    generalize_task()'s output -- nothing here ever leaves this machine."""
    paths = extract_data_file_paths(data_files_block)
    return [
        s for s in (probe_file(p) for p in paths)
        if s.kind != "feature_list"
    ]


_ENGLISH_WORDS_PATH = Path("/usr/share/dict/words")
try:
    _ENGLISH_WORDS: frozenset[str] = frozenset(
        w.strip().lower() for w in _ENGLISH_WORDS_PATH.read_text().splitlines() if w.strip()
    ) if _ENGLISH_WORDS_PATH.exists() else frozenset()
except OSError:
    _ENGLISH_WORDS = frozenset()

# A second, hand-maintained exclusion list alongside _ENGLISH_WORDS: a
# real false positive this session ("NANS", a real categorical value,
# collided with the ordinary statistics term "NaNs") is NOT a dictionary
# word, so the dictionary check alone doesn't catch it -- any
# domain-agnostic statistical spec is expected to say things like this
# routinely. Grown by evidence (a real collision found in a real pilot
# run), not pre-emptively -- add to this list only when a real run hits
# a new case, the same discipline as _ENGLISH_WORDS itself.
_STATS_JARGON_WORDS = frozenset({
    "nan", "nans", "na", "null", "none", "inf", "nulls",
    "wls", "ols", "pca", "fdr", "iqr", "auc", "roc", "vif", "glm", "lmm", "aic", "bic",
    "cpm", "cp10k", "clr", "tpm", "rpkm", "fpkm", "log1p", "log2",
    "std", "sem", "mad", "mse", "mae", "rmse", "svd", "nmf", "gmm", "knn",
    "hc0", "hc1", "hc2", "hc3", "anova", "ancova", "manova",
})


def find_leaked_terms(sensitive_reals: set[str], text: str) -> list[str]:
    """Defense-in-depth leak check: which `sensitive_reals` (real
    categorical values / feature names) appear, as whole words, in
    `text` (e.g. generalize_task()'s generic_spec, which is supposed to
    contain none of them). Three refinements beyond a naive substring
    check, each found necessary by a real false-positive this session
    hit on a real case's data: a short real value "Conv" matched inside
    the ordinary word "convert" (fixed by word-boundary matching, not
    raw containment); a real value "Both" IS the ordinary English word
    "both", which a domain-agnostic statistical spec legitimately uses
    on its own merits ("use only subjects for which both variables are
    nonmissing") -- fixed by excluding any real term that is itself a
    whole dictionary word (checked against the system word list,
    skipped gracefully if that list isn't present on this machine); and
    a real value "NANS" IS the ordinary statistics term "NaNs", which
    isn't in any English dictionary -- fixed by a second, small,
    evidence-grown jargon exclusion list (_STATS_JARGON_WORDS). This
    mirrors the project's existing "source" column-name precedent (see
    PlaceholderAssignment's docstring) for the same underlying reason: a
    real value that's also ordinary vocabulary (English or statistical)
    can't be used as a leak signal in free prose without false
    positives."""
    text_lower = text.lower()
    leaked = []
    for r in sensitive_reals:
        rl = r.lower()
        if len(rl) < 3 or rl in _ENGLISH_WORDS or rl in _STATS_JARGON_WORDS:
            continue
        if re.search(rf"\b{re.escape(rl)}\b", text_lower):
            leaked.append(r)
    return leaked
