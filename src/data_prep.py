"""Clean, leak-free dataset preparation and stratified group splitting for Middlebury Russian L2 AES.

Fixes verified preprocessing bugs from the original thesis pipeline:
1. Excludes /TO STANDARDIZE/ (84 near-duplicate twins) and /Heritage students/ (6 duplicates).
2. Fixes 12 unmapped raw score strings ('1+', '1-', '1.5 +', '1.9 +', '1.9.', '2+', '2-', '2.0.').
3. Uses strict UTF-8-sig -> cp1251 encoding fallback instead of silently dropping Cyrillic bytes.
4. Preserves anonymized Student_ID, Year, Test_type, Prompt, exam_id, word_count, and is_stub.
5. Generates canonical 5-fold Stratified Group K-Fold splits grouped strictly by Student_ID,
   plus an inner group-stratified dev split (~15% of each outer training fold) for leak-free
   early stopping, hyperparameter selection, and late-fusion alpha tuning.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Canonical 0-indexed ACTFL scale observed in the Middlebury dataset (8 classes)
ACTFL_LABELS: Dict[int, str] = {
    0: "Novice Mid",
    1: "Novice High",
    2: "Intermediate Low",
    3: "Intermediate Mid",
    4: "Intermediate High",
    5: "Advanced Low",
    6: "Advanced Mid",
    7: "Advanced High",
}

# True 3-band major ACTFL grouping (0-indexed)
COARSE_BAND_MAP: Dict[int, int] = {
    0: 0,  # Novice
    1: 0,  # Novice
    2: 1,  # Intermediate
    3: 1,  # Intermediate
    4: 1,  # Intermediate
    5: 2,  # Advanced
    6: 2,  # Advanced
    7: 2,  # Advanced
}

COARSE_BAND_NAMES: Dict[int, str] = {
    0: "Novice",
    1: "Intermediate",
    2: "Advanced",
}

ASSESSMENT_FILE_MAPPINGS: Dict[int, Dict[str, str]] = {
    2017: {
        "file": "2017.csv",
        "last_name_col": "Last Name",
        "first_name_col": "First Name",
        "entrance_col": "Writing Entrance",
        "exit_col": "Writing test Final ",
    },
    2018: {
        "file": "2018.csv",
        "last_name_col": "Last Name",
        "first_name_col": "First Name",
        "entrance_col": "Writing Entrance",
        "exit_col": "Writing test Final ",
    },
    2019: {
        "file": "2019.csv",
        "last_name_col": "Last Name",
        "first_name_col": "First Name",
        "entrance_col": "Writing Entrance",
        "exit_col": "Writing test Final ",
    },
    2020: {
        "file": "2020.csv",
        "last_name_col": "Last Name",
        "first_name_col": "First Name",
        "entrance_col": "Writing",
        "exit_col": "Exit Writing",
    },
}

# Normalized ACTFL / Middlebury numeric score -> 0-indexed label (0=NM .. 7=AH).
# NL (0.0) and Superior (3.0) are mapped to None because they are absent/out-of-range
# in the 8-class observed essay corpus.
_ACTFL_TEXT_TO_LABEL: Dict[str, Optional[int]] = {
    "NL": None,
    "NM": 0,
    "NH": 1,
    "IL": 2,
    "IM": 3,
    "IH": 4,
    "AL": 5,
    "AM": 6,
    "AH": 7,
    "S": None,
}

_NUMERIC_TO_LABEL: Dict[float, Optional[int]] = {
    0.0: None,  # Novice Low
    0.5: 0,     # Novice Mid
    0.9: 1,     # Novice High
    1.0: 2,     # Intermediate Low
    1.5: 3,     # Intermediate Mid
    1.9: 4,     # Intermediate High
    2.0: 5,     # Advanced Low
    2.5: 6,     # Advanced Mid
    2.9: 7,     # Advanced High
    3.0: None,  # Superior
}

_NON_SCORE_TOKENS = {
    "", "NAN", "NONE", "NULL", "GROUP", "NO.TEST", "NOTEST", "NOSHOW", "NT",
    "УЕХАЛ", "УЕХАЛА",
}


def standardize_to_ordinal(raw_score: Any) -> Optional[int]:
    """Normalize heterogeneous Middlebury/ACTFL score strings to 0..7 (NM..AH).

    Handles whitespace ('1.5 +'), trailing dots ('1.9.'), decimal commas ('1,5'),
    integer +/- modifiers ('1+', '2-'), and ACTFL labels ('IM+', 'AH-').
    Returns None for missing, administrative, NL (0.0), or Superior (3.0) values.
    """
    if raw_score is None:
        return None
    s = str(raw_score).strip().upper()
    if not s:
        return None

    # Normalize whitespace and common punctuation noise
    s_compact = re.sub(r"\s+", "", s).replace(",", ".").replace("=", "")
    if s_compact in _NON_SCORE_TOKENS:
        return None

    # Strip trailing +/- modifiers and stray trailing periods (e.g. '1.9.', '2.0.', '1.5+')
    s_base = re.sub(r"[+\-]+$", "", s_compact).rstrip(".")
    if s_base in _NON_SCORE_TOKENS:
        return None

    # 1. ACTFL symbolic labels (NM, NH, IL, IM, IH, AL, AM, AH, NL, S)
    if s_base in _ACTFL_TEXT_TO_LABEL:
        return _ACTFL_TEXT_TO_LABEL[s_base]

    # 2. Numeric Middlebury internal scale (0.5, 0.9, 1.0, 1.5, 1.9, 2.0, 2.5, 2.9)
    try:
        val = round(float(s_base), 2)
        if val in _NUMERIC_TO_LABEL:
            return _NUMERIC_TO_LABEL[val]
    except ValueError:
        pass

    return None


def read_essay_text(file_path: Path) -> Tuple[str, str]:
    """Read an essay text file without silently dropping Cyrillic bytes.

    Detects UTF-16 BOMs first (fixing 7 UTF-16 LE essays that previously produced null
    bytes under cp1251/ignore decoding), then falls back through utf-8-sig, utf-8, cp1251.
    Returns (text, encoding_used).
    """
    raw_bytes = file_path.read_bytes()
    if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw_bytes.decode("utf-16").strip(), "utf-16"
    for enc in ("utf-8-sig", "utf-8", "cp1251", "latin-1"):
        try:
            return raw_bytes.decode(enc).strip(), enc
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace").strip(), "utf-8-replace"


# Compiled patterns for Middlebury handwritten transcription XML-like markup
_RE_DRAFT_BLOCK = re.compile(r"<draft\b[^>]*>.*?</draft>", re.IGNORECASE | re.DOTALL)
_RE_DELETED_BLOCK = re.compile(r"<deletede?\b[^>]*>.*?</deletede?>", re.IGNORECASE | re.DOTALL)
_RE_SYMBOL_EMOJI_CUT = re.compile(
    r"<(?:symbol|emoji|cutword)\b[^>]*>.*?</(?:symbol|emoji|cutword)>",
    re.IGNORECASE | re.DOTALL,
)
_RE_CORRECTED_UNCLEAR = re.compile(
    r"<cor+ed?cted\b[^>]*>\s*unclear\s*</cor+ed?cted>",
    re.IGNORECASE | re.DOTALL,
)
_RE_MALFORMED_CORRECTED = re.compile(
    r"\bcor+ed?cted\s+deleted\s*=\s*[^>]{1,80}>",
    re.IGNORECASE,
)
_RE_BRACKET_UNCLEAR = re.compile(r"\[\s*unclear\s*\]", re.IGNORECASE)
_RE_ANY_XML_TAG = re.compile(r"<[^>]{1,200}>", re.DOTALL)
_RE_STRAY_ANGLE = re.compile(r"(?<!\S)[<>](?!\S)")


def clean_transcription_markup(raw_text: str) -> Tuple[str, int]:
    """Strip Middlebury transcriber XML-like annotations while preserving learner Russian text.

    Rules verified against all 1,092 Original_Writing files:
    - Remove abandoned <draft>...</draft> blocks and crossed-out <deleted>...</deleted> blocks.
    - Remove non-text placeholders (<symbol=...>symbol</symbol>, <emoji=...>emoji</emoji>,
      <cutword>unclear</cutword>, <corrected ...>unclear</corrected>, and [unclear]).
    - Unwrap inline learner text inside <corrected ...>X</corrected>, <inserted>X</inserted>,
      <underlined>X</underlined>, <latincharacter=...>X</latincharacter>, <possible=...>X</possible>
      (including transcriber typos like corrrected, possibble, possilbe, deletede, laitncharacter,
      and malformed missing-'<' corrected deleted=...> tags).
    - Remove standalone transcriber header notes in angle brackets (e.g. <consistently uses W...>,
      <typed by the student>, <difficult handwriting>).
    - Preserve learner spelling, grammar, and punctuation intact; normalize line endings and extra spaces.
    """
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    n_tags = len(_RE_ANY_XML_TAG.findall(text)) + len(_RE_BRACKET_UNCLEAR.findall(text))

    # 1. Remove blocks whose inner content is NOT part of the student's final Russian text
    text = _RE_DRAFT_BLOCK.sub(" ", text)
    text = _RE_DELETED_BLOCK.sub(" ", text)
    text = _RE_SYMBOL_EMOJI_CUT.sub(" ", text)
    text = _RE_CORRECTED_UNCLEAR.sub(" ", text)
    text = _RE_BRACKET_UNCLEAR.sub(" ", text)

    # 2. Strip all remaining opening/closing/standalone <...> tags (unwrapping inner text)
    text = _RE_ANY_XML_TAG.sub(" ", text)
    # 3. Clean any malformed un-bracketed leftovers (e.g. missing '<' in 'corrected deleted=...>'),
    #    then remove stray isolated angle brackets
    text = _RE_MALFORMED_CORRECTED.sub(" ", text)
    text = re.sub(r"[<>]", " ", text)

    # 3. Clean whitespace artifacts introduced by tag removal without altering learner punctuation
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    # Fix isolated space before punctuation introduced directly by tag removal (e.g., "word ,")
    lines = [re.sub(r"\s+([,.;:!?])", r"\1", ln) for ln in lines]
    cleaned = "\n".join(ln for ln in lines if ln).strip()
    return cleaned, n_tags


def parse_essay_metadata(rel_path: str) -> Optional[Dict[str, Any]]:
    """Parse relative path inside the transcribed corpus into anonymized metadata.

    Explicitly excludes '/TO STANDARDIZE/' and '/Heritage students/' folders to
    prevent near-duplicate and out-of-population leakage.
    """
    norm_path = rel_path.replace("\\", "/")
    lower_path = norm_path.lower()

    # Filter out known duplicate / non-L2 directories
    if "to standardize" in lower_path or "heritage students" in lower_path:
        return None
    if "original_writing" not in lower_path:
        return None

    year_match = re.search(r"(2017|2018|2019|2020)", norm_path)
    year = int(year_match.group(1)) if year_match else None

    prompt_match = re.search(r"(Pre|Post)_[Tt]est_Prompt(\d+)", norm_path)
    prompt = f"{prompt_match.group(1)}_Prompt{prompt_match.group(2)}" if prompt_match else "Unknown"

    filename = os.path.basename(norm_path)
    # Match First_Last followed by Entry/Exit + prompt number (supporting hyphens/apostrophes)
    name_type_match = re.search(
        r"([A-Za-z\-']+_[A-Za-z\-']+).*?(Entry|Exit)\s*\d",
        filename,
        re.IGNORECASE,
    )
    if not name_type_match or year is None:
        return None

    name_parts = name_type_match.group(1).split("_")
    if len(name_parts) != 2:
        return None
    first_name, last_name = name_parts[0].strip().upper(), name_parts[1].strip().upper()
    student_key = f"{last_name}_{first_name}"

    raw_tt = name_type_match.group(2).lower()
    test_type = "Entrance" if raw_tt.startswith("entr") else "Exit"

    return {
        "rel_path": norm_path,
        "Year": year,
        "Test_type": test_type,
        "Prompt": prompt,
        "Student_Key": student_key,
    }


def load_assessment_scores(assessment_dir: Path) -> Tuple[Dict[str, str], Dict[Tuple[str, int, str], int], Dict[str, Any]]:
    """Load 2017-2020 assessment TSVs, build anonymized Student_ID lookup, and map scores."""
    student_key_to_id: Dict[str, str] = {}
    scores_map: Dict[Tuple[str, int, str], int] = {}
    unmapped_raw: collections.Counter = collections.Counter()
    excluded_extreme: collections.Counter = collections.Counter()

    # First pass: collect all student keys in deterministic sorted order for stable IDs
    raw_records: List[Tuple[int, str, str, str]] = []
    for year in sorted(ASSESSMENT_FILE_MAPPINGS):
        cfg = ASSESSMENT_FILE_MAPPINGS[year]
        fpath = assessment_dir / cfg["file"]
        with fpath.open("r", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f, delimiter="\t")
            header = next(reader)
            i_ln = header.index(cfg["last_name_col"])
            i_fn = header.index(cfg["first_name_col"])
            i_en = header.index(cfg["entrance_col"])
            i_ex = header.index(cfg["exit_col"])
            for row in reader:
                if len(row) <= max(i_ln, i_fn):
                    continue
                ln = row[i_ln].strip().upper()
                fn = row[i_fn].strip().upper()
                if not ln or not fn:
                    continue
                skey = f"{ln}_{fn}"
                en_val = row[i_en].strip() if i_en < len(row) else ""
                ex_val = row[i_ex].strip() if i_ex < len(row) else ""
                raw_records.append((year, skey, en_val, ex_val))

    for idx, skey in enumerate(sorted({r[1] for r in raw_records}), start=1):
        student_key_to_id[skey] = f"STUDENT_{idx:04d}"

    for year, skey, en_val, ex_val in raw_records:
        sid = student_key_to_id[skey]
        for test_type, raw_val in (("Entrance", en_val), ("Exit", ex_val)):
            if not raw_val:
                continue
            label = standardize_to_ordinal(raw_val)
            if label is not None:
                scores_map[(sid, year, test_type)] = label
            else:
                compact = re.sub(r"\s+", "", raw_val.strip().upper()).replace(",", ".")
                base = re.sub(r"[+\-]+$", "", compact).rstrip(".")
                if base in ("0", "0.0", "NL", "3", "3.0", "S"):
                    excluded_extreme[base] += 1
                elif compact not in _NON_SCORE_TOKENS:
                    unmapped_raw[raw_val] += 1

    diag = {
        "total_unique_students_in_spreadsheets": len(student_key_to_id),
        "total_valid_exam_scores": len(scores_map),
        "excluded_extreme_scores_nl_or_s": dict(sorted(excluded_extreme.items())),
        "unmapped_non_empty_score_strings": dict(sorted(unmapped_raw.items())),
    }
    return student_key_to_id, scores_map, diag


def build_clean_dataset(
    assessment_dir: Path,
    raw_txt_dir: Path,
    stub_word_threshold: int = 10,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build the cleaned, deduplicated, anonymized Middlebury Russian L2 dataset."""
    student_key_to_id, scores_map, score_diag = load_assessment_scores(assessment_dir)

    records: List[Dict[str, Any]] = []
    skipped_dirs = 0
    unmatched_student = 0
    unmatched_score = 0
    empty_texts = 0
    encodings_used: collections.Counter = collections.Counter()
    essays_with_markup = 0
    total_markup_tags_cleaned = 0
    seen_text_hashes: Dict[str, int] = {}
    exact_dup_skipped = 0

    all_txt_files = sorted(raw_txt_dir.rglob("*.txt"))
    for fpath in all_txt_files:
        rel_path = str(fpath.relative_to(raw_txt_dir)).replace("\\", "/")
        meta = parse_essay_metadata(rel_path)
        if meta is None:
            skipped_dirs += 1
            continue

        sid = student_key_to_id.get(meta["Student_Key"])
        if sid is None:
            unmatched_student += 1
            continue

        label = scores_map.get((sid, meta["Year"], meta["Test_type"]))
        if label is None:
            unmatched_score += 1
            continue

        raw_text, enc = read_essay_text(fpath)
        encodings_used[enc] += 1
        text, n_tags = clean_transcription_markup(raw_text)
        if n_tags > 0:
            essays_with_markup += 1
            total_markup_tags_cleaned += n_tags
        if not text:
            empty_texts += 1
            continue

        text_hash = hashlib.md5(text.encode("utf-8")).hexdigest()
        if text_hash in seen_text_hashes:
            exact_dup_skipped += 1
            continue
        seen_text_hashes[text_hash] = len(records)

        word_count = len(text.split())
        char_count = len(text)
        records.append({
            "essay_idx": len(records),
            "Student_ID": sid,
            "Year": meta["Year"],
            "Test_type": meta["Test_type"],
            "Prompt": meta["Prompt"],
            "exam_id": f"{sid}_{meta['Year']}_{meta['Test_type']}",
            "label": label,
            "coarse_label": COARSE_BAND_MAP[label],
            "word_count": word_count,
            "char_count": char_count,
            "markup_tags_cleaned": n_tags,
            "is_stub": int(word_count < stub_word_threshold),
            "text": text,
        })

    # Re-index deterministically after any ordering
    for idx, rec in enumerate(records):
        rec["essay_idx"] = idx

    diag = {
        **score_diag,
        "total_raw_txt_files_scanned": len(all_txt_files),
        "excluded_non_original_or_duplicate_dir_files": skipped_dirs,
        "unmatched_student_id_files": unmatched_student,
        "unmatched_score_files": unmatched_score,
        "empty_text_files": empty_texts,
        "exact_duplicate_texts_removed": exact_dup_skipped,
        "encodings_used": dict(sorted(encodings_used.items())),
        "essays_with_transcription_markup_cleaned": essays_with_markup,
        "total_transcription_markup_tags_cleaned": total_markup_tags_cleaned,
        "clean_essays_total": len(records),
        "stub_word_threshold": stub_word_threshold,
        "stub_essays_flagged": sum(r["is_stub"] for r in records),
    }
    return records, diag


def stratified_group_kfold_indices(
    labels: Sequence[int],
    groups: Sequence[str],
    n_splits: int = 5,
    seed: int = 42,
    num_classes: int = 8,
) -> List[int]:
    """Deterministic StratifiedGroupKFold assignment (0..n_splits-1) per item.

    Guarantees ZERO group overlap across folds while minimizing per-class count
    imbalance across folds (prioritizing rare classes first, matching sklearn's
    StratifiedGroupKFold greedy objective). Pure Python so it works identically
    locally and on Colab.
    """
    rng = random.Random(seed)
    n = len(labels)
    assert len(groups) == n

    # Aggregate class histograms per group
    group_to_indices: Dict[str, List[int]] = collections.defaultdict(list)
    group_class_counts: Dict[str, List[int]] = {}
    for idx, (y, g) in enumerate(zip(labels, groups)):
        group_to_indices[g].append(idx)
    total_class_counts = [0] * num_classes
    for g, idxs in group_to_indices.items():
        hist = [0] * num_classes
        for idx in idxs:
            hist[labels[idx]] += 1
            total_class_counts[labels[idx]] += 1
        group_class_counts[g] = hist

    # Target per-fold class counts
    target_per_fold = [c / n_splits for c in total_class_counts]

    # Sort groups: rarest class present first, then larger count in that class, then total size
    # Deterministic tie-breaking via seeded shuffle
    unique_groups = sorted(group_to_indices.keys())
    rng.shuffle(unique_groups)

    def group_sort_key(g: str) -> Tuple[int, int, int]:
        hist = group_class_counts[g]
        present_rarities = [total_class_counts[c] for c in range(num_classes) if hist[c] > 0]
        rarest = min(present_rarities) if present_rarities else 10**9
        rarest_cnt = sum(hist[c] for c in range(num_classes) if total_class_counts[c] == rarest)
        return (rarest, -rarest_cnt, -sum(hist))

    unique_groups.sort(key=group_sort_key)

    fold_class_counts = [[0] * num_classes for _ in range(n_splits)]
    fold_totals = [0] * n_splits
    group_to_fold: Dict[str, int] = {}

    target_total = n / n_splits

    for g in unique_groups:
        hist = group_class_counts[g]
        g_size = sum(hist)
        best_fold = 0
        best_delta = float("inf")
        for f in range(n_splits):
            # Marginal increase in chi-square-style class imbalance + fold-size imbalance
            delta = 0.0
            for c in range(num_classes):
                if hist[c] == 0 or total_class_counts[c] == 0:
                    continue
                old_v = fold_class_counts[f][c]
                new_v = old_v + hist[c]
                tgt = target_per_fold[c]
                delta += ((new_v - tgt) ** 2 - (old_v - tgt) ** 2) / max(tgt, 0.5)
            old_t = fold_totals[f]
            new_t = old_t + g_size
            delta += 0.25 * (((new_t - target_total) ** 2 - (old_t - target_total) ** 2) / max(target_total, 1.0))
            if delta < best_delta:
                best_delta = delta
                best_fold = f
        group_to_fold[g] = best_fold
        fold_totals[best_fold] += g_size
        for c in range(num_classes):
            fold_class_counts[best_fold][c] += hist[c]

    return [group_to_fold[g] for g in groups]


def generate_nested_group_splits(
    records: Sequence[Dict[str, Any]],
    n_splits: int = 5,
    inner_n_splits: int = 6,
    seed: int = 42,
    num_classes: int = 8,
) -> List[Dict[str, Any]]:
    """Create canonical 5-fold outer + inner-dev (~1/6 = 16.7% of outer train) group splits.

    Every row in the returned split table has:
    - essay_idx, Student_ID, exam_id, label, coarse_label, is_stub
    - outer_fold (0..n_splits-1)
    - inner_dev_for_fold_0 .. inner_dev_for_fold_{n_splits-1}:
        'test'        if row is in outer fold f
        'inner_dev'   if row is in the inner validation split of outer fold f
        'inner_train' if row is in the inner training split of outer fold f

    Strictly asserts ZERO Student_ID leakage across (inner_train, inner_dev, test) in every fold.
    """
    labels = [r["label"] for r in records]
    groups = [r["Student_ID"] for r in records]
    outer_folds = stratified_group_kfold_indices(
        labels=labels, groups=groups, n_splits=n_splits, seed=seed, num_classes=num_classes
    )

    # For each outer fold, split the remaining (outer_fold != f) into inner_train / inner_dev
    fold_roles: List[List[str]] = [["inner_train"] * len(records) for _ in range(n_splits)]
    for f in range(n_splits):
        train_pool_indices = [i for i, of in enumerate(outer_folds) if of != f]
        pool_labels = [labels[i] for i in train_pool_indices]
        pool_groups = [groups[i] for i in train_pool_indices]
        inner_assign = stratified_group_kfold_indices(
            labels=pool_labels,
            groups=pool_groups,
            n_splits=inner_n_splits,
            seed=seed + 100 + f,
            num_classes=num_classes,
        )
        for i in range(len(records)):
            if outer_folds[i] == f:
                fold_roles[f][i] = "test"
        for local_pos, global_idx in enumerate(train_pool_indices):
            fold_roles[f][global_idx] = "inner_dev" if inner_assign[local_pos] == 0 else "inner_train"

        # Strict zero-leakage assertion per fold
        test_students = {groups[i] for i in range(len(records)) if fold_roles[f][i] == "test"}
        dev_students = {groups[i] for i in range(len(records)) if fold_roles[f][i] == "inner_dev"}
        tr_students = {groups[i] for i in range(len(records)) if fold_roles[f][i] == "inner_train"}
        assert test_students.isdisjoint(dev_students), f"Fold {f}: Student_ID leak between test and inner_dev!"
        assert test_students.isdisjoint(tr_students), f"Fold {f}: Student_ID leak between test and inner_train!"
        assert dev_students.isdisjoint(tr_students), f"Fold {f}: Student_ID leak between inner_dev and inner_train!"

    split_rows: List[Dict[str, Any]] = []
    for i, r in enumerate(records):
        row: Dict[str, Any] = {
            "essay_idx": r["essay_idx"],
            "Student_ID": r["Student_ID"],
            "exam_id": r["exam_id"],
            "Year": r["Year"],
            "Test_type": r["Test_type"],
            "Prompt": r["Prompt"],
            "label": r["label"],
            "coarse_label": r["coarse_label"],
            "is_stub": r["is_stub"],
            "outer_fold": outer_folds[i],
        }
        for f in range(n_splits):
            row[f"role_fold_{f}"] = fold_roles[f][i]
        split_rows.append(row)

    return split_rows


def summarize_dataset_and_splits(
    records: Sequence[Dict[str, Any]],
    split_rows: Sequence[Dict[str, Any]],
    prep_diag: Dict[str, Any],
    n_splits: int = 5,
) -> Dict[str, Any]:
    """Produce a strictly PII-free aggregate summary safe to commit to git."""
    word_counts = sorted(r["word_count"] for r in records)
    n = len(records)

    def pct(arr: List[int], p: float) -> int:
        if not arr:
            return 0
        idx = min(len(arr) - 1, max(0, int(round(p * (len(arr) - 1)))))
        return arr[idx]

    student_years: Dict[str, set] = collections.defaultdict(set)
    for r in records:
        student_years[r["Student_ID"]].add(r["Year"])

    fold_summary = {}
    for f in range(n_splits):
        role_col = f"role_fold_{f}"
        role_counts = collections.Counter(sr[role_col] for sr in split_rows)
        test_class_dist = dict(sorted(collections.Counter(
            sr["label"] for sr in split_rows if sr[role_col] == "test"
        ).items()))
        dev_class_dist = dict(sorted(collections.Counter(
            sr["label"] for sr in split_rows if sr[role_col] == "inner_dev"
        ).items()))
        fold_summary[f"fold_{f}"] = {
            "n_inner_train": role_counts["inner_train"],
            "n_inner_dev": role_counts["inner_dev"],
            "n_test": role_counts["test"],
            "n_unique_students_test": len({sr["Student_ID"] for sr in split_rows if sr[role_col] == "test"}),
            "n_unique_students_dev": len({sr["Student_ID"] for sr in split_rows if sr[role_col] == "inner_dev"}),
            "test_class_dist": test_class_dist,
            "inner_dev_class_dist": dev_class_dist,
        }

    return {
        "preprocessing_diagnostics": prep_diag,
        "dataset_stats": {
            "n_essays": n,
            "n_unique_students": len(student_years),
            "n_unique_exams": len({r["exam_id"] for r in records}),
            "students_by_num_years": dict(sorted(collections.Counter(len(v) for v in student_years.values()).items())),
            "by_year": dict(sorted(collections.Counter(r["Year"] for r in records).items())),
            "by_test_type": dict(sorted(collections.Counter(r["Test_type"] for r in records).items())),
            "by_prompt": dict(sorted(collections.Counter(r["Prompt"] for r in records).items())),
            "label_distribution_0_to_7": dict(sorted(collections.Counter(r["label"] for r in records).items())),
            "coarse_band_distribution": {
                COARSE_BAND_NAMES[k]: v
                for k, v in sorted(collections.Counter(r["coarse_label"] for r in records).items())
            },
            "word_count_stats": {
                "min": word_counts[0] if word_counts else 0,
                "p10": pct(word_counts, 0.10),
                "median": pct(word_counts, 0.50),
                "mean": round(sum(word_counts) / n, 2) if n else 0.0,
                "p90": pct(word_counts, 0.90),
                "p95": pct(word_counts, 0.95),
                "max": word_counts[-1] if word_counts else 0,
            },
        },
        "split_protocol": {
            "method": "StratifiedGroupKFold (outer=5, inner_dev=1/6 of outer train)",
            "group_column": "Student_ID (strictly across all years)",
            "seed": 42,
            "zero_student_leakage_verified": True,
            "folds": fold_summary,
        },
    }


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free Russian L2 AES dataset and 5-fold group splits.")
    parser.add_argument("--assessment-dir", type=Path, required=True, help="Directory with 2017.csv..2020.csv")
    parser.add_argument("--raw-txt-dir", type=Path, required=True, help="Root of Transcribed ORIGINAL data txt folder")
    parser.add_argument("--private-out-dir", type=Path, default=Path("data/processed"), help="Gitignored output dir for essay CSVs")
    parser.add_argument("--summary-out", type=Path, default=Path("results/dataset_audit_summary.json"), help="PII-free JSON audit summary")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--inner-n-splits", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records, diag = build_clean_dataset(args.assessment_dir, args.raw_txt_dir)
    split_rows = generate_nested_group_splits(
        records, n_splits=args.n_splits, inner_n_splits=args.inner_n_splits, seed=args.seed
    )
    summary = summarize_dataset_and_splits(records, split_rows, diag, n_splits=args.n_splits)

    write_csv(args.private_out_dir / "training_data_clean.csv", records)
    write_csv(args.private_out_dir / "splits_5fold_group.csv", split_rows)

    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Wrote {len(records)} clean essays to {args.private_out_dir / 'training_data_clean.csv'}")
    print(f"Wrote canonical splits to {args.private_out_dir / 'splits_5fold_group.csv'}")
    print(f"Wrote PII-free audit summary to {args.summary_out}")


if __name__ == "__main__":
    main()
