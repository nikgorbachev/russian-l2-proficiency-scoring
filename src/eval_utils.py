"""Shared, bug-proof evaluation, OOF persistence, and significance testing utilities.

Enforces methodological consistency across all Phase 2-5 notebooks:
1. Canonical metrics: QWK, MAE, RMSE, Accuracy, Macro-F1, per-class F1 & recall.
2. True 3-band ACTFL coarse mapping: Novice {0,1}, Intermediate {2,3,4}, Advanced {5,6,7}.
3. Exam-level aggregation: averages continuous predictions across prompts of one exam sitting.
4. Built-in confusion-matrix sanity assertion (prevents Figure 7.7-style checkpoint bugs).
5. Paired bootstrap & student-cluster bootstrap significance tests (10,000 resamples).
6. Standardized OOF CSV and metrics JSON persistence.
"""

from __future__ import annotations

import collections
import csv
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

NUM_CLASSES = 8
COARSE_MAP = {0: 0, 1: 0, 2: 1, 3: 1, 4: 1, 5: 2, 6: 2, 7: 2}
COARSE_NAMES = {0: "Novice", 1: "Intermediate", 2: "Advanced"}


def clip_round_predictions(preds_cont: Sequence[float], num_classes: int = NUM_CLASSES) -> List[int]:
    """Clip continuous predictions to [0, num_classes - 1] and round to nearest int."""
    hi = num_classes - 1
    out: List[int] = []
    for v in preds_cont:
        clipped = min(max(float(v), 0.0), float(hi))
        out.append(int(math.floor(clipped + 0.5)))
    return out


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def coral_logits_to_predictions(
    logits_2d: Sequence[Sequence[float]],
    mode: str = "expected_rank",
    threshold: float = 0.5,
) -> Tuple[List[float], List[int]]:
    """Decode CORAL cumulative logits [N, K-1] into continuous and integer predictions.

    Modes:
    - 'expected_rank' (default, matches thesis Eq. 5.11):
        cont = sum_k sigmoid(logit_k), pred_int = round(cont)
    - 'threshold_0.5':
        cont = sum_k sigmoid(logit_k), pred_int = sum_k I(sigmoid(logit_k) > threshold)
    """
    cont_preds: List[float] = []
    int_preds: List[int] = []
    for row in logits_2d:
        probs = [_sigmoid(float(z)) for z in row]
        exp_rank = sum(probs)
        cont_preds.append(exp_rank)
        if mode == "expected_rank":
            int_preds.append(int(math.floor(min(max(exp_rank, 0.0), float(len(probs))) + 0.5)))
        elif mode == "threshold_0.5":
            int_preds.append(sum(1 for p in probs if p > threshold))
        else:
            raise ValueError(f"Unknown CORAL decode mode: {mode}")
    return cont_preds, int_preds


def corn_logits_to_predictions(
    logits_2d: Sequence[Sequence[float]],
    mode: str = "expected_rank",
    threshold: float = 0.5,
) -> Tuple[List[float], List[int]]:
    """Decode CORN conditional logits [N, K-1] via chain rule into continuous & int predictions."""
    cont_preds: List[float] = []
    int_preds: List[int] = []
    for row in logits_2d:
        cum_probs: List[float] = []
        running = 1.0
        for z in row:
            running *= _sigmoid(float(z))
            cum_probs.append(running)
        exp_rank = sum(cum_probs)
        cont_preds.append(exp_rank)
        if mode == "expected_rank":
            int_preds.append(int(math.floor(min(max(exp_rank, 0.0), float(len(cum_probs))) + 0.5)))
        elif mode == "threshold_0.5":
            int_preds.append(sum(1 for p in cum_probs if p > threshold))
        else:
            raise ValueError(f"Unknown CORN decode mode: {mode}")
    return cont_preds, int_preds


def confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    num_classes: int = NUM_CLASSES,
) -> List[List[int]]:
    """Compute K x K confusion matrix O[true][pred]."""
    cm = [[0] * num_classes for _ in range(num_classes)]
    for yt, yp in zip(y_true, y_pred):
        cm[int(yt)][int(yp)] += 1
    return cm


def quadratic_weighted_kappa(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    num_classes: int = NUM_CLASSES,
) -> float:
    """Compute Quadratic Weighted Kappa (QWK) exactly."""
    n = len(y_true)
    if n == 0:
        return 0.0
    cm = confusion_matrix(y_true, y_pred, num_classes=num_classes)
    row_sums = [sum(cm[i]) for i in range(num_classes)]
    col_sums = [sum(cm[i][j] for i in range(num_classes)) for j in range(num_classes)]

    num = 0.0
    den = 0.0
    for i in range(num_classes):
        for j in range(num_classes):
            w = (i - j) ** 2
            num += w * cm[i][j]
            den += w * (row_sums[i] * col_sums[j] / n)
    if den == 0.0:
        return 0.0
    return 1.0 - (num / den)


def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    num_classes: int = NUM_CLASSES,
) -> Dict[str, Any]:
    """Compute QWK, MAE, RMSE, Accuracy, Macro-F1, and per-class F1/Recall."""
    n = len(y_true)
    if n == 0:
        raise ValueError("Empty prediction sequence.")
    if len(y_pred) != n:
        raise ValueError(f"Length mismatch: y_true={n}, y_pred={len(y_pred)}")

    yt = [int(v) for v in y_true]
    yp = [int(v) for v in y_pred]
    cm = confusion_matrix(yt, yp, num_classes=num_classes)

    acc = sum(1 for a, b in zip(yt, yp) if a == b) / n
    mae = sum(abs(a - b) for a, b in zip(yt, yp)) / n
    rmse = math.sqrt(sum((a - b) ** 2 for a, b in zip(yt, yp)) / n)
    qwk = quadratic_weighted_kappa(yt, yp, num_classes=num_classes)

    per_class_f1: Dict[int, float] = {}
    per_class_recall: Dict[int, float] = {}
    present_f1s: List[float] = []
    for c in range(num_classes):
        tp = cm[c][c]
        support = sum(cm[c])
        pred_pos = sum(cm[r][c] for r in range(num_classes))
        rec = tp / support if support > 0 else 0.0
        prec = tp / pred_pos if pred_pos > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class_recall[c] = round(rec, 6)
        per_class_f1[c] = round(f1, 6)
        if support > 0:
            present_f1s.append(f1)

    macro_f1 = sum(present_f1s) / len(present_f1s) if present_f1s else 0.0

    return {
        "n": n,
        "qwk": round(qwk, 6),
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "accuracy": round(acc, 6),
        "macro_f1": round(macro_f1, 6),
        "per_class_f1": per_class_f1,
        "per_class_recall": per_class_recall,
        "confusion_matrix": cm,
    }


def metrics_from_confusion_matrix(cm: Sequence[Sequence[int]]) -> Dict[str, float]:
    """Recompute QWK, MAE, RMSE, Accuracy directly from a K x K confusion matrix."""
    k = len(cm)
    yt: List[int] = []
    yp: List[int] = []
    for i in range(k):
        for j in range(k):
            cnt = int(cm[i][j])
            yt.extend([i] * cnt)
            yp.extend([j] * cnt)
    m = compute_metrics(yt, yp, num_classes=k)
    return {key: m[key] for key in ("qwk", "mae", "rmse", "accuracy", "macro_f1")}


def assert_cm_matches_metrics(
    cm: Sequence[Sequence[int]],
    reported_metrics: Dict[str, Any],
    tol: float = 1e-4,
) -> None:
    """Guard against post-hoc checkpoint/inference bugs (e.g., thesis Figure 7.7).

    Raises AssertionError if the confusion matrix disagrees with reported metrics.
    """
    recomputed = metrics_from_confusion_matrix(cm)
    for key in ("qwk", "mae", "rmse", "accuracy"):
        if key in reported_metrics:
            diff = abs(recomputed[key] - float(reported_metrics[key]))
            if diff > tol:
                raise AssertionError(
                    f"Confusion matrix mismatch on '{key}': CM={recomputed[key]:.4f} "
                    f"vs reported={float(reported_metrics[key]):.4f} (diff={diff:.4f} > {tol}). "
                    f"Check checkpoint bias restoration or inference decoding!"
                )


def map_to_coarse_actfl(labels: Sequence[int]) -> List[int]:
    """Map 0..7 ACTFL labels to true 3 major bands: {0,1}->0, {2,3,4}->1, {5,6,7}->2."""
    return [COARSE_MAP[int(y)] for y in labels]


def aggregate_exam_level(oof_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate prompt-level continuous predictions to exam-level holistic scores.

    Each exam_id (Student_ID, Year, Test_type) has one holistic ACTFL score shared across
    its 1-4 prompts. Averaging continuous predictions across prompts evaluates operational
    placement accuracy at the exam sitting level.
    """
    by_exam: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in oof_rows:
        by_exam[str(r["exam_id"])].append(r)

    y_true_exam: List[int] = []
    y_pred_cont_exam: List[float] = []
    for exam_id in sorted(by_exam):
        grp = by_exam[exam_id]
        true_labels = {int(r["y_true"]) for r in grp}
        assert len(true_labels) == 1, f"Inconsistent true labels within exam {exam_id}: {true_labels}"
        y_true_exam.append(next(iter(true_labels)))
        y_pred_cont_exam.append(sum(float(r["y_pred_cont"]) for r in grp) / len(grp))

    y_pred_int_exam = clip_round_predictions(y_pred_cont_exam, num_classes=NUM_CLASSES)
    fine = compute_metrics(y_true_exam, y_pred_int_exam, num_classes=NUM_CLASSES)
    coarse = compute_metrics(
        map_to_coarse_actfl(y_true_exam),
        map_to_coarse_actfl(y_pred_int_exam),
        num_classes=3,
    )
    return {"fine_8class": fine, "coarse_3band": coarse}


def _mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    n = len(vals)
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / n
    return round(mean, 6), round(math.sqrt(var), 6)


def evaluate_oof_rows(
    oof_rows: Sequence[Dict[str, Any]],
    num_classes: int = NUM_CLASSES,
) -> Dict[str, Any]:
    """Compute fold-level mean±std, pooled OOF fine/coarse metrics, and exam-level metrics."""
    by_fold: Dict[int, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in oof_rows:
        by_fold[int(r["fold"])].append(r)

    fold_metrics_list: Dict[str, List[float]] = collections.defaultdict(list)
    per_fold_details: Dict[str, Any] = {}
    for f in sorted(by_fold):
        frows = by_fold[f]
        yt = [int(r["y_true"]) for r in frows]
        yp = [int(r["y_pred_int"]) for r in frows]
        fm = compute_metrics(yt, yp, num_classes=num_classes)
        assert_cm_matches_metrics(fm["confusion_matrix"], fm)
        per_fold_details[f"fold_{f}"] = {k: fm[k] for k in ("n", "qwk", "mae", "rmse", "accuracy", "macro_f1")}
        for k in ("qwk", "mae", "rmse", "accuracy", "macro_f1"):
            fold_metrics_list[k].append(fm[k])

    cv_summary = {}
    for k in ("qwk", "mae", "rmse", "accuracy", "macro_f1"):
        m, s = _mean_std(fold_metrics_list[k])
        cv_summary[k] = {"mean": m, "std": s}

    all_yt = [int(r["y_true"]) for r in oof_rows]
    all_yp = [int(r["y_pred_int"]) for r in oof_rows]
    pooled_fine = compute_metrics(all_yt, all_yp, num_classes=num_classes)
    assert_cm_matches_metrics(pooled_fine["confusion_matrix"], pooled_fine)

    pooled_coarse = compute_metrics(
        map_to_coarse_actfl(all_yt),
        map_to_coarse_actfl(all_yp),
        num_classes=3,
    )
    assert_cm_matches_metrics(pooled_coarse["confusion_matrix"], pooled_coarse)

    result: Dict[str, Any] = {
        "n_folds": len(by_fold),
        "cv_fold_mean_std": cv_summary,
        "per_fold": per_fold_details,
        "pooled_oof_fine_8class": pooled_fine,
        "pooled_oof_coarse_3band": pooled_coarse,
    }
    if all("exam_id" in r and r["exam_id"] for r in oof_rows):
        result["exam_level_oof"] = aggregate_exam_level(oof_rows)
    return result


def save_model_oof_and_metrics(
    model_name: str,
    oof_rows: Sequence[Dict[str, Any]],
    results_dir: Path = Path("results"),
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Save standardized OOF CSV and verified metrics JSON for a model."""
    oof_dir = results_dir / "oof"
    metrics_dir = results_dir / "metrics"
    oof_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    required_cols = ("essay_idx", "fold", "Student_ID", "exam_id", "y_true", "y_pred_cont", "y_pred_int")
    for r in oof_rows:
        for col in required_cols:
            if col not in r:
                raise KeyError(f"OOF row missing required column '{col}'")

    oof_path = oof_dir / f"{model_name}.csv"
    fieldnames = list(oof_rows[0].keys())
    with oof_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(oof_rows)

    summary = evaluate_oof_rows(oof_rows)
    summary["model_name"] = model_name
    if metadata:
        summary["metadata"] = metadata

    metrics_path = metrics_dir / f"{model_name}.json"
    metrics_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def paired_bootstrap_test(
    y_true: Sequence[int],
    pred_a: Sequence[int],
    pred_b: Sequence[int],
    metric: str = "qwk",
    n_boot: int = 10000,
    seed: int = 42,
    cluster_ids: Optional[Sequence[str]] = None,
    num_classes: int = NUM_CLASSES,
) -> Dict[str, float]:
    """Paired bootstrap significance test comparing model A vs model B (delta = A - B).

    If `cluster_ids` (e.g., Student_IDs) is provided, performs student-cluster bootstrap
    resampling to respect intra-student dependence across multi-prompt essays.
    Returns observed delta, 95% CI, and two-sided bootstrap p-value.
    """
    n = len(y_true)
    assert len(pred_a) == n and len(pred_b) == n
    rng = random.Random(seed)

    def _score(yt: Sequence[int], yp: Sequence[int]) -> float:
        if metric == "qwk":
            return quadratic_weighted_kappa(yt, yp, num_classes=num_classes)
        if metric == "mae":
            return sum(abs(a - b) for a, b in zip(yt, yp)) / len(yt)
        if metric == "rmse":
            return math.sqrt(sum((a - b) ** 2 for a, b in zip(yt, yp)) / len(yt))
        if metric == "accuracy":
            return sum(1 for a, b in zip(yt, yp) if a == b) / len(yt)
        raise ValueError(f"Unsupported metric: {metric}")

    score_a = _score(y_true, pred_a)
    score_b = _score(y_true, pred_b)
    obs_delta = score_a - score_b

    if cluster_ids is not None:
        clusters: Dict[str, List[int]] = collections.defaultdict(list)
        for idx, cid in enumerate(cluster_ids):
            clusters[str(cid)].append(idx)
        cluster_list = [clusters[k] for k in sorted(clusters)]
        n_clusters = len(cluster_list)
    else:
        cluster_list = None
        n_clusters = 0

    deltas: List[float] = []
    for _ in range(n_boot):
        if cluster_list is not None:
            idxs: List[int] = []
            for _c in range(n_clusters):
                idxs.extend(cluster_list[rng.randrange(n_clusters)])
        else:
            idxs = [rng.randrange(n) for _i in range(n)]
        yt_s = [y_true[i] for i in idxs]
        pa_s = [pred_a[i] for i in idxs]
        pb_s = [pred_b[i] for i in idxs]
        deltas.append(_score(yt_s, pa_s) - _score(yt_s, pb_s))

    deltas.sort()
    ci_low = deltas[int(0.025 * n_boot)]
    ci_high = deltas[int(0.975 * n_boot)]
    # Two-sided bootstrap p-value under shift-to-zero / percentile inversion
    p_le_zero = sum(1 for d in deltas if d <= 0.0) / n_boot
    p_ge_zero = sum(1 for d in deltas if d >= 0.0) / n_boot
    p_two_sided = min(1.0, 2.0 * min(p_le_zero, p_ge_zero))

    return {
        "metric": metric,
        "score_a": round(score_a, 6),
        "score_b": round(score_b, 6),
        "delta_a_minus_b": round(obs_delta, 6),
        "ci95_low": round(ci_low, 6),
        "ci95_high": round(ci_high, 6),
        "p_value_two_sided": round(p_two_sided, 6),
        "n_boot": n_boot,
        "clustered": cluster_ids is not None,
    }
