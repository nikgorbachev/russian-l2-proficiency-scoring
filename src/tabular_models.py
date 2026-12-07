"""Unified, leak-free Phase 2 baseline & tabular modeling suite (5-fold nested group CV).

Every model consumes canonical `data/processed/splits_5fold_group.csv`:
- Fits scalers, vectorizers, and weights strictly on `inner_train`.
- Tunes hyperparameters and early stopping strictly on `inner_dev` (maximizing QWK).
- Evaluates once on the untouched `outer_test` fold.
- Saves BOTH outer-test OOF (`results/oof/<name>.csv`) and inner-dev predictions
  (`results/oof_dev/<name>_dev.csv`) so Phase 4 Late Fusion can tune alpha with zero leakage.

Pure-Python Dummy & Length-Only Ridge baselines run anywhere (even without numpy/sklearn);
TF-IDF, Ridge/LogReg, PyTorch CORAL/CORN (Linear & MLP), and LightGBM/CatBoost run cleanly
in Google Colab or any Python environment with scikit-learn / torch / lightgbm installed.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.eval_utils import (
    NUM_CLASSES,
    clip_round_predictions,
    coral_logits_to_predictions,
    corn_logits_to_predictions,
    quadratic_weighted_kappa,
    save_model_oof_and_metrics,
)
from src.features import (
    CORE_19_FEATURES,
    EXTENDED_24_FEATURES,
    EXTENDED_24_PLUS_LENGTH,
    LENGTH_ONLY_FEATURES,
)


def load_splits_and_table(
    splits_path: Path,
    data_path: Path,
    exclude_stubs: bool = False,
) -> List[Dict[str, Any]]:
    """Join canonical splits with data/feature table on essay_idx (1-to-1 verified)."""
    with splits_path.open("r", encoding="utf-8") as f:
        split_rows = list(csv.DictReader(f))
    with data_path.open("r", encoding="utf-8") as f:
        data_rows = list(csv.DictReader(f))

    by_idx = {int(r["essay_idx"]): r for r in data_rows}
    merged: List[Dict[str, Any]] = []
    for sr in split_rows:
        idx = int(sr["essay_idx"])
        if exclude_stubs and int(sr["is_stub"]) == 1:
            continue
        if idx not in by_idx:
            raise KeyError(f"essay_idx={idx} missing from {data_path}")
        row = {**by_idx[idx], **sr}
        row["essay_idx"] = idx
        row["label"] = int(sr["label"])
        row["outer_fold"] = int(sr["outer_fold"])
        merged.append(row)
    return merged


def _save_dev_predictions(model_name: str, dev_rows: Sequence[Dict[str, Any]], results_dir: Path) -> None:
    if not dev_rows:
        return
    dev_dir = results_dir / "oof_dev"
    dev_dir.mkdir(parents=True, exist_ok=True)
    path = dev_dir / f"{model_name}_dev.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dev_rows[0].keys()))
        writer.writeheader()
        writer.writerows(dev_rows)


def _make_oof_row(rec: Dict[str, Any], fold: int, pred_cont: float, pred_int: int) -> Dict[str, Any]:
    return {
        "essay_idx": int(rec["essay_idx"]),
        "fold": int(fold),
        "Student_ID": str(rec["Student_ID"]),
        "exam_id": str(rec["exam_id"]),
        "y_true": int(rec["label"]),
        "y_pred_cont": round(float(pred_cont), 6),
        "y_pred_int": int(pred_int),
    }


# ---------------------------------------------------------------------------
# 1. Pure-Python Dummy Baselines (Mode, Mean, Median) — runs locally & Colab
# ---------------------------------------------------------------------------
def run_dummy_baselines(
    rows: Sequence[Dict[str, Any]],
    results_dir: Path = Path("results"),
    n_splits: int = 5,
    suffix: str = "",
) -> Dict[str, Any]:
    """Run Dummy Mode, Mean, and Median baselines on canonical 5-fold group splits."""
    oofs: Dict[str, List[Dict[str, Any]]] = {"dummy_mode": [], "dummy_mean": [], "dummy_median": []}
    for fold in range(n_splits):
        role_col = f"role_fold_{fold}"
        tr_y = [r["label"] for r in rows if r[role_col] in ("inner_train", "inner_dev")]
        te_rows = [r for r in rows if r[role_col] == "test"]

        counts = collections.Counter(tr_y)
        mode_val = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        mean_val = sum(tr_y) / len(tr_y)
        sorted_y = sorted(tr_y)
        mid = len(sorted_y) // 2
        median_val = sorted_y[mid] if len(sorted_y) % 2 == 1 else 0.5 * (sorted_y[mid - 1] + sorted_y[mid])

        mean_int = clip_round_predictions([mean_val])[0]
        median_int = clip_round_predictions([median_val])[0]

        for r in te_rows:
            oofs["dummy_mode"].append(_make_oof_row(r, fold, float(mode_val), int(mode_val)))
            oofs["dummy_mean"].append(_make_oof_row(r, fold, float(mean_val), mean_int))
            oofs["dummy_median"].append(_make_oof_row(r, fold, float(median_val), median_int))

    summaries = {}
    for name, oof_list in oofs.items():
        full_name = f"{name}{suffix}"
        summaries[full_name] = save_model_oof_and_metrics(
            full_name, oof_list, results_dir=results_dir, metadata={"family": "dummy"}
        )
    return summaries


# ---------------------------------------------------------------------------
# 2. Pure-Python Closed-Form Ridge (Length-Only Ablation — runs locally too!)
# ---------------------------------------------------------------------------
def _solve_linear_system(a: List[List[float]], b: List[float]) -> List[float]:
    """Gaussian elimination with partial pivoting for small d x d systems."""
    d = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(d):
        pivot = max(range(col, d), key=lambda r: abs(mat[r][col]))
        mat[col], mat[pivot] = mat[pivot], mat[col]
        denom = mat[col][col]
        if abs(denom) < 1e-12:
            denom = 1e-12
        for j in range(col, d + 1):
            mat[col][j] /= denom
        for r in range(d):
            if r == col:
                continue
            factor = mat[r][col]
            for j in range(col, d + 1):
                mat[r][j] -= factor * mat[col][j]
    return [mat[i][d] for i in range(d)]


def _fit_predict_ridge_pure(
    x_tr: List[List[float]],
    y_tr: List[float],
    x_eval: List[List[float]],
    alpha: float,
) -> List[float]:
    """Standardize on x_tr only, solve (X^T X + alpha I) w = X^T (y - y_mean), predict."""
    n = len(x_tr)
    d = len(x_tr[0])
    means = [sum(row[j] for row in x_tr) / n for j in range(d)]
    stds = [
        math.sqrt(sum((row[j] - means[j]) ** 2 for row in x_tr) / n) or 1.0
        for j in range(d)
    ]
    z_tr = [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in x_tr]
    z_ev = [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in x_eval]

    y_mean = sum(y_tr) / n
    y_c = [y - y_mean for y in y_tr]

    xtx = [[0.0] * d for _ in range(d)]
    xty = [0.0] * d
    for row, yc in zip(z_tr, y_c):
        for i in range(d):
            xty[i] += row[i] * yc
            for j in range(d):
                xtx[i][j] += row[i] * row[j]
    for i in range(d):
        xtx[i][i] += alpha

    w = _solve_linear_system(xtx, xty)
    return [y_mean + sum(w[j] * row[j] for j in range(d)) for row in z_ev]


def run_length_only_ridge_pure(
    rows: Sequence[Dict[str, Any]],
    results_dir: Path = Path("results"),
    n_splits: int = 5,
    alphas: Sequence[float] = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0),
    suffix: str = "",
) -> Dict[str, Any]:
    """Length-only baseline (word_count, char_count, log_word_count) via nested-CV Ridge."""
    model_name = f"length_only_ridge{suffix}"
    oof_rows: List[Dict[str, Any]] = []
    dev_rows: List[Dict[str, Any]] = []
    chosen_alphas: List[float] = []

    def _extract_len(r: Dict[str, Any]) -> List[float]:
        wc = float(r.get("raw_word_count", r["word_count"]))
        cc = float(r.get("raw_char_count", r["char_count"]))
        return [wc, cc, math.log1p(wc)]

    for fold in range(n_splits):
        role_col = f"role_fold_{fold}"
        tr = [r for r in rows if r[role_col] == "inner_train"]
        dev = [r for r in rows if r[role_col] == "inner_dev"]
        te = [r for r in rows if r[role_col] == "test"]

        x_tr = [_extract_len(r) for r in tr]
        y_tr = [float(r["label"]) for r in tr]
        x_dev = [_extract_len(r) for r in dev]
        y_dev = [r["label"] for r in dev]
        x_te = [_extract_len(r) for r in te]

        best_alpha = alphas[0]
        best_qwk = -1e9
        best_dev_cont: List[float] = []
        for a in alphas:
            p_cont = _fit_predict_ridge_pure(x_tr, y_tr, x_dev, alpha=a)
            p_int = clip_round_predictions(p_cont)
            q = quadratic_weighted_kappa(y_dev, p_int)
            if q > best_qwk:
                best_qwk = q
                best_alpha = a
                best_dev_cont = p_cont
        chosen_alphas.append(best_alpha)

        for r, pc, pi in zip(dev, best_dev_cont, clip_round_predictions(best_dev_cont)):
            dev_rows.append(_make_oof_row(r, fold, pc, pi))

        te_cont = _fit_predict_ridge_pure(x_tr, y_tr, x_te, alpha=best_alpha)
        for r, pc, pi in zip(te, te_cont, clip_round_predictions(te_cont)):
            oof_rows.append(_make_oof_row(r, fold, pc, pi))

    _save_dev_predictions(model_name, dev_rows, results_dir)
    return save_model_oof_and_metrics(
        model_name,
        oof_rows,
        results_dir=results_dir,
        metadata={"family": "length_ablation", "features": LENGTH_ONLY_FEATURES, "chosen_alphas": chosen_alphas},
    )


# ---------------------------------------------------------------------------
# 3. Scikit-Learn / PyTorch / GBDT Suites (Colab / Full Python Environment)
# ---------------------------------------------------------------------------
def _extract_matrix(rows: Sequence[Dict[str, Any]], feature_cols: Sequence[str]):
    import numpy as np

    return np.array([[float(r[c]) for c in feature_cols] for r in rows], dtype=np.float32)


def run_tfidf_baselines(
    rows: Sequence[Dict[str, Any]],
    results_dir: Path = Path("results"),
    n_splits: int = 5,
    suffix: str = "",
) -> Dict[str, Any]:
    """Word (1-2g) + Char_wb (3-5g) TF-IDF fitted strictly inside inner_train + Ridge & CORAL."""
    import numpy as np
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import FeatureUnion

    summaries: Dict[str, Any] = {}
    ridge_name = f"tfidf_word_char_ridge{suffix}"
    coral_name = f"tfidf_word_char_coral{suffix}"
    oof_ridge, dev_ridge = [], []
    oof_coral, dev_coral = [], []
    chosen_alphas = []

    for fold in range(n_splits):
        role_col = f"role_fold_{fold}"
        tr = [r for r in rows if r[role_col] == "inner_train"]
        dev = [r for r in rows if r[role_col] == "inner_dev"]
        te = [r for r in rows if r[role_col] == "test"]

        vec = FeatureUnion([
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=20000)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=30000)),
        ])
        x_tr = vec.fit_transform([r["text"] for r in tr])
        x_dev = vec.transform([r["text"] for r in dev])
        x_te = vec.transform([r["text"] for r in te])

        y_tr = np.array([r["label"] for r in tr], dtype=np.float32)
        y_dev = [r["label"] for r in dev]

        # A. TF-IDF + Ridge
        best_a, best_q, best_dev_p = 1.0, -1e9, None
        for a in (0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0):
            reg = Ridge(alpha=a, random_state=42)
            reg.fit(x_tr, y_tr)
            p_dev = reg.predict(x_dev).tolist()
            q = quadratic_weighted_kappa(y_dev, clip_round_predictions(p_dev))
            if q > best_q:
                best_q, best_a, best_dev_p = q, a, p_dev
        chosen_alphas.append(best_a)
        reg = Ridge(alpha=best_a, random_state=42).fit(x_tr, y_tr)
        p_te = reg.predict(x_te).tolist()

        for r, pc, pi in zip(dev, best_dev_p, clip_round_predictions(best_dev_p)):
            dev_ridge.append(_make_oof_row(r, fold, pc, pi))
        for r, pc, pi in zip(te, p_te, clip_round_predictions(p_te)):
            oof_ridge.append(_make_oof_row(r, fold, pc, pi))

        # B. TF-IDF + SVD(256) + PyTorch CORAL
        svd = TruncatedSVD(n_components=min(256, x_tr.shape[1] - 1), random_state=42)
        z_tr = svd.fit_transform(x_tr).astype(np.float32)
        z_dev = svd.transform(x_dev).astype(np.float32)
        z_te = svd.transform(x_te).astype(np.float32)

        dev_c, te_c, _ = _train_eval_torch_ordinal_fold(
            z_tr, [r["label"] for r in tr],
            z_dev, y_dev,
            z_te,
            head_type="coral",
            arch="linear",
            seed=42 + fold,
        )
        for r, pc, pi in zip(dev, dev_c, clip_round_predictions(dev_c)):
            dev_coral.append(_make_oof_row(r, fold, pc, pi))
        for r, pc, pi in zip(te, te_c, clip_round_predictions(te_c)):
            oof_coral.append(_make_oof_row(r, fold, pc, pi))

    _save_dev_predictions(ridge_name, dev_ridge, results_dir)
    _save_dev_predictions(coral_name, dev_coral, results_dir)
    summaries[ridge_name] = save_model_oof_and_metrics(
        ridge_name, oof_ridge, results_dir=results_dir, metadata={"family": "tfidf", "chosen_alphas": chosen_alphas}
    )
    summaries[coral_name] = save_model_oof_and_metrics(
        coral_name, oof_coral, results_dir=results_dir, metadata={"family": "tfidf_coral"}
    )
    return summaries


def run_linear_and_ce_baselines(
    rows: Sequence[Dict[str, Any]],
    feature_sets: Optional[Dict[str, List[str]]] = None,
    results_dir: Path = Path("results"),
    n_splits: int = 5,
    suffix: str = "",
) -> Dict[str, Any]:
    """Symmetric Ridge (L2) and Multinomial Logistic Regression (CE) across feature sets."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler

    if feature_sets is None:
        feature_sets = {
            "feat19": CORE_19_FEATURES,
            "feat24": EXTENDED_24_FEATURES,
            "feat24_plus_len": EXTENDED_24_PLUS_LENGTH,
        }

    summaries: Dict[str, Any] = {}
    for fs_name, cols in feature_sets.items():
        ridge_name = f"{fs_name}_ridge{suffix}"
        ce_name = f"{fs_name}_logreg_ce{suffix}"
        oof_r, dev_r, alphas_r = [], [], []
        oof_c, dev_c, cs_c = [], [], []

        for fold in range(n_splits):
            role_col = f"role_fold_{fold}"
            tr = [r for r in rows if r[role_col] == "inner_train"]
            dev = [r for r in rows if r[role_col] == "inner_dev"]
            te = [r for r in rows if r[role_col] == "test"]

            scaler = StandardScaler()
            x_tr = scaler.fit_transform(_extract_matrix(tr, cols))
            x_dev = scaler.transform(_extract_matrix(dev, cols))
            x_te = scaler.transform(_extract_matrix(te, cols))

            y_tr = np.array([r["label"] for r in tr], dtype=np.int64)
            y_dev = [r["label"] for r in dev]

            # Ridge (inner-dev tuned L2 alpha)
            best_a, best_q, best_dev_p = 1.0, -1e9, None
            for a in (0.01, 0.1, 1.0, 10.0, 50.0, 100.0, 500.0):
                m = Ridge(alpha=a, random_state=42).fit(x_tr, y_tr.astype(np.float32))
                p = m.predict(x_dev).tolist()
                q = quadratic_weighted_kappa(y_dev, clip_round_predictions(p))
                if q > best_q:
                    best_q, best_a, best_dev_p = q, a, p
            alphas_r.append(best_a)
            m_best = Ridge(alpha=best_a, random_state=42).fit(x_tr, y_tr.astype(np.float32))
            p_te = m_best.predict(x_te).tolist()
            for r, pc, pi in zip(dev, best_dev_p, clip_round_predictions(best_dev_p)):
                dev_r.append(_make_oof_row(r, fold, pc, pi))
            for r, pc, pi in zip(te, p_te, clip_round_predictions(p_te)):
                oof_r.append(_make_oof_row(r, fold, pc, pi))

            # Multinomial Logistic Regression (CE, inner-dev tuned C)
            best_c, best_qc, best_dev_cls, best_dev_exp = 1.0, -1e9, None, None
            for c_val in (0.01, 0.1, 0.5, 1.0, 5.0, 10.0):
                clf = LogisticRegression(C=c_val, solver="lbfgs", max_iter=2000, random_state=42)
                clf.fit(x_tr, y_tr)
                p_cls = clf.predict(x_dev).tolist()
                probs = clf.predict_proba(x_dev)
                classes = clf.classes_
                p_exp = (probs @ classes).tolist()
                q = quadratic_weighted_kappa(y_dev, p_cls)
                if q > best_qc:
                    best_qc, best_c, best_dev_cls, best_dev_exp = q, c_val, p_cls, p_exp
            cs_c.append(best_c)
            clf_best = LogisticRegression(C=best_c, solver="lbfgs", max_iter=2000, random_state=42).fit(x_tr, y_tr)
            te_cls = clf_best.predict(x_te).tolist()
            te_exp = (clf_best.predict_proba(x_te) @ clf_best.classes_).tolist()
            for r, pc, pi in zip(dev, best_dev_exp, best_dev_cls):
                dev_c.append(_make_oof_row(r, fold, pc, pi))
            for r, pc, pi in zip(te, te_exp, te_cls):
                oof_c.append(_make_oof_row(r, fold, pc, pi))

        _save_dev_predictions(ridge_name, dev_r, results_dir)
        _save_dev_predictions(ce_name, dev_c, results_dir)
        summaries[ridge_name] = save_model_oof_and_metrics(
            ridge_name, oof_r, results_dir=results_dir,
            metadata={"family": "ridge", "feature_set": fs_name, "n_features": len(cols), "chosen_alphas": alphas_r},
        )
        summaries[ce_name] = save_model_oof_and_metrics(
            ce_name, oof_c, results_dir=results_dir,
            metadata={"family": "logreg_ce", "feature_set": fs_name, "n_features": len(cols), "chosen_C": cs_c},
        )
    return summaries


def _train_eval_torch_ordinal_fold(
    x_tr,
    y_tr: Sequence[int],
    x_dev,
    y_dev: Sequence[int],
    x_te,
    head_type: str = "coral",
    arch: str = "linear",
    seed: int = 42,
    num_classes: int = NUM_CLASSES,
) -> Tuple[List[float], List[float], Dict[str, Any]]:
    """Train tabular CORAL or CORN (Linear or 2-layer MLP) with inner-dev tuning & early stopping."""
    import numpy as np
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)

    input_dim = x_tr.shape[1]
    num_tasks = num_classes - 1

    class TabularOrdinalNet(nn.Module):
        def __init__(self, d: int, hidden: int = 0, dropout: float = 0.2):
            super().__init__()
            if hidden > 0:
                self.backbone = nn.Sequential(
                    nn.Linear(d, hidden),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                )
                feat_dim = hidden
            else:
                self.backbone = nn.Identity()
                feat_dim = d

            if head_type == "coral":
                self.linear = nn.Linear(feat_dim, 1, bias=False)
                self.biases = nn.Parameter(torch.zeros(num_tasks))
            elif head_type == "corn":
                self.linear = nn.Linear(feat_dim, num_tasks, bias=True)
                self.biases = None
            else:
                raise ValueError(f"Unknown head_type={head_type}")

        def forward(self, x):
            h = self.backbone(x)
            if head_type == "coral":
                return self.linear(h) + self.biases
            return self.linear(h)

    x_tr_t = torch.tensor(x_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(list(y_tr), dtype=torch.long)
    x_dev_t = torch.tensor(x_dev, dtype=torch.float32)
    x_te_t = torch.tensor(x_te, dtype=torch.float32)

    levels = torch.arange(num_tasks, dtype=torch.long).unsqueeze(0)
    y_coral_targets = (y_tr_t.unsqueeze(1) > levels).float()

    def _loss_fn(logits):
        if head_type == "coral":
            return nn.functional.binary_cross_entropy_with_logits(logits, y_coral_targets, reduction="mean")
        # Conditional CORN loss over nested subsets S_k = {i : y_i >= k}
        total = 0.0
        active = 0
        for k in range(num_tasks):
            mask = y_tr_t >= k
            if mask.sum() == 0:
                continue
            target_k = (y_tr_t[mask] > k).float()
            total = total + nn.functional.binary_cross_entropy_with_logits(logits[mask, k], target_k, reduction="mean")
            active += 1
        return total / max(active, 1)

    def _decode(logits_np):
        if head_type == "coral":
            return coral_logits_to_predictions(logits_np.tolist(), mode="expected_rank")
        return corn_logits_to_predictions(logits_np.tolist(), mode="expected_rank")

    configs = (
        [(0, 0.01, 1e-4), (0, 0.05, 1e-3), (0, 0.01, 1e-2)]
        if arch == "linear"
        else [(32, 0.01, 1e-3), (64, 0.005, 1e-3), (64, 0.01, 1e-2)]
    )

    best_overall_qwk = -1e9
    best_dev_cont: List[float] = []
    best_te_cont: List[float] = []
    best_artifact: Dict[str, Any] = {}

    for hidden, lr, wd in configs:
        torch.manual_seed(seed)
        model = TabularOrdinalNet(input_dim, hidden=hidden)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

        best_ep_qwk = -1e9
        best_state = None
        stale = 0
        for _ep in range(400):
            model.train()
            opt.zero_grad()
            loss = _loss_fn(model(x_tr_t))
            loss.backward()
            opt.step()

            model.eval()
            with torch.no_grad():
                dev_logits = model(x_dev_t).numpy()
            _, dev_int = _decode(dev_logits)
            q = quadratic_weighted_kappa(y_dev, dev_int)
            if q > best_ep_qwk + 1e-5:
                best_ep_qwk = q
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= 40:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            dev_cont, dev_int = _decode(model(x_dev_t).numpy())
            te_cont, _ = _decode(model(x_te_t).numpy())
        q_final = quadratic_weighted_kappa(y_dev, dev_int)
        if q_final > best_overall_qwk:
            best_overall_qwk = q_final
            best_dev_cont = dev_cont
            best_te_cont = te_cont
            art: Dict[str, Any] = {"hidden": hidden, "lr": lr, "weight_decay": wd, "inner_dev_qwk": round(q_final, 4)}
            if arch == "linear":
                if head_type == "coral":
                    art["weights"] = model.linear.weight.detach().numpy().flatten().tolist()
                    art["biases"] = model.biases.detach().numpy().tolist()
                else:
                    art["weights"] = model.linear.weight.detach().numpy().tolist()
                    art["biases"] = model.linear.bias.detach().numpy().tolist()
            best_artifact = art

    return best_dev_cont, best_te_cont, best_artifact


def run_tabular_ordinal_models(
    rows: Sequence[Dict[str, Any]],
    feature_sets: Optional[Dict[str, List[str]]] = None,
    archs: Sequence[str] = ("linear", "mlp"),
    results_dir: Path = Path("results"),
    n_splits: int = 5,
    suffix: str = "",
) -> Dict[str, Any]:
    """Run symmetric Feature-CORAL & Feature-CORN (Linear and 2-layer MLP) + save weights."""
    from sklearn.preprocessing import StandardScaler

    if feature_sets is None:
        feature_sets = {
            "feat19": CORE_19_FEATURES,
            "feat24": EXTENDED_24_FEATURES,
            "feat24_plus_len": EXTENDED_24_PLUS_LENGTH,
        }

    summaries: Dict[str, Any] = {}
    weight_artifacts: Dict[str, Any] = {}

    for fs_name, cols in feature_sets.items():
        for head_type in ("coral", "corn"):
            for arch in archs:
                model_name = f"{fs_name}_{head_type}_{arch}{suffix}"
                oof_rows, dev_rows = [], []
                fold_arts = {}

                for fold in range(n_splits):
                    role_col = f"role_fold_{fold}"
                    tr = [r for r in rows if r[role_col] == "inner_train"]
                    dev = [r for r in rows if r[role_col] == "inner_dev"]
                    te = [r for r in rows if r[role_col] == "test"]

                    scaler = StandardScaler()
                    x_tr = scaler.fit_transform(_extract_matrix(tr, cols))
                    x_dev = scaler.transform(_extract_matrix(dev, cols))
                    x_te = scaler.transform(_extract_matrix(te, cols))

                    dev_cont, te_cont, art = _train_eval_torch_ordinal_fold(
                        x_tr, [r["label"] for r in tr],
                        x_dev, [r["label"] for r in dev],
                        x_te,
                        head_type=head_type,
                        arch=arch,
                        seed=42 + fold,
                    )
                    fold_arts[f"fold_{fold}"] = art
                    for r, pc, pi in zip(dev, dev_cont, clip_round_predictions(dev_cont)):
                        dev_rows.append(_make_oof_row(r, fold, pc, pi))
                    for r, pc, pi in zip(te, te_cont, clip_round_predictions(te_cont)):
                        oof_rows.append(_make_oof_row(r, fold, pc, pi))

                _save_dev_predictions(model_name, dev_rows, results_dir)
                summaries[model_name] = save_model_oof_and_metrics(
                    model_name,
                    oof_rows,
                    results_dir=results_dir,
                    metadata={"family": f"tabular_{head_type}", "arch": arch, "feature_set": fs_name, "n_features": len(cols)},
                )
                if arch == "linear":
                    weight_artifacts[model_name] = {"features": cols, "folds": fold_arts}

    art_path = results_dir / "artifacts" / f"tabular_ordinal_weights{suffix}.json"
    art_path.parent.mkdir(parents=True, exist_ok=True)
    art_path.write_text(json.dumps(weight_artifacts, indent=2) + "\n", encoding="utf-8")
    return summaries


def run_gbdt_baselines(
    rows: Sequence[Dict[str, Any]],
    feature_sets: Optional[Dict[str, List[str]]] = None,
    results_dir: Path = Path("results"),
    n_splits: int = 5,
    suffix: str = "",
) -> Dict[str, Any]:
    """Non-linear GBDT baselines: LightGBM Regressor + Cumulative Ordinal LightGBM (and CatBoost if available)."""
    import lightgbm as lgb
    import numpy as np

    if feature_sets is None:
        feature_sets = {
            "feat24": EXTENDED_24_FEATURES,
            "feat24_plus_len": EXTENDED_24_PLUS_LENGTH,
        }

    summaries: Dict[str, Any] = {}
    for fs_name, cols in feature_sets.items():
        reg_name = f"lgbm_reg_{fs_name}{suffix}"
        ord_name = f"lgbm_ordinal_{fs_name}{suffix}"
        oof_reg, dev_reg = [], []
        oof_ord, dev_ord = [], []

        for fold in range(n_splits):
            role_col = f"role_fold_{fold}"
            tr = [r for r in rows if r[role_col] == "inner_train"]
            dev = [r for r in rows if r[role_col] == "inner_dev"]
            te = [r for r in rows if r[role_col] == "test"]

            x_tr = _extract_matrix(tr, cols)
            x_dev = _extract_matrix(dev, cols)
            x_te = _extract_matrix(te, cols)
            y_tr = np.array([r["label"] for r in tr], dtype=np.int64)
            y_dev = np.array([r["label"] for r in dev], dtype=np.int64)

            # A. LightGBM Regressor tuned on inner_dev
            best_q, best_dev_p, best_model = -1e9, None, None
            for depth, lr in ((3, 0.05), (4, 0.05), (5, 0.03)):
                m = lgb.LGBMRegressor(
                    n_estimators=500,
                    learning_rate=lr,
                    max_depth=depth,
                    num_leaves=min(2**depth - 1, 15),
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=1.0,
                    random_state=42 + fold,
                    verbose=-1,
                )
                m.fit(
                    x_tr, y_tr.astype(np.float32),
                    eval_set=[(x_dev, y_dev.astype(np.float32))],
                    callbacks=[lgb.early_stopping(30, verbose=False)],
                )
                p = m.predict(x_dev).tolist()
                q = quadratic_weighted_kappa(y_dev.tolist(), clip_round_predictions(p))
                if q > best_q:
                    best_q, best_dev_p, best_model = q, p, m
            p_te = best_model.predict(x_te).tolist()
            for r, pc, pi in zip(dev, best_dev_p, clip_round_predictions(best_dev_p)):
                dev_reg.append(_make_oof_row(r, fold, pc, pi))
            for r, pc, pi in zip(te, p_te, clip_round_predictions(p_te)):
                oof_reg.append(_make_oof_row(r, fold, pc, pi))

            # B. Cumulative Ordinal LightGBM (K-1 binary classifiers P(y > k))
            dev_cum = np.zeros(len(dev), dtype=np.float64)
            te_cum = np.zeros(len(te), dtype=np.float64)
            for k in range(NUM_CLASSES - 1):
                yk_tr = (y_tr > k).astype(np.int64)
                yk_dev = (y_dev > k).astype(np.int64)
                clf = lgb.LGBMClassifier(
                    n_estimators=500,
                    learning_rate=0.05,
                    max_depth=4,
                    num_leaves=15,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=1.0,
                    random_state=42 + fold * 10 + k,
                    verbose=-1,
                )
                clf.fit(
                    x_tr, yk_tr,
                    eval_set=[(x_dev, yk_dev)],
                    callbacks=[lgb.early_stopping(30, verbose=False)],
                )
                dev_cum += clf.predict_proba(x_dev)[:, 1]
                te_cum += clf.predict_proba(x_te)[:, 1]

            for r, pc, pi in zip(dev, dev_cum.tolist(), clip_round_predictions(dev_cum.tolist())):
                dev_ord.append(_make_oof_row(r, fold, pc, pi))
            for r, pc, pi in zip(te, te_cum.tolist(), clip_round_predictions(te_cum.tolist())):
                oof_ord.append(_make_oof_row(r, fold, pc, pi))

        _save_dev_predictions(reg_name, dev_reg, results_dir)
        _save_dev_predictions(ord_name, dev_ord, results_dir)
        summaries[reg_name] = save_model_oof_and_metrics(
            reg_name, oof_reg, results_dir=results_dir,
            metadata={"family": "gbdt_reg", "feature_set": fs_name, "n_features": len(cols)},
        )
        summaries[ord_name] = save_model_oof_and_metrics(
            ord_name, oof_ord, results_dir=results_dir,
            metadata={"family": "gbdt_ordinal", "feature_set": fs_name, "n_features": len(cols)},
        )
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 pure-Python baselines locally.")
    parser.add_argument("--splits", type=Path, default=Path("data/processed/splits_5fold_group.csv"))
    parser.add_argument("--data", type=Path, default=Path("data/processed/training_data_clean.csv"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--exclude-stubs", action="store_true")
    args = parser.parse_args()

    suffix = "_no_stubs" if args.exclude_stubs else ""
    rows = load_splits_and_table(args.splits, args.data, exclude_stubs=args.exclude_stubs)
    dummy_res = run_dummy_baselines(rows, results_dir=args.results_dir, suffix=suffix)
    len_res = run_length_only_ridge_pure(rows, results_dir=args.results_dir, suffix=suffix)

    print(f"Completed Phase 2 local baselines on N={len(rows)} essays (exclude_stubs={args.exclude_stubs}):")
    all_res = {**dummy_res, len_res["model_name"]: len_res}
    for name, res in all_res.items():
        cv = res["cv_fold_mean_std"]
        exam = res["exam_level_oof"]["fine_8class"]
        coarse = res["pooled_oof_coarse_3band"]
        print(
            f"  {name:<26} | QWK={cv['qwk']['mean']:.4f}±{cv['qwk']['std']:.4f} "
            f"| MAE={cv['mae']['mean']:.4f}±{cv['mae']['std']:.4f} "
            f"| RMSE={cv['rmse']['mean']:.4f} | CoarseAcc={coarse['accuracy']:.4f} "
            f"| ExamQWK={exam['qwk']:.4f}"
        )


if __name__ == "__main__":
    main()
