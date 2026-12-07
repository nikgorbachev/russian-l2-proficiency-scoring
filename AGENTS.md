# AGENTS.md — Repository & Article Iteration Context

This file preserves verified facts, known bugs, thesis-vs-code discrepancies, and workflow rules for agents working in `/Users/nikolay/UNIBO_current/russian-l2-proficiency-scoring`.

---

## 1. Project Overview & Branch Strategy

- **Topic:** Automated Essay Scoring (AES) for Russian as a Second Language (L2) under low-resource institutional conditions, comparing hand-crafted linguistic features, fine-tuned Transformers, and hybrid fusion with explicit ordinal regression heads (CORAL / CORN).
- **Primary Sources:**
  - Defended M.Sc. Thesis (UNIBO, 2026): `docs/Gorbachev_Nikolai_2026_Russian_AES_Thesis.pdf` (101 pp.; Nikolai Gorbachev; Supervisors: Prof. Fabio Tamburini, Prof. Mikhail Kopotev).
  - Experimental notebooks: `notebooks/01_preprocessing/` through `notebooks/07_visualizations/`.
  - Raw essays (`data/`) are **private / gitignored** due to Middlebury institutional privacy agreements. Never commit student essays or PII.
- **Branch & Iteration Plan:**
  - `articles` branch: Holds iterative article drafts in `articles/iteration-0/`, `articles/iteration-1/`, `articles/iteration-2/`.
  - `bugfix/iteration-0-thesis-fixed` branch: Integration branch for upgrading the thesis (`iteration-0`) experiments and manuscript to a bug-free, leak-free, publishable artifact via 6 sequential per-phase PR branches (see `articles/iteration-0/PHASE_PR_TRACKER.md`).
  - **Two target publication tracks:**
    - *Track A (NLP / ACL-BEA style):* Morphologically rich learner text, ordinal inductive bias (CORAL/CORN), multilingual (`xlm-roberta-base`) vs. Russian monolingual (`DeepPavlov/rubert-base-cased`), length confounding, hybrid fusion, significance tests.
    - *Track B (SLA / Language Assessment / Pedagogy):* Replacing ad-hoc grading rubrics with a transparent two-track institutional framework ("Evaluator" Transformer + "Tutor" explainable linguistic features) and exam-level holistic placement scoring.
  - **Local Raw Data & Future Corpora (Private — NEVER commit):**
    - Original Middlebury raw data & assessment spreadsheets: `/Users/nikolay/thesis/data/raw/` and `/Users/nikolay/thesis/data/assessment_csv/`.
    - Helsinki CEFR Russian vocabulary lists (`A1–C1`): `/Users/nikolay/thesis/drive-download-20260119T130830Z-1-001 (2)/new_vocab_{a1..c1}.txt`.
    - Extra multi-source corpora for `iteration-1`: `/Users/nikolay/thesis/RuFoLa corpus.csv` (2,130 rows), `documents (4).csv`, `sentences (3).csv`.
  - **`iteration-0`**: Bug-fixed, leak-free thesis compression (`articles/iteration-0/main.tex`, audit in `articles/iteration-0/ANALYSIS.md`, PR tracker in `articles/iteration-0/PHASE_PR_TRACKER.md`).
  - **`iteration-1`**: Expanded multi-source ground-truth dataset (e.g., Middlebury + RuFoLa) on an experiments branch (`updates`), written up in `articles/iteration-1/`.
  - **`iteration-2`**: 2026 model expansion (modern long-context encoders, LLMs zero/few-shot & LoRA+CORAL, and additional modern architectures), written up in `articles/iteration-2/`.

---

## 2. Verified Ground-Truth Dataset & Results (`N = 1,138`)

Always treat **`notebooks/` executed outputs** as ground truth over secondary summaries in `main.tex` or mismatched thesis tables.

### Dataset (`N = 1,138`, Middlebury Russian School 2017–2020, 8 ACTFL Classes)
- `0` Novice Mid: 36 (3.2%)
- `1` Novice High: 62 (5.4%)
- `2` Intermediate Low: 65 (5.7%)
- `3` Intermediate Mid: 349 (30.7%)
- `4` Intermediate High: 255 (22.4%)
- `5` Advanced Low: 214 (18.8%)
- `6` Advanced Mid: 138 (12.1%)
- `7` Advanced High: 19 (1.7%)
- **Note:** Novice Low and Superior do **not** exist in the dataset. True coarse ACTFL bands are Novice `{0,1}` (98, 8.6%), Intermediate `{2,3,4}` (669, 58.8%), Advanced `{5,6,7}` (371, 32.6%). Never repeat the thesis's occasional slips calling Label 0 "Novice Low", Label 7 "Superior", or coarse bands `0-2 / 3-5 / 6-7`.

### Verified 5-Fold Stratified CV Results (from `notebooks/` outputs)
| Model | Input | QWK | MAE | RMSE | Accuracy | Notebook |
|---|---|---:|---:|---:|---:|---|
| Dummy Mode | None | `0.0000 ± 0.0000` | `1.2917 ± 0.0049` | `1.7013 ± 0.0066` | — | `03_baselines/dummy_baselines.ipynb` |
| Dummy Mean | None | `0.0000 ± 0.0000` | `1.1916 ± 0.0035` | `1.5346 ± 0.0048` | — | `03_baselines/dummy_baselines.ipynb` |
| Dummy Median | None | `0.0000 ± 0.0000` | `1.1916 ± 0.0035` | `1.5346 ± 0.0048` | — | `03_baselines/dummy_baselines.ipynb` |
| Logistic Regression (CE) | 19 feats | `0.7129 ± 0.0113` | `0.7302 ± 0.0162` | `1.1007 ± 0.0157` | — | `03_baselines/cross-entropy_baseline.ipynb` |
| Linear Regression (OLS, MSE) | 19 feats | `0.7443 ± 0.0078` | `0.7278 ± 0.0253` | `0.9522 ± 0.0123` | — | `03_baselines/linear_regression_baseline.ipynb` |
| Linear Regression (OLS, MSE) | 24 feats | `0.7596 ± 0.0100` | `0.7077 ± 0.0257` | `0.9191 ± 0.0267` | — | `04_feature-based_models/linear_regressions_24_features.ipynb` |
| Feature-CORAL (linear head) | 24 feats | `0.7591 ± 0.0100` | `0.6678 ± 0.0316` | `0.9685 ± 0.0200` | — | `04_feature-based_models/coral_24_features.ipynb` |
| Feature-CORN (linear heads) | 24 feats | `0.7614 ± 0.0136` | `0.6722 ± 0.0317` | `0.9712 ± 0.0368` | — | `04_feature-based_models/corn_24_features.ipynb` |
| XLM-R + Linear Reg (MSE) | 512 tok | `0.8317 ± 0.0170` | `0.6046 ± 0.0394` | `0.8873 ± 0.0439` | `0.4780 ± 0.0236` | `05_deep_models/xlmr_lin_reg.ipynb` |
| XLM-R + Deep CORN | 512 tok | `0.8314 ± 0.0125` | `0.5791 ± 0.0336` | `0.8624 ± 0.0237` | `0.4973 ± 0.0330` | `05_deep_models/xlmr_corn.ipynb` |
| XLM-R + Cross-Entropy | 512 tok | `0.8476 ± 0.0140` | `0.5317 ± 0.0319` | `0.8122 ± 0.0449` | `0.5298 ± 0.0208` | `05_deep_models/xlmr_cross_entropy.ipynb` |
| **XLM-R + Deep CORAL** | 512 tok | **`0.8677 ± 0.0083`** | **`0.4956 ± 0.0155`** | **`0.7663 ± 0.0391`** | **`0.5466 ± 0.0110`** | `05_deep_models/xlmr_coral.ipynb` |
| Early Fusion (Concat+CORAL)* | 512+24 | `0.8350 ± 0.0223` | `0.5923 ± 0.0611` | `0.8723 ± 0.0616` | `0.4885 ± 0.0386` | `06_fusion/early_fusion_coral_coral.ipynb` |
| Late Fusion (Ensemble, α=0.95)* | Preds | `0.8609 ± 0.0099` | `0.5123 ± 0.0460` | `0.7891 ± 0.0466` | `0.5395 ± 0.0367` | `06_fusion/late_fusion_coral_corn.ipynb` |

*\*Fusion caveats: Early Fusion used `reduction='sum'` BCE instead of `CoralLoss()` (batch mean). Late Fusion re-trained Deep CORAL at `lr=2e-5` with `reduction='sum'` instead of reusing the `0.8677` (`lr=1e-5`, `CoralLoss()`) OOF predictions, and tuned `alpha` on the evaluation fold.*

### Verified 24 Features
- **19 Core (`computing_features.ipynb`):** `sent_len_tokens_mean`, `sent_len_tokens_max`, `token_len_chars_mean`, `token_len_chars_max`, `mattr` (w=50), `lexical_density`, `noun_ratio`, `verb_ratio`, `adj_ratio`, `pron_ratio`, `function_word_ratio`, `clauses_per_sentence`, `avg_tree_depth`, `ari`, `fres`, `smog` *(degenerate constant ~3.12)*, `cli`, `sp_rate`, `gr_rate`.
- **5 Lexical Profiling (`computing_additional_vocab_lists_features.ipynb`):** `ratio_a1`, `ratio_a2`, `ratio_b1`, `ratio_b2`, `ratio_c1` (disjoint Helsinki CEFR Russian vocabulary lists).

---

## 3. Critical Bugs & Traps — DO NOT PROPAGATE

0. **Raw Dataset Preparation Bugs Found in Original `N = 1,138` Preprocessing (FIXED in Phase 1):**
   - **84 `/TO STANDARDIZE/` near-duplicates:** 84/84 files in `/TO STANDARDIZE/` are near-duplicate copies (median text similarity 0.961) of essays already in `/Original_Writing/` for the exact same `(Student_ID, Year, Test_type, Prompt)`. Including them caused direct near-duplicate leakage across folds and artificially inflated rare tails (Novice Mid `21→36`, Advanced High `12→19`).
   - **6 `/Heritage students/` duplicates:** Belong to 2 students already in `/Original_Writing 2017/` (5/6 are 0.94–0.99 similarity copies).
   - **Multi-prompt exam structure & learner leakage:** Clean `/Original_Writing/` has 1,048 essays from only **235 unique `Student_ID`s** and **400 exam sittings** `(Student_ID, Year, Test_type)` (most students wrote 3–4 prompts per sitting sharing ONE holistic ACTFL exam score). Only 10/235 students appear in 2 years → always group strictly by **`Student_ID`** across all years via `StratifiedGroupKFold(n_splits=5)`.
   - **12 stub essays (`<10` words):** Short non-responses (3–9 words, mostly Prompt 3) inherited high holistic exam scores (e.g., 6 words labeled Advanced Low). Flag `is_stub` and evaluate cleanly (exclude stubs in primary modeling or report sensitivity).
   - **12 silently dropped exam scores:** Valid scores in 2017/2019 (`'1+'`, `'1-'`, `'1.5 +'`, `'1.9 +'`, `'1.9.'`, `'2+'`, `'2-'`, `'2.0.'`) mapped to `NaN` in the old `standardize_to_ordinal()`. Fixed in `src/data_prep.py`.

1. **Broken Confusion Matrix & Coarse Accuracy (Thesis Figs. 7.7–7.8 & Table 7.7):**
   - Figure 7.7 (228 essays) has actual metrics **Acc = 14.04%, QWK = 0.6380, MAE = 1.6140, RMSE = 1.9308** (bimodal collapse to Classes 0 and 7 — signature of zeroed/unloaded `coral_bias` after saving/reloading `XLMRCoralOrdinal`).
   - Figure 7.8 and Table 7.7's Coarse row (`Acc = 61.40%, QWK = 0.6180, MAE = 0.3904, RMSE = 0.6318`) were computed directly from that broken Figure 7.7 matrix!
   - **Rule:** Never cite `61%` coarse accuracy or Fig. 7.7's 0/7 collapse as true Deep CORAL behavior. Recompute OOF confusion matrices directly inside the CV loop (or verify `coral_bias` restoration and check that CM metrics match fold CV metrics!).
2. **Fabricated/Wrong Content in `articles/iteration-0/main.tex`:**
   - **Table 1 (`tab:feature`)** contains 3 unexecuted rows (`Feature-19 CORAL`, `Feature-19 CORN`, `Feature-24 CE`) and 4 wrong rows (`Feature-19 MSE/CE`, `Feature-24 MSE/CORAL`). Replace with verified notebook numbers only.
   - **No 2-layer MLP head:** `XLMRCoralOrdinal` uses a single linear `CoralLayer(768, 8)` (not a 2-layer MLP). `FeatureCORAL` and `FeatureCORN` also use single `nn.Linear` layers (not MLPs).
   - **No inner dev split / LR-BS grid search / class weighting:** Do not claim `{1e-5, 2e-5, 3e-5}` or `{8, 16}` tuning unless actually executed in `iteration-1`+.
   - **Exact inference & fusion rules:** CORAL & Feature-CORN predict `round(sum(probs))` (expected rank); Deep CORN uses `corn_label_from_logits` (0.5 threshold); Late Fusion uses weighted average of continuous expected ranks (`alpha * y_deep + (1-alpha) * y_feat`).
   - **Exact linear baselines:** Notebooks used `sklearn.linear_model.LinearRegression()` (OLS), NOT `Ridge`.
   - **Line 59:** Remove `WHAT ELSE???`; fix `scarsity` → `scarcity`.
3. **Citation Traps (Verify Before Citing):**
   - **CORAL:** Cao, Mirjalili, & Raschka (2020), *Pattern Recognition Letters*, 140:325–331 (NOT NeurIPS).
   - **CORN:** Shi, Cao, & Raschka (2023), *"Deep neural networks for rank-consistent ordinal regression based on conditional probabilities"*, *Pattern Recognition Letters*, 167:44–51 (arXiv:2111.08851, 2021) — NOT "Cao et al. 2020 NeurIPS" and NOT "Pattern Recognition 113:107809".
   - **LanguageTool:** Daniel Naber (NOT Eric Nyberg).
   - **ARI:** Senter & Smith (1967) (NOT Kolak et al. 1990).
   - **Wang et al. (2022):** Published at **NAACL 2022**, pp. 3418–3429 (prefer proceedings over arXiv).
   - **Rozovskaya & Roth (2019):** *TACL*, 7:1–17.
   - **`firoozi2023` in `main.tex`:** Placeholder prose note — replace with a verified bibliographic entry or remove.

---

## 4. Mandatory Methodological Upgrades for `iteration-1` and `iteration-2`

When implementing new experiments on the expanded dataset (`iteration-1`) and 2026 models (`iteration-2`), enforce all of the following:
1. **Zero learner leakage:** Use `StratifiedGroupKFold(n_splits=5)` grouped by `Student_ID`. Also track source/year/prompt metadata for cross-source or Leave-One-Prompt-Out analysis.
2. **Zero validation leakage:** Use an inner dev split (nested CV) for early stopping, LR selection, and Late Fusion $\alpha$ tuning; evaluate strictly on the untouched outer fold.
3. **Save OOF predictions for every model:** Compute confusion matrices, coarse 3-band metrics (`{0,1}`, `{2,3,4}`, `{5,6,7}`), Macro-F1, per-class F1, and **paired bootstrap significance tests** directly from saved OOF predictions (and assert CM metrics == logged CV metrics!).
4. **Resolve length confounding:** Add a length-only baseline, a `Feature-24 + Length` ablation, and report subword token-length statistics (% essays > 512 tokens).
5. **Required additional baselines (`iteration-1`):**
   - `LightGBM` / `CatBoost` on tabular features (non-linear feature baseline)
   - `TF-IDF (word + char n-grams) + Ridge / CORAL`
   - Russian monolingual Transformer (`DeepPavlov/rubert-base-cased` and/or `ai-forever/ruRoberta-large`) + `mDeBERTa-v3-base`
   - Fair Early Fusion (`CoralLoss()`, `lr=1e-5`) and fair Late Fusion (directly on saved OOF preds of best Deep CORAL + best Feature model)
6. **2026 expansion (`iteration-2`):** Long-context multilingual encoders (no 512 truncation), zero/few-shot rubric-prompted LLMs, and LoRA/QLoRA fine-tuned open-weight LLMs with a CORAL head (plus any user-specified architectures).
