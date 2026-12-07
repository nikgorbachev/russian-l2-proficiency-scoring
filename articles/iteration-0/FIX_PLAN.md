# Fix Plan: `bugfix/iteration-0-thesis-fixed` → Publishable `iteration-0`

**Branch:** `bugfix/iteration-0-thesis-fixed` (branched from `717072b`)  
**Goal:** Upgrade the exact `N = 1,138` Middlebury Russian L2 experiments from the thesis to a bug-free, leakage-free, reviewer-proof benchmark, regenerate all tables and figures programmatically from saved out-of-fold (OOF) predictions, and rewrite `articles/iteration-0/main.tex` into a clean, submission-ready manuscript.

> **Execution Note:** Because `data/` is gitignored and local hardware has no CUDA GPU, all notebook/module fixes will be written cleanly in this repo so you can execute the feature/deep notebooks on Google Colab (T4/L4/A100) and drop the generated `results/oof/*.csv` and summary JSONs back into the repo (no raw student essays committed!).

---

## Phase 1: Shared Data Splits, Leak-Free Protocol & Reusable Evaluation Harness

**Fixes:** Learner-level leakage (`StratifiedKFold` → `StratifiedGroupKFold`), validation leakage (no inner dev split), inconsistent fold definitions across notebooks, and manual/error-prone metric copying.

1. **`notebooks/01_preprocessing/reprocessing_updated_marks_scale.ipynb`**
   - Preserve `Student_ID`, `Year`, `Test_type` (`Entrance`/`Exit`), and `Prompt` (parsed from directory path) in the final modeling table (`training_data_with_meta.csv`, kept strictly in private `data/` / Drive).
   - Add a **Dataset Audit Cell** outputting:
     - Exact `N = 1,138`, unique `Student_ID` count, number of students with both Entrance & Exit essays, exact 8-class counts & true 3-band counts (`{0,1}`, `{2,3,4}`, `{5,6,7}`).
     - Token-length distribution under `xlm-roberta-base` (and `ruBERT`/`ruRoBERTa`) tokenizers: median, 95th percentile, max, and **exact % of essays exceeding 512 tokens** (overall and per ACTFL level).
   - Generate and save a **single canonical split file (`splits_5fold_group.csv`)** used by *every* notebook:
     - Outer 5-fold CV via `StratifiedGroupKFold(n_splits=5)` grouped by `Student_ID` (zero learner overlap between train and test folds!).
     - Within each outer training fold (80%), deterministic inner `StratifiedGroupKFold` / group-stratified split (~15% of outer train = inner `dev`, ~85% = inner `train`) for early stopping, hyperparameter selection, and Late Fusion $\alpha$ tuning.
     - *(Optional sensitivity check: also save standard essay-level `StratifiedKFold` indices so we can report the exact delta between essay-level vs. learner-grouped CV in an ablation footnote!)*

2. **New Shared Utility Module: `src/eval_utils.py`** (imported by all notebooks, Colab-compatible)
   - Unified metric calculator: `QWK`, `MAE`, `RMSE`, `Accuracy`, `Macro-F1`, per-class F1/Recall.
   - Unified **OOF prediction saver**: saves `results/oof/<model_name>.csv` (`essay_idx, fold, y_true, y_pred_cont, y_pred_int` + optional logits/probs) and `results/metrics/<model_name>.json` (`mean ± std` across folds + pooled OOF metrics).
   - Built-in **sanity assertion**: `assert_cm_matches_metrics()` — guarantees the confusion matrix metrics match logged CV metrics to `1e-4` (making a Figure 7.7-style bug impossible).
   - Unified **paired bootstrap significance test** (10,000 resamples on OOF predictions for QWK and MAE, returning 95% CIs and two-sided $p$-values).
   - Canonical **true ACTFL coarse mapper**: `{0,1} → 0 (Novice)`, `{2,3,4} → 1 (Intermediate)`, `{5,6,7} → 2 (Advanced)`.

---

## Phase 2: Fix Feature Pipeline, Baselines & Complete Tabular Matrix

**Fixes:** Length confounding, OLS-vs-Ridge mismatch, unexecuted Table 1 cells, missing non-linear tabular & TF-IDF baselines, degenerate `smog`, and garbled Dummy table.

3. **`notebooks/02_feature_extraction/computing_features.ipynb` & `computing_additional_vocab_lists_features.ipynb`**
   - Keep the exact 19 core + 5 Helsinki CEFR features (`ratio_a1..c1`), verify zero NaNs, and log the `smog` floor-effect diagnostic (zero variance ~3.12; drop or flag explicitly so `StandardScaler` behavior is documented).
   - Also export `raw_word_count` and `raw_char_count` in a separate column **strictly for the length-confounding ablation** (never included in the length-agnostic 19/24 feature sets).

4. **`notebooks/03_baselines/`** (all updated to use canonical `splits_5fold_group.csv` + `src/eval_utils.py`)
   - **`dummy_baselines.ipynb`**: Mode, Mean, Median predictors → export verified `mean ± std` for QWK, MAE, RMSE, Acc, Macro-F1 (fixes Thesis Table 7.2 garbling).
   - **`length_and_tfidf_baselines.ipynb` *(NEW)***:
     - **Length-Only Baseline** (`raw_word_count` + `Ridge` / `CORAL`) — quantifies pure volume signal.
     - **TF-IDF Baseline** (word 1–2 n-grams + char 3–5 n-grams, fitted inside each outer-train fold only + `RidgeCV` and `CORAL`) — separates bag-of-n-grams lexical signal from contextual Transformers.
   - **`cross-entropy_baseline.ipynb`** & **`linear_regression_baseline.ipynb`**:
     - Run on **both 19 features AND 24 features** so Table 1 is 100% symmetric (no missing or fabricated cells!).
     - Use proper L2-regularized `Ridge` (inner-dev tuned $\alpha$) AND log OLS if needed for thesis comparison; tune `LogisticRegression` $C$ on inner dev split.

5. **`notebooks/04_feature-based_models/`**
   - **`coral_24_features.ipynb`** & **`corn_24_features.ipynb`**:
     - Run cleanly on **19 features**, **24 features**, and **24 features + Length** (length ablation!).
     - Clarify architecture honestly: test both **Linear CORAL/CORN** (`nn.Linear`) and **2-layer MLP CORAL/CORN** (tuned on inner dev split) so we know whether non-linearity helps tabular ordinal heads.
     - Save learned CORAL thresholds (`b_0..b_6`) and CORN boundary weights per fold for Fig 2.
   - **`gbdt_tabular_baseline.ipynb` *(NEW)***:
     - `LightGBM` and/or `CatBoost` (regression + ordinal cumulative binary classifiers) on 24 features (and 24 + Length), tuned on inner dev split — resolves the reviewer objection that the `0.76` feature plateau was merely a linear-model limitation.

---

## Phase 3: Fix Deep Transformer Models & Add Russian Monolingual Backbone

**Fixes:** Validation leakage (checkpoint selection on test fold), missing Russian monolingual backbone, inconsistent LR/dropout documentation, and missing OOF saves.

6. **`notebooks/05_deep_models/`** (`xlmr_lin_reg.ipynb`, `xlmr_cross_entropy.ipynb`, `xlmr_coral.ipynb`, `xlmr_corn.ipynb` — optionally unified into a clean parameterized notebook `train_transformer_cv.ipynb` plus kept/updated per-head notebooks):
   - **Strict Nested Evaluation:** Train on inner-train (~68% of data), select best epoch (`load_best_model_at_end`, `metric_for_best_model="qwk"`) strictly on **inner-dev (~12%)**, then evaluate once on the untouched **outer-test fold (20%)** and save outer-test OOF predictions (`results/oof/`).
   - **Fix `XLMRCoralOrdinal` checkpointing & inference:**
     - Save OOF logits/predictions *directly in memory* during outer-test evaluation (and verify `state_dict` reload restores `coral.coral_bias` identically!).
     - Explicitly add/document dropout (`nn.Dropout(0.1)` before `CoralLayer`) and fix the misleading code comment in `compute_metrics` (`round(sum(probs))` expected rank vs. `sum(probs > 0.5)` — log both in an ablation so inference choice is 100% transparent!).
   - **Fair LR comparison:** Tune LR (`{1e-5, 2e-5}`) on inner dev (or use consistent `1e-5` / `2e-5` across heads as selected on inner dev) and report the exact chosen hyperparameters.
   - **Add Russian Monolingual Backbone (`rubert_or_ruroberta_cv.ipynb` *(NEW)*):**
     - Fine-tune **`DeepPavlov/rubert-base-cased`** and/or **`ai-forever/ruRoberta-large`** (plus optionally `microsoft/mdeberta-v3-base`) on the exact same folds with the same 4 heads (MSE, CE, CORAL, CORN).
     - Answers two crucial reviewer questions at once: (1) Does a Russian monolingual encoder beat multilingual XLM-R? (2) Does the CORAL ordinal advantage hold across different Transformer backbones?

---

## Phase 4: Fix Hybrid Fusion Experiments (Fair RQ3 Evaluation)

**Fixes:** `reduction='sum'` loss mismatch in Early Fusion, weaker `lr=2e-5` re-trained Deep CORAL in Late Fusion, and in-fold $\alpha$ leakage.

7. **`notebooks/06_fusion/early_fusion_coral_coral.ipynb`**
   - Replace custom `binary_cross_entropy_with_logits(..., reduction='sum')` with the **exact same `CoralLoss()` (batch mean)** and inner-dev-selected LR as standalone Deep CORAL.
   - Fit `StandardScaler` strictly on inner-train, transform inner-dev and outer-test.
   - Save outer-test OOF predictions.

8. **`notebooks/06_fusion/late_fusion_coral_corn.ipynb`**
   - **Zero re-training & zero leakage:** Load the saved inner-dev and outer-test OOF continuous predictions from the **actual best standalone Deep CORAL model** and **best Feature model** (`Feature-CORN` and/or `LightGBM`).
   - Grid-search $\alpha \in [0, 1]$ strictly on each fold's **inner-dev** predictions, then apply that $\alpha$ to the untouched **outer-test** predictions.
   - Also test ensembling the best Deep CORAL + TF-IDF or XLM-R + ruBERT/ruRoBERTa as a clean bonus diagnostic if desired.

---

## Phase 5: Bug-Proof Evaluation, Significance Testing & Publication Figures

**Fixes:** Broken Fig. 7.7 / Fig. 7.8 / Table 7.7, unverified qualitative outliers (Section 7.7.2), hand-typed bar chart values (`0.681` in Fig. 7.6), and zero figures in `main.tex`.

9. **`notebooks/07_visualizations/evaluate_and_plot_all.ipynb` *(NEW master script replacing ad-hoc hardcoded plots)***
   - Reads **all** `results/oof/*.csv` and `results/metrics/*.json` automatically (zero hardcoded numbers!).
   - Generates:
     - **Master LaTeX Tables** (auto-exported to `articles/iteration-0/tables/`): Dataset stats, Feature-based comparison (19 vs. 24 vs. 24+Length + GBDT + TF-IDF), Deep Transformer comparison (XLM-R + Russian monolingual × 4 heads), Fusion comparison, Coarse vs. Fine-grained table, and Paired Bootstrap Significance Table ($p$-values & 95% CIs).
     - **Fig 1:** Dataset ACTFL distribution & subword token-length histogram (marking the 512-token boundary).
     - **Fig 2:** Feature-CORAL learned non-equidistant thresholds ($b_0 \dots b_6$) + Feature-CORN boundary weight heatmap.
     - **Fig 3:** **Corrected** 8×8 OOF Confusion Matrix (asserted against exact CV QWK/MAE/Acc!) + **Corrected** 3-band Coarse Confusion Matrix (`{0,1}`, `{2,3,4}`, `{5,6,7}`).
     - **Fig 4:** Paradigm & Objective Leaderboard bar/dot plot with error bars (`± std`), auto-generated from saved metrics.
   - Exports **true OOF severe errors** ($|y_{\text{true}} - \hat{y}| \ge 2$) for qualitative error analysis (anonymized excerpts only, never committing full student essays).

---

## Phase 6: Rewrite `articles/iteration-0/main.tex` into a Submission-Ready Paper

**Fixes:** Every disalignment and publishability blocker from Part 2 of `ANALYSIS.md`.

10. **Template & Structure (`articles/iteration-0/main.tex` + `references.bib`)**
    - Switch from generic `article` to **ACL / BEA Workshop LaTeX style** (two-column, `acl.sty` / `natbib` + clean `references.bib`).
    - Proper NLP paper section order:
      1. Abstract
      2. Introduction (RQs + psychometric ordinal motivation)
      3. Related Work
      4. Dataset & Annotation Scheme (Table 1: 8-class + 3-band distribution, token lengths, single-rater/IRR note, learner-overlap handling)
      5. Methodology (Length-agnostic 24 features, Classic/Tabular/TF-IDF/Transformer backbones, MSE/CE/CORAL/CORN formulations, Exact inference & Fusion equations)
      6. Experimental Setup (5-fold `StratifiedGroupKFold` nested CV, exact hyperparameters, metrics, paired bootstrap tests, compute/reproducibility)
      7. Results (Auto-verified Tables with `mean ± std` + significance markers + Length-confounding ablation)
      8. Error Analysis & Learned Thresholds (Corrected 8×8 & 3-band confusion matrices, CORAL threshold spacing, verified qualitative error cases)
      9. Discussion (Ordinal advantage, stability-plasticity CORAL vs. CORN, feature redundancy vs. two-track deployment)
      10. Conclusion
      11. Limitations
      12. Ethics & Data Privacy Statement (mandatory for ACL/BEA with non-public learner corpora)
    - **Fix every single citation** in a verified `references.bib`:
      - `cao2020coral` (*Pattern Recognition Letters*, 140:325–331)
      - `shi2023corn` (*Pattern Recognition Letters*, 167:44–51; arXiv:2111.08851)
      - Remove placeholder `firoozi2023` (replace with verified citation or remove)
      - Fix `rozovskaya2019` (*TACL* 7:1–17), `wang2022bert` (NAACL 2022), `misgna2024`, `li2024`, `naber` (LanguageTool), `senter1967` (ARI)
      - Add `spacy`, `stanza`, `covington2010` (MATTR), `taghipour2016`, `attali2006`
    - Remove `WHAT ELSE???`, fix `scarsity` → `scarcity`, remove fabricated 2-layer MLP claim and unexecuted grid-search claims, and compile locally (`pdflatex`/`bibtex` or Overleaf-ready) to verify zero LaTeX warnings/undefined citations.
    - Once verified, merge the finalized article + verified tables/figures into the `articles` branch (note: git cannot create a branch literally named `articles/iteration-0` while a branch named `articles` already exists — keep `articles` as the article branch with folder `articles/iteration-0/`, or rename `articles` → `articles/main` first if you prefer branch-per-iteration).
