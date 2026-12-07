# Audit of Thesis & `iteration-0` Article Draft

**Date:** December 7, 2026  
**Scope:**
- **Thesis PDF:** `docs/Gorbachev_Nikolai_2026_Russian_AES_Thesis.pdf` (101 pages)
- **Article Draft:** `articles/iteration-0/main.tex` (201 lines)
- **Ground-Truth Code/Outputs:** `notebooks/01_preprocessing/` through `notebooks/07_visualizations/`

---

## Executive Summary

1. **Is the thesis coherent and worth compressing into an article?**  
   **Yes — the core research story is solid, original, and publishable** (e.g., ACL/BEA Workshop, LREC-COLING, RANLP, or *Assessing Writing* / *Russian Language Journal*). An authentic institutional Russian L2 learner corpus ($N=1{,}138$, 8 ACTFL-aligned ordinal levels), a clear 3-RQ experimental arc (Feature vs. Transformer, Nominal/Metric vs. Ordinal, Hybrid Fusion), and a strong empirical headline (`XLM-RoBERTa + CORAL`: **QWK = 0.8677 ± 0.0083**, **MAE = 0.4956 ± 0.0155**) form a genuine contribution.
2. **Are there major flaws or missing pieces in the thesis?**  
   **Yes — one critical bug and several methodological gaps must be addressed before publication:**
   - **Critical Bug (Figure 7.7, Figure 7.8, Table 7.7):** The 8-class confusion matrix in Figure 7.7 (which shows severe bimodal collapse to Classes 0 and 7 — the exact behavior you remembered as *"putting essays in the lowest or highest tiers"*) **does NOT come from your working 0.868 QWK Deep CORAL model**. Its actual numbers yield **14.04% accuracy, 0.6380 QWK, 1.6140 MAE** (vs. Deep CORAL's verified 5-fold CV **54.66% accuracy, 0.8677 QWK, 0.4956 MAE**). It exhibits the exact mathematical signature of a post-hoc checkpoint reloading / zeroed `coral_bias` inference bug. Figure 7.8 and Table 7.7's coarse-grained 61.4% accuracy were computed directly from that broken matrix.
   - **Confounded Hybrid Fusion Experiments:** Both Early Fusion and Late Fusion notebooks used different loss scaling (`reduction='sum'`) and, in Late Fusion, re-trained Deep CORAL with a worse learning rate (`2e-5` instead of `1e-5`), rather than fusing the standalone `0.8677` Deep CORAL model. Thus, the negative result for RQ3 ("Redundancy Hypothesis") is currently confounded by implementation differences.
   - **Key Methodological Gaps Reviewers Will Flag:** (a) Learner-level leakage across folds (same student in entrance + exit essays via `StratifiedKFold` instead of `StratifiedGroupKFold`); (b) checkpoint early-stopping and late-fusion $\alpha$ selected directly on the evaluation fold (no inner dev split / nested CV); (c) **Length-confounding** between feature models (explicitly stripped of essay length) and XLM-R (implicitly length-aware up to 512 tokens); (d) missing key baselines (Russian monolingual encoder like `ruBERT`/`ruRoBERTa`, non-linear tabular model like `LightGBM`/`CatBoost`, TF-IDF text baseline, length-only ablation); and (e) no statistical significance tests.
3. **Is `articles/iteration-0/main.tex` publishable as-is, and does it align with the thesis?**  
   **No — it is not publishable yet and has major factual disalignments with the thesis:**
   - **Table 1 (`tab:feature`) contains fabricated/wrong numbers** (3 rows that were never run in the thesis/notebooks, and 4 rows with wrong values — even flipping the thesis's 19-feature MSE > CE finding!).
   - **Fabricated architecture claim:** Claims Deep CORAL uses a "two-layer MLP before the ordinal output" (false — it uses a single linear `CoralLayer`).
   - **Fabricated hyperparameter search & split claims:** Claims inner dev splits per fold, LR grid `{1e-5, 2e-5, 3e-5}`, batch size grid `{8, 16}`, and class-weighting experiments — none of which were performed.
   - **Draft artifacts & hallucinated references:** Literal `WHAT ELSE???` placeholder (line 59), typo (`scarsity`), wrong venues/authors for `CORAL` and `CORN` (claims NeurIPS 2020; CORN is completely hallucinated), `firoozi2023` is a prose note instead of a citation, zero figures, no `± std` or RMSE, inverted section order (results inside Section 4 before Experimental Setup in Section 5), and generic `article` class instead of a venue template.

---

## Part 1: Verified Ground Truth (Notebooks vs. Thesis vs. `main.tex`)

Every metric below was verified directly from the saved cell outputs in `notebooks/`.

### 1.1 Dataset Distribution (`N = 1,138`, 8 Observed ACTFL Sublevels)

| Model Label | ACTFL Level | Count | Share | True Major Band |
|---:|---|---:|---:|---|
| 0 | Novice Mid | 36 | 3.2% *(thesis: 3.1%)* | Novice (98; 8.6%) |
| 1 | Novice High | 62 | 5.4% | Novice |
| 2 | Intermediate Low | 65 | 5.7% | Intermediate (669; 58.8%) |
| 3 | Intermediate Mid | 349 | 30.7% | Intermediate |
| 4 | Intermediate High | 255 | 22.4% | Intermediate |
| 5 | Advanced Low | 214 | 18.8% | Advanced (371; 32.6%) |
| 6 | Advanced Mid | 138 | 12.1% | Advanced |
| 7 | Advanced High | 19 | 1.7% | Advanced |
| **Total** | | **1,138** | **100%** | |

*(Note: Novice Low and Superior do not exist in the corpus. The thesis repeatedly slips and calls Label 0 "Novice Low", Label 4 "Intermediate Mid", and Label 7 "Superior".)*

### 1.2 Master Model Results Comparison (5-Fold Stratified CV)

| Model Configuration | Notebook Ground Truth (Mean ± Std) | Thesis PDF (Ch. 7) | `main.tex` (`iteration-0`) | Discrepancies |
|---|---|---|---|---|
| **Dummy Mode** | QWK `0.0000` · MAE `1.2917 ± 0.0049` · RMSE `1.7013 ± 0.0066` | Table 7.2: MAE `1.535` | *Omitted* | Thesis Table 7.2 garbled Mode/Median/Mean MAE & RMSE |
| **Dummy Mean** | QWK `0.0000` · MAE `1.1916 ± 0.0035` · RMSE `1.5346 ± 0.0048` | Table 7.2: MAE `1.192` | *Omitted* | Matches Mean MAE |
| **Dummy Median** | QWK `0.0000` · MAE `1.1916 ± 0.0035` · RMSE `1.5346 ± 0.0048` | Table 7.2: MAE `1.292` | *Omitted* | Thesis put Mode's MAE (`1.292`) into Median |
| **LogReg (19 Feats, CE)** | QWK `0.7129 ± 0.0113` · MAE `0.7302 ± 0.0162` · RMSE `1.1007 ± 0.0157` | `0.713 / 0.730 / 1.101` | `0.748 / 0.690` | **`main.tex` WRONG** (and reverses MSE > CE!) |
| **LinReg (19 Feats, MSE)** | QWK `0.7443 ± 0.0078` · MAE `0.7278 ± 0.0253` · RMSE `0.9522 ± 0.0123` | `0.744 / 0.728 / 0.952` *(Fig 7.6 says `0.681`!)* | `0.742 / 0.701` | **`main.tex` WRONG**; Notebook uses OLS, not Ridge; Fig 7.6 wrong |
| **Feature-19 CORAL** | *Never run* | *Never run* | `0.756 / 0.678` | **Fabricated in `main.tex`** |
| **Feature-19 CORN** | *Never run* | *Never run* | `0.761 / 0.672` | **Fabricated in `main.tex`** |
| **LinReg (24 Feats, MSE)** | QWK `0.7596 ± 0.0100` · MAE `0.7077 ± 0.0257` · RMSE `0.9191 ± 0.0267` | `0.760 / 0.708 / 0.919` | `0.746 / 0.695` | **`main.tex` WRONG**; Notebook uses OLS, not Ridge |
| **Feature-24 CE** | *Never run* | *Never run* | `0.752 / 0.683` | **Fabricated in `main.tex`** |
| **Feature-CORAL (24 Feats)** | QWK `0.7591 ± 0.0100` · MAE `0.6678 ± 0.0316` · RMSE `0.9685 ± 0.0200` | `0.759 / 0.668 / 0.980` | `0.758 / 0.670` | Minor rounding in `main.tex`; Thesis RMSE `0.980` ≠ `0.969` |
| **Feature-CORN (24 Feats)** | QWK `0.7614 ± 0.0136` · MAE `0.6722 ± 0.0317` · RMSE `0.9712 ± 0.0368` | `0.761 / 0.672 / 0.991` | `0.761 / 0.672` | Thesis RMSE `0.991` ≠ `0.971` |
| **XLM-R + LinReg (MSE)** | QWK `0.8317 ± 0.0170` · MAE `0.6046 ± 0.0394` · RMSE `0.8873 ± 0.0439` · Acc `0.4780` | `0.832 / 0.605 / 0.887 / 0.478` | `0.832 / 0.605` | Matches |
| **XLM-R + Deep CORN** | QWK `0.8314 ± 0.0125` · MAE `0.5791 ± 0.0336` · RMSE `0.8624 ± 0.0237` · Acc `0.4973` | `0.831 / 0.579 / 0.862 / 0.497` | `0.831 / 0.579` | Matches |
| **XLM-R + Cross-Entropy** | QWK `0.8476 ± 0.0140` · MAE `0.5317 ± 0.0319` · RMSE `0.8122 ± 0.0449` · Acc `0.5298` | `0.848 / 0.532 / 0.812 / 0.530` | `0.848 / 0.532` | Matches |
| **XLM-R + Deep CORAL** | QWK **`0.8677 ± 0.0083`** · MAE **`0.4956 ± 0.0155`** · RMSE **`0.7663 ± 0.0391`** · Acc **`0.5466`** | **`0.868 / 0.496 / 0.766 / 0.547`** | **`0.868 / 0.496`** | Matches numbers (but `main.tex` wrongly claims 2-layer MLP head) |
| **Early Fusion (Concat+CORAL)** | QWK `0.8350 ± 0.0223` · MAE `0.5923 ± 0.0611` · RMSE `0.8723 ± 0.0616` · Acc `0.4885` | `0.835 / 0.592 / 0.893` | QWK `0.835` only | Confounded loss (`reduction='sum'`); Thesis RMSE `0.893` ≠ `0.872` |
| **Late Fusion (Ensemble)** | QWK `0.8609 ± 0.0099` · MAE `0.5123 ± 0.0460` · RMSE `0.7891 ± 0.0466` · Acc `0.5395` · $\alpha=0.95$ | `0.861 / 0.519 / 0.845` | QWK `0.861` only | Confounded (`lr=2e-5` + `reduction='sum'` re-run, in-fold $\alpha$); Thesis MAE/RMSE wrong |

---

## Part 2: Deep Audit of the Thesis (`docs/Gorbachev_Nikolai_2026_Russian_AES_Thesis.pdf`)

### 2.1 What Is Strong (Keep & Emphasize in the Article)
- **Clear, real-world problem framing:** Authentic institutional Russian L2 essays ($N=1{,}138$, Middlebury Language Schools, 2017–2020), genuine learner errors that cannot be trivially synthesized, open-source reproducible pipeline.
- **Strong psychometric motivation:** Contrast between nominal CE (ignores ordinal distance), metric MSE (assumes equal spacing across ACTFL sublevels), and cumulative ordinal objectives (CORAL / CORN).
- **Thoughtful length-agnostic feature design (Ch. 4):** Deliberately excludes raw token/character counts, uses MATTR instead of TTR, uses disjoint Helsinki CEFR vocabulary lists (A1–C1), and verifies $|r| < 0.3$ against essay length.
- **Compelling empirical insights:**
  - Deep CORAL (`0.868 QWK / 0.496 MAE`) beats all feature baselines (`+0.107 QWK`), Deep MSE (`+0.036 QWK, -0.109 MAE`), and Deep CE (`+0.020 QWK, -0.036 MAE`).
  - **Shared-weight CORAL vs. independent-head CORN** cleanly illustrates the bias–variance trade-off under low data: with 24 features, CORN's extra flexibility marginally helps (`0.761` vs `0.759`) and reveals level-specific feature shifts (Fig. 7.3); with a 768-d Transformer, CORN fragments rare tails (`0.831`) while CORAL's shared projection regularizes the encoder (`0.868`).
  - **Learned CORAL threshold plot (Fig. 7.2)** visually demonstrates non-equidistant spacing on the latent proficiency scale.
  - **Two-track practical framing** ("Evaluator" = Deep CORAL for placement; "Tutor" = Feature-based model for formative diagnostic feedback) directly resolves the accuracy vs. interpretability tension.

### 2.2 Critical Bug: Confusion Matrix (Fig. 7.7) & Coarse-Grained Analysis (Table 7.7 / Fig. 7.8)
This is the single most important finding of the audit.

- **Exact recomputation of Figure 7.7** (228 essays, p. 80):
  - **Accuracy = 14.04%** (32 / 228) — vs. Deep CORAL's true 5-fold CV Accuracy of **54.66% ± 1.10%** (every fold was ~53–56%!).
  - **QWK = 0.6380** — vs. Deep CORAL's true 5-fold CV QWK of **0.8677 ± 0.0083** (every fold was 0.8585–0.8806!).
  - **MAE = 1.6140**, **RMSE = 1.9308** — vs. Deep CORAL's true MAE **0.4956 ± 0.0155**, RMSE **0.7663 ± 0.0391**.
- **Exact recomputation of Figure 7.8** (p. 82):
  - Directly aggregates Figure 7.7 using the true ACTFL mapping `{0,1} → Novice (20)`, `{2,3,4} → Intermediate (134)`, `{5,6,7} → Advanced (74)` (contradicting the thesis text on p. 82, which mistakenly wrote `0–2 / 3–5 / 6–7`!).
  - Yields `Acc = 0.6140, QWK = 0.6180, MAE = 0.3904, RMSE = 0.6318` — matching Table 7.7's Coarse row to **4 decimal places**!
  - Meanwhile, Table 7.7's Fine-Grained row (`Acc 0.5175, QWK 0.8335, MAE 0.5482, RMSE 0.8609`) matches **neither** Table 7.5 nor Figure 7.7.
- **Root cause diagnosis:** Look at Figure 7.7's pattern: 100% of Class 1 and 76.9% of Class 2 are predicted as **0**; 88.1% of Class 5 and 96.4% of Class 6 are predicted as **7**; Class 3 scatters evenly across `0–7`. In CORAL (`logits = w^T h + b_k`), if the saved `XLMRCoralOrdinal` checkpoint was reloaded without its learned `coral_bias` vector (so `b_k ≈ 0` for all `k`), any negative `w^T h` collapses all 7 sigmoids toward 0 (predicting `0`), any positive `w^T h` pushes all 7 sigmoids toward 1 (predicting `7`), and only `w^T h ≈ 0` (middle classes 3–4) produces intermediate sums.
- **Consequence:**
  1. Your impression that *"even the best classifiers tended to put essays in the lowest or highest tiers, rarely in the middle"* was caused by this broken plot — **not** by your actual 0.868 QWK Deep CORAL model!
  2. The real 3-class coarse accuracy of the 0.868 QWK Deep CORAL model is almost certainly **~80–85%+**, not 61.4%.
  3. The qualitative error cases in Section 7.7.2 (`True 3 → Pred 7`, `True 4/5 → Pred 7`, `True 2/3 → Pred 0`) were sampled from those same broken predictions and must be re-verified from true out-of-fold predictions before putting them in a paper.

### 2.3 Methodological & Experimental Gaps (What Peer Reviewers Will Challenge)

| Severity | Issue | Why Reviewers Care | Recommended Fix |
|---|---|---|---|
| **High** | **Length confounding between paradigms** | Feature models explicitly exclude essay length (Ch. 4.2.1), whereas XLM-R implicitly sees essay length up to 512 tokens. Reviewers will argue part of the +0.107 QWK gap is just essay length. | Add (a) Length-only baseline, (b) Feature-24 + Length ablation, and (c) report token-length distribution & % of essays truncated at 512 tokens. |
| **High** | **Learner-level data leakage** | Same student can appear in both train and val (Entrance + Exit essays) under essay-level `StratifiedKFold`. | Switch to `StratifiedGroupKFold(n_splits=5)` grouped by `Student_ID` (already created in preprocessing!). |
| **High** | **Validation leakage (no inner dev split)** | Early stopping (`load_best_model_at_end`, `metric_for_best_model="qwk"`) and Late Fusion $\alpha$ grid search happen directly on the evaluation fold. | Use nested CV (e.g., 5 outer folds; 10–15% inner stratified-group dev split for early stopping & $\alpha$). |
| **High** | **Confounded Fusion implementation** | Early Fusion uses `reduction='sum'` instead of `CoralLoss()` (batch mean); Late Fusion re-trains Deep CORAL at `lr=2e-5` with `reduction='sum'` instead of ensembling the `0.8677` (`lr=1e-5`) model. | Re-run Early Fusion with identical `CoralLoss()` + `lr=1e-5`; run Late Fusion directly on saved OOF predictions of the best Deep CORAL + Feature-CORN models with inner-fold $\alpha$ tuning. |
| **High** | **Missing Russian monolingual & tabular baselines** | Only `xlm-roberta-base` was tested (no `ruBERT` / `ruRoBERTa` / `mDeBERTa-v3`), and only linear models were tested on the 24 features (no `LightGBM`/`CatBoost`/true MLP, no `TF-IDF + Ridge`). | Add at minimum: `DeepPavlov/rubert-base-cased` or `ai-forever/ruRoberta-large`, `LightGBM`/`CatBoost` on 24 features, and `TF-IDF (word+char) + Ridge/CORAL`. |
| **Medium** | **No statistical significance tests** | Differences like Deep CORAL (`0.868`) vs. Deep CE (`0.848`) or Feature-CORN (`0.761`) vs. LinReg-24 (`0.760`) lack $p$-values / confidence intervals. | Run paired bootstrap resampling (e.g., 10,000 resamples) or permutation tests on out-of-fold predictions for QWK and MAE. |
| **Medium** | **Code vs. Thesis descriptions** | Thesis says "Ridge Regression" (code used unregularized OLS `LinearRegression`), "MLP" for Feature-CORAL/CORN (code used single `nn.Linear`), "Dropout p=0.1 before CORAL head" (absent in `XLMRCoralOrdinal`), `N=1,126` on p. 92 (elsewhere `1,138`), RMSE typos in Tables 7.4/7.6. | Align every text claim strictly with actual code and report `mean ± std` in all tables. |
| **Medium** | **No Macro-F1 / per-class metrics or IRR** | Imbalanced tails (Class 0 = 36, Class 7 = 19) need Macro-F1 / per-class recall. Also clarify whether essays were single-rated or double-rated (human IRR). | Report Macro-F1 and per-class F1/recall; explicitly state human rating protocol / single-rater caveat. |
| **Low** | **Feature pipeline caveats & thesis bib errors** | `SMOG` has zero variance (constant ~3.12); English `textstat` formulas applied raw to Cyrillic; Thesis Bib `[13]` (ARI), `[18]` (LanguageTool → Eric Nyberg instead of Daniel Naber), `[21]` (CORN volume/year) have errors. | Drop or note `SMOG` degeneracy; verify every single citation against primary sources. |

---

## Part 3: Audit of `articles/iteration-0/main.tex`

### 3.1 Direct Factual Disalignments Between `main.tex` and the Thesis
1. **Table 1 (`tab:feature`, lines 71–89) is factually broken:**
   - Lists `Feature-19 CORAL (0.756 / 0.678)`, `Feature-19 CORN (0.761 / 0.672)`, and `Feature-24 CE (0.752 / 0.683)` — **none of these 3 experiments exist in the thesis or notebooks**.
   - Misreports 4 experiments that *do* exist: `Feature-19 MSE` (`0.742/0.701` vs. true `0.744/0.728`), `Feature-19 CE` (`0.748/0.690` vs. true `0.713/0.730` — flipping MSE > CE!), `Feature-24 MSE` (`0.746/0.695` vs. true `0.760/0.708`), and `Feature-24 CORAL` (`0.758/0.670` vs. true `0.759/0.668`).
   - Introduces `Feature-24` in Table 1 without ever explaining the 5 added Helsinki CEFR vocabulary profiling features in the text!
2. **Fabricated "Two-Layer MLP" Deep CORAL head (line 92 & Table 2 caption):** Claims *"a deeper CORAL head with a two-layer MLP before the ordinal output"*. Neither the thesis nor `xlmr_coral.ipynb` uses an MLP — it is a single linear `CoralLayer(768, 8)`.
3. **Fabricated hyperparameter search & dev-split protocol (lines 56 & 120):** Claims inner dev splits per fold, LR grid `{1e-5, 2e-5, 3e-5}`, batch size grid `{8, 16}`, and preliminary class-weighting experiments. None of these were done.
4. **Wrong CORAL inference rule (line 118):** Claims ordinal heads recover labels *"by thresholding at 0.5"*. In reality, CORAL (and Feature-CORN) sum continuous cumulative probabilities and round (`round(sum(probs))`); only Deep CORN (`corn_label_from_logits`) thresholds at 0.5.
5. **Wrong Late Fusion mechanism (line 113):** Claims Late Fusion averages *"predicted label distributions or ordinal probabilities"*. In reality, it takes a weighted average of continuous expected ranks ($\alpha \hat{y}_{\text{deep}} + (1-\alpha)\hat{y}_{\text{feat}}$, $\alpha = 0.95$).
6. **Repeats the broken 61% coarse accuracy (line 125):** Inherits the artifact from the broken Figure 7.7/7.8 matrix.
7. **Drops key thesis content & disclosures:** Omits Dummy Baselines, RMSE, Accuracy, `± std` (despite line 118 claiming *"We report mean and standard deviation across folds"*), learned CORAL threshold analysis, length-agnostic feature motivation, and the learner-level train/val overlap disclosure.

### 3.2 Publishability Blockers in `main.tex`
- **Line 59:** Unfinished draft note `WHAT ELSE???` left in the text.
- **Line 26:** Typo `scarsity` → `scarcity`.
- **Hallucinated / broken references (lines 148–199):**
  - `\bibitem{coral}`: Wrong venue (`NeurIPS` instead of *Pattern Recognition Letters*, 140:325–331, 2020).
  - `\bibitem{corn}`: Completely hallucinated (`Cao et al. 2020, A label-wise representation for ordinal regression, NeurIPS` — actual paper is **Shi, Cao, & Raschka, 2023**, *"Deep neural networks for rank-consistent ordinal regression based on conditional probabilities"*, *Pattern Recognition Letters*, 167:44–51; arXiv:2111.08851).
  - `\bibitem{firoozi2023}`: Literally a prose summary sentence (`Language models in automated essay scoring, focusing on transformer models in languages like Turkish.`) instead of a real paper citation.
  - `\bibitem{rozovskaya2019}`: Missing venue (*TACL*, 7:1–17, 2019).
  - `\bibitem{wang2022bert}`: Cites arXiv instead of published NAACL 2022 proceedings.
  - `\bibitem{misgna2024}`, `\bibitem{li2024}`: Incomplete bibliographic details.
  - Missing references for `spaCy`, `Stanza`, `LanguageTool`, `MATTR` (Covington & McFall 2010), `Taghipour & Ng (2016)`, `Attali & Burstein (2006)`.
- **Structure & presentation:**
  - Generic `\documentclass[11pt]{article}` rather than ACL (`acl.sty`) or target venue template.
  - **Zero figures** (badly needs class distribution, learned CORAL thresholds, and a corrected confusion matrix).
  - **Inverted flow:** Results appear inside Section 4 ("Model Families") *before* Section 5 ("Experimental Setup").
  - **No Ethics / Data Privacy Statement** (mandatory for ACL/BEA, especially for non-public student essays).
  - **No reproducibility details** (seeds, hardware, library versions, exact feature list, code availability).

---

## Part 4: Actionable Roadmap Across Your 3 Iterations

### `iteration-0` (Clean, Faithful Compression of Current Thesis)
- Fix all factual disalignments in `articles/iteration-0/main.tex` so every table, metric, architecture, and training protocol matches the verified notebooks/thesis 100%.
- Remove `WHAT ELSE???`, fix typos, fix all broken/hallucinated citations, reorder sections (Method → Setup → Results → Error Analysis → Discussion), include `± std` and RMSE, and add an Ethics/Privacy section.
- **Crucial fix before sharing/submitting `iteration-0`:** Re-generate the **true** out-of-fold 8×8 confusion matrix and true 3-band coarse metrics for Deep CORAL (fixing the `coral_bias`/checkpoint bug), OR temporarily drop the broken 61% figure until re-run. Include the dataset distribution table and the CORAL learned-threshold plot.

### `iteration-1` (Expanded Ground-Truth Dataset — `updates` Branch → `articles/iteration-1/`)
This is the ideal place to eliminate every methodological reviewer objection:
1. **Data merging protocol:** Explicitly document source provenance, rubric/scale alignment (ACTFL/CEFR/internal), deduplication, and add a **cross-source / per-source breakdown** (train on combined, evaluate overall and per source; optionally Leave-One-Source-Out).
2. **Leakage-free evaluation:** Switch to **`StratifiedGroupKFold` grouped by `Student_ID`** + **nested inner dev split** (for early stopping and Late Fusion $\alpha$ tuning). Add Leave-One-Prompt-Out or Leave-One-Year-Out diagnostic if metadata allows.
3. **Close the baseline & confounding gaps:**
   - **Length ablation:** Length-only baseline + `Feature-24 + Length` vs. length-blind `Feature-24` + report token-length distribution & % truncated at 512 tokens.
   - **Tabular & text baselines:** `LightGBM`/`CatBoost` (on 24 features) + `TF-IDF (word+char) + Ridge/CORAL`.
   - **Russian monolingual encoder:** `DeepPavlov/rubert-base-cased` and/or `ai-forever/ruRoberta-large` (plus `mDeBERTa-v3-base`) with the same 4 heads (MSE, CE, CORAL, CORN).
4. **Fair Fusion re-run:** Use identical `CoralLoss()` (batch mean) and `lr=1e-5` in Early Fusion; run Late Fusion directly on saved OOF predictions of the standalone best Deep CORAL + best Feature model with inner-fold $\alpha$ tuning.
5. **Statistical rigor:** Paired bootstrap / permutation significance tests on OOF QWK & MAE, plus Macro-F1, per-class F1, true OOF confusion matrix, and true 3-band coarse accuracy.

### `iteration-2` (2026 Model Landscape — `articles/iteration-2/`)
1. **Modern long-context & multilingual encoders (no 512-token truncation):** e.g., EuroBERT / ModernBERT-multilingual / BGE-M3 / Qwen-embedding + CORAL head.
2. **LLMs (Prompted & Fine-Tuned):**
   - Zero-shot & few-shot rubric-guided scoring with frontier/open LLMs (comparing consistency, ordinal error, cost, and institutional data-privacy trade-offs).
   - LoRA/QLoRA fine-tuned open-weight LLMs (e.g., Qwen / Gemma / Llama) with a **CORAL ordinal head** vs. generative label prediction — testing whether the "Ordinal Advantage" scales to 2026 LLM backbones.
3. **Additional 2026 architectures ("jev-like"?):** Clarify exact target family (e.g., JEPA-style latent-embedding models, Jina long-context encoders, or similar) before locking the experimental matrix.
