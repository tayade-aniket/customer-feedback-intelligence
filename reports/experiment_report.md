# Experiment Report — Customer Feedback Intelligence

**Date:** 2026-12-19  
**Random Seed:** `42`  
**Source Artifacts:** [`reports/metrics.json`](metrics.json), [`reports/topic_summary.json`](topic_summary.json), [`reports/leakage_audit.json`](leakage_audit.json), [`reports/ml_vs_llm_comparison.json`](ml_vs_llm_comparison.json)

---

## 1. Dataset Description

- **Dataset:** Women's Clothing E-Commerce Reviews (CC0 1.0 Public Domain).
- **Raw rows:** `23,486` across 11 columns (`Clothing ID`, `Age`, `Title`, `Review Text`, `Rating`, `Recommended IND`, `Positive Feedback Count`, `Division Name`, `Department Name`, `Class Name`, index column).
- **Missing `Review Text`:** `845` rows dropped.
- **Deduplication:** `7` exact normalized duplicate review texts removed prior to splitting (`0` conflicting labels).
- **Final clean dataset:** `22,634` unique non-empty reviews.
- **Label derivation from `Rating` (1–5 stars):**
  - `1–2` → `negative`
  - `3` → `neutral`
  - `4–5` → `positive`
- **Timestamps:** Not present in this dataset.

### Class Distribution (After Deduplication)

| Split | Negative | Neutral | Positive | Total |
| --- | ---: | ---: | ---: | ---: |
| Training (80%) | 1,895 | 2,258 | 13,954 | 18,107 |
| Held-out Test (20%) | 474 | 565 | 3,488 | 4,527 |
| **Total** | **2,369** | **2,823** | **17,442** | **22,634** |

Because `positive` accounts for **77.1%** of all reviews while `negative` is only **10.5%**, **Macro F1** is treated as the primary evaluation metric rather than Accuracy alone.

---

## 2. Train / Test Methodology & Leakage Prevention

1. Missing text removal and exact normalized deduplication were executed **before** splitting.
2. Stratified 80/20 split (`random_state=42`) preserved class ratios across `train.csv` and `test.csv`.
3. `Rating` and `Recommended IND` were strictly excluded from feature matrices.
4. Text cleaning and `TfidfVectorizer` ran inside a Scikit-learn `Pipeline`, so vocabulary and IDF statistics were fitted strictly on training folds/data.
5. Hyperparameter and preprocessing selection used **5-fold stratified cross-validation on the training set only**.
6. TF-IDF + NMF topic discovery was fitted strictly on `train.csv` (`18,107` reviews).
7. A separate `GroupShuffleSplit` by `Clothing ID` checked whether shared product IDs inflated metrics.

Full details are documented in [`reports/data_leakage_audit.md`](data_leakage_audit.md).

---

## 3. Model Configurations & 5-Fold CV Ablation (Training Set Only)

| Experiment | Punctuation | N-gram Range | Class Weight | `C` | CV Macro F1 (Mean ± Std) |
| --- | --- | --- | --- | ---: | ---: |
| `unigram_keep_punct_default_weight` | Kept | (1, 1) | None | 1.0 | `0.5788 ± 0.0079` |
| `bigram_keep_punct_default_weight` | Kept | (1, 2) | None | 1.0 | `0.5756 ± 0.0051` |
| **`bigram_keep_punct_balanced` (selected)** | **Kept** | **(1, 2)** | **`balanced`** | **1.0** | **`0.6368 ± 0.0076`** |
| `bigram_strip_punct_balanced` | Stripped | (1, 2) | `balanced` | 1.0 | `0.6357 ± 0.0077` |
| `bigram_keep_punct_balanced_c05` | Kept | (1, 2) | `balanced` | 0.5 | `0.6350 ± 0.0075` |

### Key Preprocessing & Imbalance Finding
- Adding `class_weight="balanced"` improved CV Macro F1 by **`+0.0612`** over unweighted bigrams (`0.5756` → `0.6368`).
- Keeping punctuation slightly outperformed stripping punctuation (`0.6368` vs `0.6357`).
- Standard stopwords were **not** removed in the sentiment pipeline so negation cues (`not`, `never`, `not flattering`) remained intact.

---

## 4. Held-Out Test Set Results (`tfidf-logreg-bigram_keep_punct_balanced`)

Evaluated once on the **4,527 unseen deduplicated test reviews**:

| Metric | Value |
| --- | ---: |
| **Accuracy** | `0.7935` |
| **Macro Precision** | `0.6031` |
| **Macro Recall** | `0.6512` |
| **Macro F1** | **`0.6217`** |
| **Weighted F1** | `0.8087` |
| Training time | `11.322 s` |
| Avg inference latency | `0.6930 ms / review` |

### Per-Class Breakdown

| Class | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| `negative` | `0.4991` | `0.5886` | `0.5402` | 474 |
| `neutral` | `0.3585` | `0.4956` | `0.4160` | 565 |
| `positive` | `0.9517` | `0.8696` | `0.9088` | 3,488 |

### Confusion Matrix (Rows = True, Cols = Predicted: `negative`, `neutral`, `positive`)

```text
          negative  neutral  positive
negative       279      161        34
neutral        165      280       120
positive       115      340      3033
```

### Group-Based Split Sanity Check (`Clothing ID`)
When all products in the test set (`4,440` reviews) were unseen during training:
- Macro F1: **`0.6385`** (vs `0.6217` on stratified split)
- Accuracy: **`0.8142`** (vs `0.7935`)
- Weighted F1: **`0.8258`** (vs `0.8087`)

This shows the classifier did **not** rely on memorizing product IDs.

---

## 5. Topic Modeling Results (TF-IDF + NMF on Training Set)

### Topic Count Comparison

| `k` | Mean UMass Coherence | Mean Pairwise Jaccard | Max Pairwise Jaccard | Reconstruction Error |
| ---: | ---: | ---: | ---: | ---: |
| 6 | `-2.3551` | `0.0359` | `0.1111` | — |
| **8 (selected)** | **`-2.3799`** | **`0.0188`** | **`0.0526`** | `131.4763` |
| 10 | `-2.5210` | `0.0188` | `0.1111` | — |

`k = 8` achieved the lowest maximum pairwise term overlap (`0.0526`), indicating minimal redundancy between discovered themes while remaining easy to inspect.

### Discovered Topics (`k = 8`, `18,107` Training Reviews)

| Topic | Auto-Label (Top 3 Terms) | Docs | Share | UMass Coherence | Key Terms |
| ---: | --- | ---: | ---: | ---: | --- |
| 0 | Fit / Look / Fabric | 2,871 | 15.86% | `-2.1104` | `fit, look, fabric, waist, petite, back, much, short, length, made` |
| 1 | Dress / Beautiful / Flattering | 3,117 | 17.21% | `-2.8457` | `dress, beautiful, flattering, down, dress down, perfect, slip, summer` |
| 2 | Jeans / Comfortable / Pants | 2,644 | 14.60% | `-2.0041` | `jeans, comfortable, pants, super, perfect, cute, fit, pair, soft, skinny` |
| 3 | True / True Size / Size | 1,252 | 6.91% | `-2.5201` | `true, true size, size, fits, fits true, fit true, runs true` |
| 4 | Top / Shirt / Cute | 2,835 | 15.66% | `-2.1910` | `top, shirt, cute, white, see, through, pretty` |
| 5 | Small / Large / Medium | 2,166 | 11.96% | `-1.8909` | `small, large, medium, runs, size, down, big` |
| 6 | Sweater / Color / Soft | 2,428 | 13.41% | `-2.6211` | `sweater, color, soft, beautiful, fall, warm, blue` |
| 7 | Compliments / Many / Many Compliments | 794 | 4.39% | `-2.8559` | `compliments, many, many compliments, received, received many, time, first` |

*Note:* NMF topics are unsupervised word-co-occurrence patterns, not ground-truth business categories. For example, Topic 4 surfaces sheer/see-through white tops (`white, see, through`), while Topic 5 groups sizing mismatches (`small, large, medium, runs, down, big`).

---

## 6. ML vs LLM Comparison (Balanced 60-Review Unseen Sample)

**Evaluation protocol:** `20` negative + `20` neutral + `20` positive reviews drawn randomly (`random_state=42`) from the unseen test set (`data/processed/manual_eval_sample.csv`).

| System | Status | Accuracy | Macro Precision | Macro Recall | Macro F1 | Invalid Outputs | Avg Latency / Review | Cost / Review |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **TF-IDF + Logistic Regression** | Completed | **`0.6833`** | **`0.6700`** | **`0.6833`** | **`0.6696`** | `0` | **`1.1812 ms`** | **`$0.000000`** |
| **Google Gemini (`gemini-3.5-flash-lite`)** | `skipped_no_api_key` | *Not measured* | *Not measured* | *Not measured* | *Not measured* | *Not measured* | *Not measured* | *Not measured* |

> **Honesty note:** No `LLM_API_KEY` was configured in this environment when `scripts/run_evaluation.py` ran. No LLM metrics, latency numbers, cost numbers, or qualitative comparison claims were fabricated. Once a Gemini API key is placed in `.env`, running `python scripts/run_evaluation.py` fills `reports/ml_vs_llm_comparison.json` using the exact same 60 reviews and records any invalid or ambiguous LLM predictions as `"invalid"`.

### Confusion Matrix — ML Baseline on 60-Review Balanced Sample

```text
          negative  neutral  positive
negative        13        5         2
neutral          7        9         4
positive         0        1        19
```

---

## 7. Error Analysis (Actual High-Confidence ML Failures)

Inspecting the highest-confidence misclassifications in `reports/metrics.json` reveals three recurring failure modes:

1. **Star-rating vs text mismatch (label noise):**
   - *"Great item and very feminine. can be dressed up or down and fits true to size."* → True: `neutral` (3 stars), Predicted: `positive` (`99.2%` confidence).
   - *"This lift weight cardigan is true to size, perfect for fall or spring..."* → True: `neutral` (3 stars), Predicted: `positive` (`94.1%` confidence).
   - Even a human reading only the text would likely label these positive, showing the ceiling imposed by star-rating proxy labels.
2. **Mixed praise followed by a deal-breaker flaw (bag-of-words limitation):**
   - *"I love this tank, it is so comfortable but it does have its flaws. it rolls up every time i walk..."* → True: `negative`, Predicted: `positive` (`93.0%` confidence).
   - TF-IDF weighted strong positive tokens (`love`, `comfortable`) higher than the negative complaint (`rolls up`, `bothersome`) because linear bag-of-words models do not model discourse structure ("but...").
3. **Neutral vs negative boundary ambiguity:**
   - *"I was very excited to get this but very disappointed once it arrived... cute design on the front but sadly it's going back."* → True: `neutral` (3 stars), Predicted: `negative` (`88.7%` confidence).
   - Conversely, strongly worded negative reviews containing polite compliments (`nice color and soft fabric... back it went`) are sometimes pulled toward `neutral` (`89.2%` confidence).

---

## 8. Cost & Latency Analysis

- **ML Classifier (`tfidf-logreg-bigram_keep_punct_balanced`):**
  - Training time: `11.32 s` on local CPU (`18,107` reviews).
  - Inference latency: `0.693 ms/review` batch test set (`1.181 ms/review` on the 60-row sample).
  - Marginal API cost: **`$0.00` per review** (runs completely locally).
- **LLM (`gemini-3.5-flash-lite`):**
  - Configured pricing metadata in `.env.example` (estimate only — actual billed rates should be checked in Google AI Studio): `$0.10 / 1M` input tokens and `$0.40 / 1M` output tokens.
  - Because live API execution was unavailable without a key, measured LLM latency and total API cost are **not reported** here.

---

## 9. Limitations & Final Engineering Recommendation

### Limitations
- Sentiment labels are proxies derived from 1–5 star ratings, not double-annotated text sentiment.
- The ML model struggles with sarcastic, mixed-sentiment, or contrast-heavy (`"love X, however Y broke"`) reviews (`neutral` F1 = `0.416`).
- No dates exist in the bundled dataset, so temporal drift and sentiment-trend evaluation require an external timestamped CSV.
- Live LLM comparison metrics remain pending until a Gemini API key is configured.

### Engineering Recommendation (Hybrid Workflow)
Even before measuring live LLM accuracy, the architectural trade-off for this application is clear:
1. **Use TF-IDF + Logistic Regression as the default bulk classifier** for high-volume review scoring: it is deterministic, fast (~0.7 ms/review), free per prediction, and easy to inspect (`top_terms_per_class`).
2. **Use the LLM selectively for structured summarization and nuanced qualitative inspection** on sampled batches (bounded by `max_sample_reviews_for_llm=40`), where bag-of-words models cannot synthesize readable complaints or cite verbatim evidence.
3. **Complete the pending 60-review benchmark** with a configured Gemini API key before deciding whether LLM classification accuracy on `neutral` and mixed-sentiment reviews justifies its extra latency and per-call cost.
