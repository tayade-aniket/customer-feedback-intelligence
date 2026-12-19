# Data Leakage Audit

**Dataset:** Women's Clothing E-Commerce Reviews (`data/raw/womens_clothing_reviews.csv`, CC0 Public Domain)  
**Machine-readable output:** [`reports/leakage_audit.json`](leakage_audit.json)  
**Audit script:** [`scripts/train_classifier.py`](../scripts/train_classifier.py)

---

## 1. Leakage Risks Investigated

I checked the dataset and modeling pipeline against ten common NLP data leakage risks before finalizing the model:

1. Exact duplicate reviews across training and testing splits.
2. Conflicting sentiment labels attached to identical review text.
3. Near-duplicate review text (shared opening phrasing).
4. Target labels or star ratings explicitly mentioned inside review text.
5. Non-text columns derived from the target (`Rating`, `Recommended IND`).
6. Fitting TF-IDF vectorization on the full dataset before splitting.
7. Oversampling or class balancing performed before splitting.
8. Topic models fitted using held-out test reviews.
9. Using test data for hyperparameter tuning or model selection.
10. Shared product identifiers (`Clothing ID`) across partitions and absence of timestamps.

---

## 2. Measured Audit Findings

| Check | Measured Result | Status / Action |
| --- | --- | --- |
| Total raw rows | `23,486` | Inspected |
| Missing `Review Text` rows | `845` (3.60%) | Dropped prior to splitting |
| Missing `Rating` rows | `0` | None found |
| Usable rows before deduplication | `22,641` | Inspected |
| Exact duplicate normalized review texts | `7` | Deduplicated **before** splitting (`22,634` rows remain) |
| Conflicting-label duplicate texts | `0` | Checked; pipeline still removes conflicting groups automatically if uploaded |
| Exact duplicates leaking into test in a naive random split | `0` | Measured for this specific seed; dedup still enforced so no seed can leak |
| Near-duplicate 60-character prefixes (after exact dedup) | `16` | Remaining minor limitation (documented below) |
| Explicit star-rating mentions in text (e.g., `"5 stars"`, `"1 star"`) | `46` (`0.20%`) | Low rate; retained because real customers write this naturally |
| Target-derived columns (`Rating`, `Recommended IND`) | Excluded | Never passed into `TfidfVectorizer` or `LogisticRegression` |
| Unique `Clothing ID` values | `1,177` | Inspected |
| `Clothing ID` overlap in stratified split | `467` (`81.08%` of test products also appear in train) | Tested separately with `GroupShuffleSplit` |
| Timestamp / date column present? | `No` | Chronological splitting is not possible for this dataset |

---

## 3. Corrections Applied

1. **Deduplication before splitting:** Normalized `Review Text` (lowercase, collapsed whitespace) is deduplicated strictly before calling `train_test_split`. Conflicting-label duplicate groups are dropped automatically if present.
2. **Feature isolation:** Only `Review Text` is passed into the classifier. `Rating` (used solely to derive the 3-class target label) and `Recommended IND` (strongly correlated with `Rating`) are excluded.
3. **Scikit-learn `Pipeline`:** Stateless text cleaning and stateful `TfidfVectorizer` live inside a single `Pipeline`, ensuring vocabulary and IDF weights are fitted strictly on training folds during 5-fold cross-validation and strictly on `train.csv` for final evaluation.
4. **No pre-split oversampling:** Class imbalance is handled inside `LogisticRegression` using `class_weight="balanced"`, which affects only the training loss inside each fold.
5. **Training-only topic modeling:** `scripts/run_topic_analysis.py` fits TF-IDF + NMF exclusively on `data/processed/train.csv`. The held-out test set is untouched.
6. **Training-only model selection:** All 5 configuration comparisons (unigram vs bigram, punctuation handling, `class_weight`, `C`) were selected using 5-fold stratified CV Macro F1 on `train.csv`. The held-out test set (`test.csv`, 4,527 rows) was evaluated once at the end.
7. **Group-split sanity check:** Because 81.08% of `Clothing ID`s in the stratified test set also appeared in train, I ran a separate `GroupShuffleSplit` by `Clothing ID`:
   - Stratified split test Macro F1: **`0.6217`** (Accuracy: **`0.7935`**)
   - Group split (unseen `Clothing ID`s) Macro F1: **`0.6385`** (Accuracy: **`0.8142`**, Weighted F1: **`0.8258`** — see `reports/metrics.json`)
   
   This indicates that shared product IDs did **not** cause inflated memorization in the TF-IDF baseline on this dataset.

---

## 4. Remaining Limitations

- **Near-duplicates:** 16 rows share an identical 60-character normalized prefix after exact deduplication (likely very short generic reviews or template openers like `"love this dress so much"`). Fuzzy deduplication (e.g., MinHash/cosine similarity) was not applied to keep the pipeline simple.
- **No timestamps:** Without review dates, time-based drift and chronological splitting cannot be tested.
- **Star-rating proxy labels:** Sentiment labels are derived from 1–5 star ratings (`1–2` negative, `3` neutral, `4–5` positive) rather than manual human annotation of text sentiment alone. Occasionally a customer writes mixed praise with a low rating or a complaint with 4 stars, introducing label noise.
- **Explicit star mentions (0.20%):** 46 reviews explicitly state a star count in the text. They remain in the corpus as realistic user input, though stripping them would be a minor cleanup option in future work.
