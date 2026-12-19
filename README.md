# Customer Feedback Intelligence

An end-to-end NLP and Generative AI web application that analyzes customer reviews using **traditional ML sentiment classification**, **unsupervised NMF topic modeling**, and **structured LLM feedback summarization** — served through a **FastAPI** backend and an interactive **Streamlit** dashboard.

This project deliberately separates three sources of truth across both the API and UI:
- **Dataset facts** (counts, duplicates, ratings, verbatim quotes).
- **ML / NLP outputs** (TF-IDF + Logistic Regression predictions, NMF topics).
- **LLM interpretations** (Gemini structured summaries and recommendations, never presented as verified customer facts).

---

## 1. Business Problem

Businesses collect thousands of product reviews and service comments. Reading them manually is slow and makes it hard to quantify overall sentiment, spot recurring product defects, or turn raw feedback into concrete follow-ups.

## 2. Solution Overview

Customer Feedback Intelligence accepts any customer-review CSV and provides:
1. Automated dataset validation (column mapping, missing text, exact duplicates, label imbalance).
2. A trained **TF-IDF + Logistic Regression** sentiment classifier (`negative` / `neutral` / `positive`) with class probabilities.
3. Unsupervised **TF-IDF + NMF** topic discovery with coherence, term redundancy checks, and representative customer quotes.
4. Optional **Google Gemini API** structured summarization with Pydantic JSON validation and verbatim evidence citations.
5. An honest **ML vs LLM evaluation workflow** built on the same balanced unseen test sample.
6. A multi-page **Streamlit + Plotly** analytics dashboard backed by **FastAPI**.

---

## 3. Screenshots

### Feedback Overview Dashboard
![Feedback Overview Dashboard](screenshots/dashboard_overview.png)

### Topic Explorer (TF-IDF + NMF)
![Topic Explorer](screenshots/topic_explorer.png)

*(Both screenshots were captured directly from the live local Streamlit app connected to the FastAPI backend.)*

---

## 4. Key Features

- **Flexible CSV Upload & Validation:** Works with arbitrary column names; maps review text, optional rating/sentiment label, and optional date column.
- **Exploratory Data Analysis Notebook:** `notebooks/01_customer_feedback_eda.ipynb` (executed with embedded charts and observations).
- **Data Leakage Audit:** Quantifies duplicate texts, conflicting labels, star mentions, and `Clothing ID` overlap in `reports/data_leakage_audit.md`.
- **Traditional ML Pipeline:** Scikit-learn `Pipeline` with 5-fold stratified CV ablation on training data only, class weighting, and persisted artifact.
- **Unsupervised Topic Discovery:** Compares `k ∈ {6, 8, 10}` using UMass coherence and pairwise Jaccard overlap before saving `k = 8`.
- **Structured LLM Summaries:** Single-provider integration (`google-genai` SDK) returning Pydantic-validated JSON (`overall_summary`, `positive_themes`, `negative_themes`, `suggested_actions`, `supporting_examples`).
- **ML vs LLM Benchmark Harness:** Evaluates both systems on the same 60-review balanced unseen sample and records invalid LLM outputs honestly as `"invalid"`.
- **Automated Tests:** 30 Pytest tests covering preprocessing, validation, ML model, NMF topics, mocked LLM calls, and FastAPI endpoints (no paid API key required).

---

## 5. Architecture Diagram

```mermaid
flowchart LR
    U["User (Browser)"] --> ST["Streamlit Dashboard\n(6 Pages + Plotly)"]
    CSV["Uploaded or Bundled CSV"] --> ST
    ST -->|HTTP JSON / REST| API["FastAPI Backend\n(app/main.py)"]

    API --> VAL["Validation & Preprocessing\n(validation.py, preprocessing.py)"]
    API --> ML["Sentiment Classifier\n(TF-IDF + Logistic Regression)"]
    API --> TM["Topic Model\n(TF-IDF + NMF)"]
    API --> LLM["LLM Analyzer\n(Google Gemini + Pydantic)"]

    ML --> MFILE["models/sentiment_classifier.joblib"]
    TM --> TFILE["models/topic_model.joblib"]
    LLM -->|Server-side LLM_API_KEY| GAPI["Google Gemini API"]

    API --> REP["Saved Reports\n(reports/*.json)"]
    ST -.->|Read-only report display| REP
```

---

## 6. Technology Stack

- **Programming & Data Analysis:** Python 3.12, Pandas, NumPy, Matplotlib, Seaborn
- **Machine Learning & NLP:** Scikit-learn (TF-IDF, Logistic Regression, NMF, Pipelines, Stratified K-Fold, GroupShuffleSplit), Joblib
- **Generative AI:** Google Gemini API (`google-genai` SDK, single provider), structured JSON output, Pydantic validation
- **Backend:** FastAPI, Uvicorn, Pydantic, pydantic-settings
- **Frontend:** Streamlit, Plotly
- **Testing & Tooling:** Pytest, Jupyter Notebook, Git/GitHub, Python virtual environment

---

## 7. Dataset Source & License

- **Dataset:** [Women's E-Commerce Clothing Reviews (Kaggle)](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews), mirrored at [AFAgarap/ecommerce-reviews-analysis](https://github.com/AFAgarap/ecommerce-reviews-analysis).
- **License:** CC0 1.0 Public Domain.
- **Size:** `23,486` raw rows (`22,634` unique non-empty reviews after cleaning and deduplication).
- **Label mapping from `Rating` (1–5):** `1–2` → `negative`, `3` → `neutral`, `4–5` → `positive`.
- **Timestamps:** Not included in this dataset (the dashboard automatically enables monthly trend charts when a user uploads a CSV with a date column).

---

## 8. Data Preprocessing

Implemented in [`app/services/preprocessing.py`](app/services/preprocessing.py):
- Lowercasing and whitespace normalization.
- Safe handling of missing (`None`/`NaN`) and non-string values.
- Stripping HTML tags and URLs.
- Optional punctuation removal (keeping apostrophes in contractions).
- **No blind stopword removal** and **no aggressive stemming** in the sentiment pipeline so negation cues (`not`, `never`, `not flattering`) and readable n-grams remain intact.
- Stateless cleaning wrapped inside Scikit-learn's `Pipeline` so TF-IDF vocabulary and IDF weights are fitted strictly on training data.

---

## 9. Exploratory Data Analysis

Executed notebook: [`notebooks/01_customer_feedback_eda.ipynb`](notebooks/01_customer_feedback_eda.ipynb)

Key findings:
- **845** rows (`3.60%`) had missing `Review Text` and were excluded.
- **Strong class imbalance:** `positive` **77.1%** (`17,448` before dedup), `neutral` **12.5%** (`2,823`), `negative` **10.5%** (`2,370`).
- Most reviews are under 100 words; negative and neutral reviews tend to be slightly longer than brief 5-star praise because customers describe specific fit or quality flaws.
- Dominant domain vocabulary centers on garment fit, sizing, fabric, and color.

---

## 10. Data Leakage Prevention

Full audit: [`reports/data_leakage_audit.md`](reports/data_leakage_audit.md) | Raw findings: [`reports/leakage_audit.json`](reports/leakage_audit.json)

Workflow enforced across scripts:
`Raw Dataset → Validation → Deduplication → Stratified Split → Fit Pipeline on Train → Evaluate ONCE on Unseen Test`

Highlights:
- Removed **7** exact normalized duplicate review texts **before** splitting (`0` conflicting labels).
- Strictly excluded `Rating` and `Recommended IND` from model features.
- Checked explicit star-rating mentions inside text (`46` rows, `0.20%`) and near-duplicate 60-character prefixes (`16` rows).
- Checked `Clothing ID` overlap (`81.08%` of test products also appeared in train in a stratified split) and ran a separate **`GroupShuffleSplit`** sanity check: Macro F1 stayed consistent (**`0.6385`** unseen products vs **`0.6217`** stratified), showing product memorization did not inflate scores.
- Fitted the NMF topic model strictly on `data/processed/train.csv` (`18,107` reviews).

---

## 11. ML Methodology & Cross-Validation Ablation

Model: **TF-IDF (1–2 grams, `sublinear_tf=True`, `max_features=25000`, `min_df=2`, `stop_words=None`) + Logistic Regression (`class_weight="balanced"`, `C=1.0`, `random_state=42`)**.

Selected using **5-fold stratified cross-validation strictly on the training set**:

| Configuration | Punctuation | N-grams | Class Weight | `C` | CV Macro F1 |
| --- | --- | --- | --- | ---: | ---: |
| `unigram_keep_punct_default_weight` | Kept | (1, 1) | None | 1.0 | `0.5788 ± 0.0079` |
| `bigram_keep_punct_default_weight` | Kept | (1, 2) | None | 1.0 | `0.5756 ± 0.0051` |
| **`bigram_keep_punct_balanced` (selected)** | **Kept** | **(1, 2)** | **`balanced`** | **1.0** | **`0.6368 ± 0.0076`** |
| `bigram_strip_punct_balanced` | Stripped | (1, 2) | `balanced` | 1.0 | `0.6357 ± 0.0077` |
| `bigram_keep_punct_balanced_c05` | Kept | (1, 2) | `balanced` | 0.5 | `0.6350 ± 0.0075` |

Adding `class_weight="balanced"` delivered the largest gain (**`+0.0612`** CV Macro F1 over unweighted bigrams).

---

## 12. Topic Modeling Methodology (TF-IDF + NMF)

Evaluated `k ∈ {6, 8, 10}` on `18,107` training reviews only (`scripts/run_topic_analysis.py`):

| `k` | Mean UMass Coherence | Mean Pairwise Jaccard | Max Pairwise Jaccard |
| ---: | ---: | ---: | ---: |
| 6 | `-2.3551` | `0.0359` | `0.1111` |
| **8 (selected)** | **`-2.3799`** | **`0.0188`** | **`0.0526`** |
| 10 | `-2.5210` | `0.0188` | `0.1111` |

Selected `k = 8` for minimal term redundancy (`max_jaccard = 0.0526`). Discovered themes include dresses/occasion wear (`17.2%`), fit/drape/length (`15.9%`), tops & sheer white fabrics (`15.7%`), jeans/pants comfort (`14.6%`), sweaters/warmth/color (`13.4%`), sizing discrepancies (`12.0%`), true-to-size feedback (`6.9%`), and customer compliments (`4.4%`).

> Topic modeling is exploratory and does not automatically produce objectively correct categories — representative customer reviews are always shown alongside top terms for human inspection.

---

## 13. LLM Integration

Implemented in [`app/services/llm_analyzer.py`](app/services/llm_analyzer.py) using the current `google-genai` SDK (`client.interactions.create` with `response_format={"type": "text", "mime_type": "application/json", "schema": ...}`).

Guardrails:
- Reads `LLM_API_KEY` **server-side only** in FastAPI.
- Samples up to `MAX_SAMPLE_REVIEWS_FOR_LLM` (`40`) reviews and truncates long entries to bound token costs.
- Validates every output strictly with **Pydantic** (`LLMFeedbackSummary`, `LLMSentimentResult`).
- Prompts instruct the model not to invent complaints and to quote verbatim excerpts with `review_id`.
- Clearly labels `suggested_actions` as **recommendations**, not verified facts.
- Records invalid or ambiguous LLM sentiment outputs honestly as `"invalid"` during evaluation.

---

## 14. Evaluation Results & ML vs LLM Comparison

### Held-Out Test Set (`4,527` Unseen Deduplicated Reviews)

| Metric | TF-IDF + Logistic Regression |
| --- | ---: |
| Accuracy | `0.7935` |
| Macro Precision | `0.6031` |
| Macro Recall | `0.6512` |
| **Macro F1** | **`0.6217`** |
| Weighted F1 | `0.8087` |
| Avg Inference Latency | `0.693 ms / review` |

Per-class F1: **`positive` `0.9088`** (`3,488` support), **`negative` `0.5402`** (`474` support), **`neutral` `0.4160`** (`565` support).

### ML vs LLM Comparison (Balanced 60-Review Unseen Sample)

| System | Status | Macro F1 | Accuracy | Invalid Outputs | Avg Latency | Cost / Review |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + Logistic Regression | Completed | **`0.6696`** | **`0.6833`** | `0` | `1.181 ms` | `$0.000000` |
| Gemini (`gemini-3.5-flash-lite`) | `skipped_no_api_key` | *Not measured* | *Not measured* | *Not measured* | *Not measured* | *Not measured* |

*No `LLM_API_KEY` was configured in this environment, so no LLM metrics were fabricated.* Add your key to `.env` and run `python scripts/run_evaluation.py` to populate live Gemini results on the exact same 60-review sample.

Full breakdown: [`reports/experiment_report.md`](reports/experiment_report.md)

---

## 15. Error Analysis

Inspecting the highest-confidence misclassifications showed three main patterns:
1. **Star-rating vs text mismatch:** Several 3-star reviews contain overwhelmingly positive wording (`"Great item and very feminine... fits true to size"`), which the model predicts as `positive` (`99.2%` confidence).
2. **Mixed praise + deal-breaker flaw:** Bag-of-words features miss contrast structure (`"I love this tank... but it rolls up every time I walk"` → true `negative`, predicted `positive` at `93.0%`).
3. **Neutral/negative boundary overlap:** Polite criticisms and hedged praise frequently swap between `neutral` and `negative`.

---

## 16. Cost & Latency Analysis

- **ML Classifier:** `11.32 s` total training time on local CPU; **`0.693 ms/review`** batch test inference (`1.181 ms/review` on the 60-row sample); **`$0.00`** marginal API cost.
- **LLM API (`gemini-3.5-flash-lite`):** Configured pricing placeholders in `.env.example` (`$0.10 / 1M` input tokens, `$0.40 / 1M` output tokens); actual billed rates and live evaluation cost/latency will be recorded once run with a valid API key.

---

## 17. Installation & Setup

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 3. Copy environment template (LLM_API_KEY is optional)
Copy-Item .env.example .env

# 4. Run reproducible training, topic analysis, and evaluation
python scripts/train_classifier.py
python scripts/run_topic_analysis.py
python scripts/run_evaluation.py
```

See [CREDENTIAL_GUIDE.md](CREDENTIAL_GUIDE.md) for setting up `LLM_API_KEY` and [DEPLOYMENT.md](DEPLOYMENT.md) for cloud deployment steps.

---

## 18. How to Run the Application

Open two terminals (both with `.venv` activated):

```powershell
# Terminal 1: FastAPI backend
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2: Streamlit dashboard
streamlit run frontend/streamlit_app.py --server.port 8501
```

- Streamlit UI: `http://127.0.0.1:8501`
- FastAPI interactive docs (Swagger): `http://127.0.0.1:8000/docs`

---

## 19. API Documentation

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Backend readiness, model load status, and LLM config flag |
| `POST` | `/api/predict` | Single-review ML sentiment prediction with probabilities and latency |
| `POST` | `/api/predict-batch` | Batch ML prediction (up to 500 reviews) |
| `GET` | `/api/topics` | Discovered NMF topics, top terms, share %, and representative reviews |
| `POST` | `/api/summarize` | Pydantic-validated structured LLM feedback summary (503 if no key) |
| `POST` | `/api/validate-csv` | Multipart CSV upload validation and data quality summary |
| `GET` | `/api/metrics` | Saved JSON reports (classifier, topics, comparison, leakage audit) |
| `POST` | `/api/compare` | Live ML vs LLM comparison on submitted labeled examples |

---

## 20. Testing

```powershell
pytest -v
```

All **30 automated tests** pass offline (LLM API calls are mocked):
- `tests/test_preprocessing.py` — normalization, missing inputs, rating mapping, CSV validation
- `tests/test_classifier.py` — pipeline training, persistence, batch prediction, metrics
- `tests/test_topics.py` — NMF fitting, coherence/redundancy output, topic assignment
- `tests/test_llm_analyzer.py` — sampling bounds, Pydantic validation, invalid JSON, API errors, unconfigured key, invalid-label handling
- `tests/test_api.py` — FastAPI endpoint contracts and HTTP error codes

---

## 21. Limitations

- Sentiment ground-truth labels are proxies from 1–5 star ratings rather than manually annotated text labels.
- No timestamps exist in the bundled dataset, so time-based trends and chronological splitting require an external CSV with dates.
- Near-duplicate fuzzy matching (16 rows share 60-char prefixes) is flagged rather than automatically removed.
- Neutral sentiment F1 (`0.416`) reflects both class imbalance and genuine ambiguity in mixed reviews.
- Live Gemini evaluation metrics remain pending until an API key is provided.

---

## 22. Future Improvements

- Run the 60-review benchmark with a configured Gemini API key and manually verify text sentiment labels to separate rating noise from model error.
- Add fuzzy near-duplicate detection (e.g., cosine similarity on TF-IDF) inside the leakage audit.
- Experiment with linear SVM or character n-grams for short, typo-heavy reviews.
- Store uploaded CSVs and trained artifacts in object storage (S3/GCS) instead of local disk for cloud deployments.
- Add a timestamped public reviews dataset to test chronological splitting and temporal drift.

---

## 23. What I Learned

- **Accuracy is misleading on imbalanced reviews:** `79.4%` accuracy masked weak `neutral` (`0.416`) and `negative` (`0.540`) F1 scores; class weighting lifted CV Macro F1 by **`+6.1` points**.
- **Data leakage takes subtle forms:** Even with clean code, checking exact duplicates, conflicting labels, product ID overlap (`81.1%`!), and training-only topic fitting matters just as much as train/test splitting.
- **Keep LLMs grounded and accountable:** Pydantic schemas prevent malformed responses, verbatim quotes keep summaries verifiable, and tracking invalid outputs honestly prevents cherry-picked comparisons.
- **Simple architectures go far:** A transparent FastAPI + Scikit-learn + Streamlit app is fast, inexpensive, easy to test, and straightforward to explain.

---

## 24. License & Author

- **License:** [MIT License](LICENSE) (dataset: CC0 1.0 Public Domain)
- **Author:** Junior AI/ML Engineer Portfolio Project — *Add your name, GitHub, and LinkedIn contact details here before publishing.*
