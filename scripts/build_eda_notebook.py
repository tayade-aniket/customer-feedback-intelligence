"""Generate the EDA Jupyter notebook at notebooks/01_customer_feedback_eda.ipynb."""

import json
from pathlib import Path


def md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.splitlines()],
    }


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.splitlines()],
    }


cells = [
    md_cell(
        "# Exploratory Data Analysis — Customer Feedback Intelligence\n\n"
        "This notebook inspects the **Women's Clothing E-Commerce Reviews** dataset "
        "(CC0 Public Domain) before any model training.\n\n"
        "Goals:\n"
        "1. Understand dataset size, schema, and missing values.\n"
        "2. Check duplicate reviews and potential data-leakage issues.\n"
        "3. Examine star-rating and derived sentiment distribution (class imbalance).\n"
        "4. Inspect review length distribution and frequently used words."
    ),
    code_cell(
        "from pathlib import Path\n"
        "from collections import Counter\n"
        "import re\n\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n"
        "import seaborn as sns\n\n"
        "sns.set_theme(style='whitegrid')\n"
        "plt.rcParams['figure.figsize'] = (9, 4.5)\n\n"
        "DATA_PATH = Path('../data/raw/womens_clothing_reviews.csv')\n"
        "df = pd.read_csv(DATA_PATH)\n"
        "print(f'Shape: {df.shape}')\n"
        "df.head(3)"
    ),
    md_cell("## 1. Schema, Missing Values & Basic Summary"),
    code_cell(
        "missing = df.isna().sum().to_frame('missing_count')\n"
        "missing['missing_pct'] = (missing['missing_count'] / len(df) * 100).round(2)\n"
        "print(f'Total raw rows: {len(df):,}')\n"
        "print(f'Columns: {list(df.columns)}')\n"
        "missing"
    ),
    md_cell(
        "**Observation:** A small share of rows have missing `Review Text` and a larger share have missing `Title`. "
        "Because `Review Text` is our primary model input, rows with missing or whitespace-only `Review Text` must be removed "
        "before modeling. Also note there is **no review timestamp/date column** in this dataset, so temporal trend charts "
        "cannot be generated from the bundled data alone."
    ),
    md_cell("## 2. Duplicate Review Check"),
    code_cell(
        "valid_df = df.dropna(subset=['Review Text', 'Rating']).copy()\n"
        "valid_df['Review Text'] = valid_df['Review Text'].astype(str).str.strip()\n"
        "valid_df = valid_df[valid_df['Review Text'] != ''].copy()\n"
        "valid_df['norm_text'] = valid_df['Review Text'].str.lower().str.replace(r'\\s+', ' ', regex=True)\n\n"
        "def map_rating(r):\n"
        "    if r <= 2:\n"
        "        return 'negative'\n"
        "    if r == 3:\n"
        "        return 'neutral'\n"
        "    return 'positive'\n\n"
        "valid_df['sentiment'] = valid_df['Rating'].apply(map_rating)\n\n"
        "exact_dups = valid_df['norm_text'].duplicated().sum()\n"
        "label_conflicts = (valid_df.groupby('norm_text')['sentiment'].nunique() > 1).sum()\n"
        "print(f'Usable rows before dedup: {len(valid_df):,}')\n"
        "print(f'Exact duplicate review texts (case/space normalized): {exact_dups:,}')\n"
        "print(f'Duplicate texts with conflicting sentiment labels: {label_conflicts:,}')\n"
        "print(f'Unique Clothing IDs: {valid_df[\"Clothing ID\"].nunique():,}')"
    ),
    md_cell(
        "**Observation:** Duplicate normalized texts exist in the raw file, and some share identical wording across multiple records. "
        "If we split randomly before deduplicating, identical reviews could land in both train and test partitions and inflate test metrics. "
        "In our training script we drop conflicting-label duplicates and deduplicate **before** splitting."
    ),
    md_cell("## 3. Sentiment Distribution & Class Imbalance"),
    code_cell(
        "fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))\n\n"
        "order_sent = ['negative', 'neutral', 'positive']\n"
        "sent_counts = valid_df['sentiment'].value_counts().reindex(order_sent)\n"
        "colors = ['#dc2626', '#d97706', '#16a34a']\n"
        "bars = axes[0].bar(sent_counts.index, sent_counts.values, color=colors)\n"
        "axes[0].set_title('Review Count by Derived Sentiment')\n"
        "axes[0].set_ylabel('Number of Reviews')\n"
        "for bar, count in zip(bars, sent_counts.values):\n"
        "    pct = count / len(valid_df) * 100\n"
        "    axes[0].text(bar.get_x() + bar.get_width()/2, count + 200, f'{count:,}\\n({pct:.1f}%)', ha='center', fontsize=9)\n\n"
        "rating_counts = valid_df['Rating'].value_counts().sort_index()\n"
        "axes[1].bar(rating_counts.index.astype(str), rating_counts.values, color='#2563eb')\n"
        "axes[1].set_title('Original Star Rating Distribution (1–5)')\n"
        "axes[1].set_xlabel('Rating')\n"
        "axes[1].set_ylabel('Number of Reviews')\n\n"
        "plt.tight_layout()\n"
        "plt.show()\n\n"
        "imbalance_ratio = sent_counts.max() / sent_counts.min()\n"
        "print(f'Imbalance ratio (majority / minority): {imbalance_ratio:.2f}x')"
    ),
    md_cell(
        "**Observation:** The dataset is heavily imbalanced toward **positive** reviews (4–5 stars). "
        "A naive classifier predicting `positive` every time would still achieve high accuracy while completely failing on complaints "
        "and neutral feedback. Therefore, **Macro F1-score** (and class weighting during training) must be prioritized over accuracy."
    ),
    md_cell("## 4. Review Length Distribution"),
    code_cell(
        "valid_df['word_count'] = valid_df['Review Text'].str.split().str.len()\n"
        "print(valid_df['word_count'].describe().round(2))\n\n"
        "plt.figure(figsize=(10, 4))\n"
        "sns.histplot(data=valid_df, x='word_count', hue='sentiment', hue_order=order_sent,\n"
        "             palette={'negative': '#dc2626', 'neutral': '#d97706', 'positive': '#16a34a'},\n"
        "             bins=35, stat='density', common_norm=False, element='step')\n"
        "plt.title('Review Word Count Distribution by Sentiment (Normalized Density)')\n"
        "plt.xlabel('Words per Review')\n"
        "plt.xlim(0, 120)\n"
        "plt.tight_layout()\n"
        "plt.show()"
    ),
    md_cell(
        "**Observation:** Most reviews are short-to-medium length (typically under 100 words), which suits TF-IDF n-grams well. "
        "Notice how `negative` and `neutral` reviews are often slightly longer than brief 5-star praise, because dissatisfied customers "
        "tend to explain specific fit or quality issues."
    ),
    md_cell("## 5. Most Frequently Used Words (Lightweight Stopword Filtering for Inspection Only)"),
    code_cell(
        "STOP_PREVIEW = {\n"
        "    'the','and','to','a','i','is','it','of','in','this','for','that','on','was','with',\n"
        "    'my','but','so','be','have','as','are','very','just','me','at','all','if','had',\n"
        "    'would','or','they','am','one','out','up','when','can','from','there','will','really',\n"
        "    'too','more','than','get','got','also','been','because','about','what','which','were',\n"
        "    'has','do','did','im','it\\'s','i\\'m','a','an','the'\n"
        "}\n\n"
        "tokens = []\n"
        "for txt in valid_df['norm_text']:\n"
        "    words = re.findall(r\"[a-z']+\", txt)\n"
        "    tokens.extend([w for w in words if w not in STOP_PREVIEW and len(w) > 2])\n\n"
        "top_words = pd.DataFrame(Counter(tokens).most_common(20), columns=['word', 'count'])\n"
        "plt.figure(figsize=(10, 4.5))\n"
        "sns.barplot(data=top_words, x='count', y='word', color='#0f766e')\n"
        "plt.title('Top 20 Frequent Content Words (Preview Inspection)')\n"
        "plt.xlabel('Frequency')\n"
        "plt.ylabel('Word')\n"
        "plt.tight_layout()\n"
        "plt.show()\n\n"
        "print('Top 10 words in NEGATIVE reviews:')\n"
        "neg_tokens = [w for t in valid_df.loc[valid_df['sentiment']=='negative','norm_text'] for w in re.findall(r\"[a-z']+\", t) if w not in STOP_PREVIEW and len(w) > 2]\n"
        "print(Counter(neg_tokens).most_common(10))"
    ),
    md_cell(
        "**Observation:** Domain terms around clothing fit (`dress`, `size`, `fit`, `top`, `small`, `fabric`, `color`) dominate the corpus. "
        "Notably, negation words like `not` are **preserved** during ML sentiment classification (unlike this word-cloud preview) so bigrams "
        "such as `not good` and `not fit` stay informative."
    ),
    md_cell("## 6. Key Takeaways for Modeling\n\n"
            "- Remove rows with missing or whitespace-only `Review Text`.\n"
            "- Deduplicate normalized `Review Text` **before** splitting train/test to prevent leakage.\n"
            "- Strictly exclude `Rating` and `Recommended IND` from ML input features.\n"
            "- Use **Macro F1-score** alongside Precision, Recall, Weighted F1, and Confusion Matrix due to strong class imbalance.\n"
            "- Keep negation words intact and avoid aggressive stemming in the sentiment pipeline.\n"
            "- Because `Clothing ID` repeats across reviews, also run a `GroupShuffleSplit` check to evaluate generalization to unseen products."),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "01_customer_feedback_eda.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "w", encoding="utf-8") as handle:
    json.dump(notebook, handle, indent=2)
print(f"Wrote {out_path}")
