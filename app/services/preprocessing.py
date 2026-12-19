"""Simple, transparent NLP text preprocessing helpers.

Design choices:
- Lowercase and normalize whitespace so identical words map consistently.
- Handle missing/non-string values safely by returning an empty string.
- Strip HTML tags and URLs that carry little sentiment signal.
- Keep negation words (e.g., "not", "never", "don't") intact instead of
  blindly removing standard stopwords, because negation flips sentiment.
- Avoid aggressive stemming (e.g., Porter/Snowball) so n-grams remain
  human-readable when inspecting model coefficients and topic terms.
- Punctuation removal is optional so experiments can measure its effect.
"""

import html
import re
from typing import Iterable, List


HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")
# Keep letters, digits, apostrophes (for contractions like don't), and spaces.
PUNCTUATION_RE = re.compile(r"[^a-z0-9'\s]")


def clean_text(text: object, remove_punctuation: bool = False) -> str:
    """Clean a single review string using lightweight normalization.

    Args:
        text: Raw review value (may be None, NaN, or non-string).
        remove_punctuation: If True, removes punctuation except apostrophes
            inside contractions.

    Returns:
        Normalized lowercase string. Returns "" for missing inputs.
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        # Catch float NaN without importing pandas in this lightweight helper.
        if text != text:
            return ""
        text = str(text)

    value = html.unescape(text)
    value = HTML_TAG_RE.sub(" ", value)
    value = URL_RE.sub(" ", value)
    value = value.lower()

    if remove_punctuation:
        value = PUNCTUATION_RE.sub(" ", value)

    value = WHITESPACE_RE.sub(" ", value).strip()
    return value


def clean_text_batch(
    texts: Iterable[object],
    remove_punctuation: bool = False,
) -> List[str]:
    """Apply ``clean_text`` to an iterable of reviews.

    This stateless transform is safe to pass to Scikit-learn's
    ``FunctionTransformer`` inside a ``Pipeline`` so TF-IDF fitting still
    happens strictly on training data.
    """
    return [clean_text(t, remove_punctuation=remove_punctuation) for t in texts]
