"""Text preprocessing utilities shared between training and inference."""

import re
import unicodedata

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCTUATION_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)


def normalize_text(text: str) -> str:
    """Normalize order description text while preserving Vietnamese diacritics.

    Steps:
    1. Unicode NFC normalization and lowercasing.
    2. Replace punctuation/symbols with spaces.
    3. Collapse repeated whitespace.
    """
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFC", str(text)).lower()
    cleaned = _PUNCTUATION_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned
