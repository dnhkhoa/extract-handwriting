from __future__ import annotations

import re
import unicodedata


def normalize_vietnamese_text(text: str) -> str:
    """Conservative text cleanup that preserves Vietnamese diacritics."""
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([,.;:!?])([^\s\d])", r"\1 \2", text)
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"\s+\)", ")", text)
    return text.strip()
