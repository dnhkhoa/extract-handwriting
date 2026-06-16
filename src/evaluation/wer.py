from __future__ import annotations

import jiwer

from src.postprocess.vietnamese_text import normalize_vietnamese_text


def wer(reference: str, hypothesis: str, normalize: bool = True) -> float:
    if normalize:
        reference = normalize_vietnamese_text(reference)
        hypothesis = normalize_vietnamese_text(hypothesis)
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return float(jiwer.wer(reference, hypothesis))
