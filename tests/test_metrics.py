from src.evaluation.cer import cer
from src.evaluation.wer import wer
from src.postprocess.vietnamese_text import normalize_vietnamese_text


def test_cer_exact_match_vietnamese() -> None:
    assert cer("Tiếng Việt", "Tiếng Việt") == 0.0


def test_wer_exact_match() -> None:
    assert wer("xin chào Việt Nam", "xin chào Việt Nam") == 0.0


def test_normalize_preserves_diacritics() -> None:
    assert normalize_vietnamese_text("  Tiếng   Việt , đẹp ! ") == "Tiếng Việt, đẹp!"
