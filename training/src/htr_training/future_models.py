from __future__ import annotations


class VietOCRFineTunePlaceholder:
    def __init__(self) -> None:
        raise NotImplementedError(
            "Future VietOCR/VGG-Transformer fine-tuning should reuse the same normalized JSONL "
            "line dataset and metrics, but requires a separate model-specific trainer."
        )


class CRNNCTCPlaceholder:
    def __init__(self) -> None:
        raise NotImplementedError(
            "Future CRNN-CTC training should define an alphabet/tokenizer, CTC collator, "
            "and CTC decoding before use."
        )
