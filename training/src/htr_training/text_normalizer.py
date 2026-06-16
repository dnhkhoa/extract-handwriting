from __future__ import annotations

import re
import unicodedata


CONTROL_CHARS = re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f]")


def normalize_text(text: str, normalize_unicode: bool = True) -> str:
    if text is None:
        return ""
    text = str(text)
    text = CONTROL_CHARS.sub("", text)
    if normalize_unicode:
        text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[ \t\r\n]+", " ", text)
    return text.strip()
