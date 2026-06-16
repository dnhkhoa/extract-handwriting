"""Root shim so `python -m htr_training.<module>` works from the project root.

The actual package lives in training/src/htr_training.
"""

from pathlib import Path

_TRAINING_PACKAGE = Path(__file__).resolve().parents[1] / "training" / "src" / "htr_training"
if _TRAINING_PACKAGE.exists():
    __path__.append(str(_TRAINING_PACKAGE))  # type: ignore[name-defined]
