from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path


DEFAULT_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".pdf"}


@dataclass(frozen=True)
class ValidatedInput:
    path: Path
    extension: str
    size_bytes: int
    is_pdf: bool


class FileValidator:
    def __init__(
        self,
        allowed_extensions: set[str] | None = None,
        max_file_mb: int = 100,
    ) -> None:
        self.allowed_extensions = {e.lower() for e in (allowed_extensions or DEFAULT_EXTENSIONS)}
        self.max_file_bytes = max_file_mb * 1024 * 1024

    def validate(self, path: Path) -> ValidatedInput:
        path = path.expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Input file does not exist: {path}")
        if not path.is_file():
            raise ValueError(f"Input path must be a file: {path}")
        ext = path.suffix.lower()
        if ext not in self.allowed_extensions:
            allowed = ", ".join(sorted(self.allowed_extensions))
            raise ValueError(f"Unsupported file type '{ext}'. Allowed extensions: {allowed}")
        size = path.stat().st_size
        if size <= 0:
            raise ValueError(f"Input file is empty: {path}")
        if size > self.max_file_bytes:
            limit = self.max_file_bytes / 1024 / 1024
            actual = size / 1024 / 1024
            raise ValueError(f"Input file is too large: {actual:.1f} MB > {limit:.1f} MB")
        return ValidatedInput(path=path, extension=ext, size_bytes=size, is_pdf=ext == ".pdf")

    @staticmethod
    def save_original_copy(input_path: Path, output_dir: Path) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        target = output_dir / input_path.name
        shutil.copy2(input_path, target)
        return target
