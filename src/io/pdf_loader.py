from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def pdf_to_images(pdf_path: Path, dpi: int = 220) -> list:
    """Convert a PDF into BGR page images using PyMuPDF when installed."""
    try:
        import fitz  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "PDF support requires PyMuPDF. Install it with `pip install PyMuPDF` "
            "or use an image input."
        ) from exc

    doc = fitz.open(pdf_path)
    if doc.page_count == 0:
        raise ValueError(f"PDF contains no pages: {pdf_path}")

    scale = dpi / 72.0
    matrix = fitz.Matrix(scale, scale)
    pages = []
    for page in doc:
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        img = cv2.imdecode(np.frombuffer(pix.tobytes("png"), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Could not render page {page.number + 1} from PDF: {pdf_path}")
        pages.append(img)
    return pages
