# Architecture

This project is a line-level Vietnamese handwritten OCR system with full-page document handling around it.

## Processing Flow

1. Input validation accepts JPG, JPEG, PNG, WEBP, and PDF files, enforces size/type checks, and stores an original copy.
2. PDF pages are rendered into page images when PyMuPDF is installed.
3. Document normalization resizes large pages, tries page-boundary detection, applies perspective correction, deskewing, illumination correction, denoising, and contrast normalization.
4. Paper-aware preprocessing handles blank, lined, grid, and auto modes. It keeps both original gray and cleaned images and saves rule/grid masks for inspection.
5. Text-line detection uses an OpenCV implementation with adaptive binarization, morphology, connected components, and reading-order sorting. The detector API is intentionally small so YOLO, DBNet, CRAFT, or similar detectors can return the same `LineDetectionResult`.
6. Recognition receives one line crop at a time. Dummy, VietOCR, TrOCR, and HTR-VT adapter boundaries share the same `LineRecognizer` interface.
7. Reconstruction sorts and merges recognized lines into paragraph-aware text while preserving line breaks.
8. Vietnamese post-processing performs NFC Unicode normalization, repeated-space cleanup, and conservative punctuation spacing.
9. Evaluation computes CER, WER, line-level accuracy, and paper-type grouped reports.

## Debug Artifacts

Every run writes debug images under `outputs/<run>/debug/page_XXXX/`, including:

- input and resized images
- perspective result
- illumination-corrected image
- contrast-normalized image
- deskewed image
- paper masks and cleaned image
- segmentation binary/morphology images
- detected line boxes

## Extension Points

- Add learned line detectors by subclassing `LineDetector`.
- Add production recognition by implementing `LineRecognizer.recognize_line`.
- Add dataset converters under `scripts/` that emit the custom JSONL schema.
- Add active learning/error mining by reading prediction JSONL and evaluation CSV outputs.
