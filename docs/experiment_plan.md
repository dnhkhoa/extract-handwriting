# Experiment Plan

## Baseline

1. Run the OpenCV full-page pipeline with the dummy recognizer to validate preprocessing and segmentation.
2. Plug in a line recognizer and measure CER/WER on line annotations.
3. Compare recognition on original crops versus line/grid-cleaned crops because paper-line removal can damage handwriting.

## Segmentation Experiments

- Tune adaptive threshold block size and morphology kernel width by paper type.
- Compare OpenCV line detection to YOLO/DBNet/CRAFT-style detectors.
- Track missed-line rate, split-line rate, and merged-line rate in addition to OCR metrics.

## Recognition Experiments

- VietOCR/VGG-Transformer fine-tuning on Vietnamese line crops.
- TrOCR initialization as an alternative baseline.
- HTR-VT research adapter for transformer-based HTR.
- Evaluate by paper type and writer split.

## Reporting

For every run, store:

- config snapshot
- predictions JSONL
- page JSON output
- line crops
- debug images
- evaluation CSV/JSON
