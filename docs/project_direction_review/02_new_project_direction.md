# 02 New Project Direction

## Executive Interpretation

The project is becoming a Vietnamese handwritten OCR platform with two layers:

1. A full-page document OCR pipeline that accepts A4 page images/PDFs, normalizes pages, detects text lines, recognizes line crops, reconstructs reading-order text, and exports structured output.
2. A serious line-level handwritten text recognition training pipeline that fine-tunes TrOCR on Vietnamese line crops, using public and custom datasets, with metrics, error analysis, checkpointing, and export.

The recent work strongly shifts emphasis from a demo/full-page scaffold toward the model-training/MLOps foundation required to improve OCR accuracy.

## Confirmed From Code

### What the Project Is Trying To Become

A production/research Vietnamese handwritten document OCR system where:

- Full-page OCR is decomposed into deterministic document processing plus line-level recognition.
- Recognition quality is improved by fine-tuning `microsoft/trocr-base-handwritten` on Vietnamese handwritten line crops.
- Dataset preparation is explicit, auditable, and separated from training startup.
- Outputs are structured JSON/TXT and evaluation reports.

Evidence:

- `src/pipeline.py` implements the full-page OCR pipeline.
- `training/src/htr_training/train_trocr.py` implements real TrOCR fine-tuning.
- `training/src/htr_training/prepare_public_datasets.py` prepares public HF datasets.
- `training/configs/trocr_finetune.yaml` points to normalized public dataset JSONL files.
- `training/data/public/metadata/viet_handwriting_ocr_v2_stats.json` reports 60,247 valid prepared samples.

### Problem Solved

Vietnamese handwritten document OCR is difficult because:

- Full-page phone/scanner inputs require normalization, dewarping/deskew, and line extraction.
- Lined/grid paper may confuse OCR and segmentation.
- Vietnamese diacritics require character-level fidelity.
- Generic handwriting recognizers are not optimized for Vietnamese handwritten line images.

The project solves this by treating line recognition as the trainable core and full-page layout as the surrounding deterministic pipeline.

### Intended Users

Confirmed / inferred intended users:

- AI engineer or researcher training a Vietnamese HTR model.
- Technical reviewer evaluating OCR architecture and MLOps readiness.
- Future application user who uploads scanned/phone-captured handwritten Vietnamese documents.
- Dataset curator preparing line crops and annotations.

### Expected Input

For full-page OCR:

- `jpg`, `jpeg`, `png`, `webp`, `pdf`
- A4 handwritten pages on blank, lined, or grid paper.

For training:

- Cropped handwritten line images.
- JSONL rows containing `image_path`, `text`, `paper_type`, `writer_id`, `source`, `split`, `granularity`.
- Public HF datasets: `5CD-AI/Viet-Handwriting-OCR-v2`, `5CD-AI/Viet-Handwriting-OCR`, `DataStudio/OCR_handwritting_HAT2023`.

### Expected Output

For full-page OCR:

- `document.txt`
- `document.json`
- `predictions.jsonl`
- debug images for normalization/paper cleaning/line detection.

For training:

- normalized train/val/test JSONL files.
- line images saved under `training/data/public/images/<output_name>/`.
- TrOCR checkpoints under `training/checkpoints/trocr/`.
- TensorBoard logs and training metrics.
- validation/test error-analysis reports.
- exported deployment model under `models/trocr/`.

### Core Technical Workflow

Full-page OCR:

```text
Input file -> validation -> image/PDF loading -> page normalization -> paper cleaning
-> line detection -> line crops -> line recognizer -> Vietnamese post-process
-> document reconstruction -> JSON/TXT/debug export
```

Training:

```text
HF/custom dataset -> column/image/text validation -> image materialization
-> text normalization -> train/val/test split -> TrOCR fine-tuning
-> CER/WER/line accuracy -> best checkpoint -> export
```

### AI-Based Parts

- TrOCR line recognizer training: `VisionEncoderDecoderModel` + `TrOCRProcessor`.
- Optional inference adapters: TrOCR, VietOCR, HTR-VT placeholders.
- Future model extension boundaries: VietOCR/VGG-Transformer, CRNN-CTC.

### Deterministic / Rule-Based Parts

- File validation.
- PDF rendering.
- Resize, perspective, illumination correction, deskew.
- Paper-line/grid detection and optional removal.
- OpenCV line detection and reading-order sorting.
- Text normalization and punctuation spacing.
- CER/WER/line accuracy metrics.
- Dataset validation/splitting.

### UI/API/Export/Demo Parts

- Streamlit app for full-page OCR demo.
- CLI commands for full-page processing/evaluation.
- CLI commands for dataset prep/training/evaluation/export.
- No FastAPI/backend service currently exists.
- Export command exists for trained TrOCR model but requires successful checkpoint.

## Inferred From Naming / Docs

### New Direction Compared To Old Direction

Old direction:

- Build a complete full-page OCR scaffold with dummy recognizer and pluggable adapters.
- Demonstrate preprocessing/segmentation/reconstruction structure.

New direction:

- Make the recognizer trainable and credible using public/custom line-level data.
- Focus on model improvement through TrOCR fine-tuning and dataset MLOps.
- Treat full-page OCR as downstream deployment/inference path that consumes a trained line recognizer.

### Final Intended Product

A Vietnamese handwritten document OCR system that:

- can process full A4 pages,
- uses a fine-tuned Vietnamese handwritten line recognizer,
- shows debug artifacts for trust and diagnosis,
- exports structured JSON/TXT,
- includes an auditable training pipeline and evaluation reports.

## Unclear / Needs Confirmation

| Question | Why It Matters |
|---|---|
| Is the final deliverable a desktop/local tool, web app, API, or training report? | Deployment architecture changes significantly. |
| Should public dataset line images be treated as slide-safe? | Handwriting may be personal even if public. This review avoids copying them. |
| Is page-level layout detection expected to become learned (YOLO/DBNet/CRAFT) or remain OpenCV? | Affects roadmap and accuracy targets. |
| What target CER/WER is acceptable for demo or production? | Success criteria are not yet quantified in code. |
| Should the full-page app use the fine-tuned model automatically after export? | Inference integration is not wired yet. |
| Should training support multi-dataset mixture/weights beyond one prepared dataset? | Current public prep creates separate JSONLs but trainer points to one set. |
