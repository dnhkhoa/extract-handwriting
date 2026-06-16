# 14 Presentation Narrative

## Opening Pitch

This project is a Vietnamese handwritten document OCR system. The direction has shifted from simply building a full-page OCR scaffold to building a full OCR platform where the line recognizer can actually be trained and improved. The key architectural decision is to split the problem into deterministic full-page processing and trainable line-level recognition.

## Problem Framing

Vietnamese handwritten OCR is not just "run OCR on an image." A page may come from a phone or scanner, may be skewed or unevenly lit, and may use blank, lined, or grid paper. The model also has to preserve Vietnamese diacritics, so character-level errors matter. This makes CER a core metric, not just WER or visual readability.

## Architecture Explanation

The full-page OCR pipeline handles image/PDF ingestion, page normalization, paper cleaning, line detection, line cropping, recognition, post-processing, and document reconstruction. The line recognizer is the trainable center of the system. The training subsystem prepares line-level datasets, fine-tunes TrOCR with Hugging Face Transformers, evaluates CER/WER/line accuracy, and exports a model for deployment.

## Why The New Direction Is Better

The previous scaffold could demonstrate the document flow, but it could not improve recognition quality by itself because the default recognizer was a dummy. The new direction adds dataset preparation, GPU training, checkpointing, evaluation, error analysis, and export. This makes the project credible as a research/production OCR system rather than a toy demo.

## Current Progress

The repository now has:

- a modular full-page OCR pipeline,
- Streamlit demo,
- OpenCV baseline line detector,
- conservative Vietnamese post-processing,
- CER/WER evaluation,
- public dataset preparation,
- 60,247 prepared samples from `5CD-AI/Viet-Handwriting-OCR-v2`,
- real TrOCR fine-tuning code,
- CUDA training confirmed on RTX 3060 12GB.

## Issues Encountered

The main issues were practical engineering blockers:

- Python 3.13 did not work with the selected CUDA PyTorch wheel path.
- PyTorch initially installed as CPU-only.
- Hugging Face gated dataset access required token/access handling.
- HF `DatasetDict` needed explicit handling.
- Transformers 5 changed Trainer and generation APIs.
- Training is long and requires careful checkpoint/eval scheduling.

Each issue led to code or documentation hardening: environment checks, token support, dataset status checks, public dataset prep, and version-adaptive Trainer code.

## What Feedback To Ask For

Ask reviewers:

1. Is the split between deterministic full-page processing and trainable line recognition appropriate?
2. Should the next priority be completing TrOCR training or improving line detection?
3. What CER/WER target should define success for Vietnamese handwriting?
4. Should the production interface be a Streamlit app, FastAPI service, or desktop tool?
5. What human-review and correction workflow is needed?
6. How should public/custom datasets be weighted and evaluated?

## Closing Message

The project is now positioned as a serious Vietnamese handwritten OCR system. The foundation is in place: full-page pipeline, dataset preparation, TrOCR training, metrics, and debug artifacts. The next milestone is to complete a stable training run, export the best checkpoint, integrate it into the full-page pipeline, and demonstrate end-to-end OCR with measurable accuracy.
