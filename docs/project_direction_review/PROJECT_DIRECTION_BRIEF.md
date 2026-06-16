# Project Direction Brief

## One-Paragraph Summary

This project is a Vietnamese handwritten document OCR system whose direction has shifted from a full-page OCR scaffold into a trainable, production-oriented OCR platform. The final system should process A4 handwritten image/PDF inputs, normalize pages, handle blank/lined/grid paper, detect text lines, recognize Vietnamese handwriting with a fine-tuned line-level TrOCR model, reconstruct reading-order document text, and export structured results. The newest and most active work is the `training/` subsystem: public Hugging Face dataset preparation, line-level JSONL normalization, TrOCR fine-tuning, evaluation, error analysis, and model export.

## Old Direction vs New Direction

| Area | Old direction | New direction |
|---|---|---|
| Core goal | Full-page OCR scaffold/demo | Full OCR platform with trainable Vietnamese line recognizer |
| Recognizer | Dummy by default; adapters planned | Real TrOCR fine-tuning pipeline |
| Data | Custom placeholders and small sample | Public HF dataset v2 prepared: 60,247 samples |
| Evaluation | CER/WER utility available | CER/WER/line accuracy integrated into training/eval |
| Demo | Streamlit pipeline visualization | End-to-end demo should include trained model output |
| MLOps | Minimal | Environment checks, dataset prep, checkpointing, TensorBoard, export |

## Desired Architecture

Recommended architecture:

```text
UI/API
-> Input validation
-> Document normalization
-> Paper-aware preprocessing
-> Line detection/cropping
-> Fine-tuned TrOCR line recognition
-> Vietnamese post-processing
-> Rule/confidence validation
-> Human review
-> Structured schema
-> Export/report/storage
-> Evaluation/training feedback loop
```

The current code implements most deterministic full-page pipeline stages and most training pipeline stages, but not the final production integration between exported model and full-page inference.

## Final Expected Result

The final result should be:

- a working local/web demo that accepts image/PDF documents,
- a trained Vietnamese handwritten line recognizer,
- OCR output with page/line/bbox/crop/text/confidence/debug artifacts,
- exportable JSON/TXT/CSV,
- validation/test CER/WER/line accuracy reports,
- a reproducible training pipeline and exported model package.

## Current Implementation Status

Major implemented components:

- full-page OCR pipeline: input, normalization, paper cleaning, line detection, reconstruction.
- Streamlit demo.
- public dataset preparation.
- TrOCR training code.
- evaluation metrics.
- error-analysis/export commands.

Major incomplete components:

- completed best TrOCR checkpoint,
- final trained-model evaluation reports,
- integration of exported model into the full-page pipeline,
- confidence/review-required logic,
- learned line detector or segmentation benchmark,
- production API/backend,
- broad test coverage.

## End-To-End Workflow

### Full-Page OCR

```text
Image/PDF -> validate -> load/render -> normalize -> clean paper -> detect lines
-> crop lines -> recognize line text -> post-process Vietnamese text
-> reconstruct document -> export JSON/TXT/debug artifacts
```

### Training

```text
HF/custom data -> infer columns -> validate images/text -> save images
-> normalize JSONL -> split train/val/test -> fine-tune TrOCR
-> evaluate CER/WER/line accuracy -> export best model
```

## Core Modules

| Module | Path | Purpose |
|---|---|---|
| Full-page pipeline | `src/pipeline.py` | Orchestrates OCR run |
| Preprocessing | `src/preprocess/*` | Page and paper normalization |
| Segmentation | `src/segmentation/*` | Line detection/cropping |
| Recognition adapters | `src/recognition/*` | Dummy/TrOCR/VietOCR/HTR-VT boundaries |
| Training | `training/src/htr_training/train_trocr.py` | TrOCR fine-tuning |
| Public dataset prep | `training/src/htr_training/prepare_public_datasets.py` | HF dataset download/normalization |
| Dataset loader | `training/src/htr_training/hf_dataset_loader.py` | column inference, image saving, JSONL splits |
| Metrics | `training/src/htr_training/metrics.py` | CER/WER/line accuracy |
| Error analysis | `training/src/htr_training/error_analysis.py` | prediction JSONL/CSV/metrics |
| Export | `training/src/htr_training/export_model.py` | deployment package |

## Model / AI / Rule Logic

AI:

- primary: `microsoft/trocr-base-handwritten`,
- framework: Hugging Face Transformers,
- task: line image to Vietnamese transcription,
- training: local GPU, fp16, gradient accumulation, cosine schedule, early stopping by CER.

Rules:

- file validation,
- PDF rendering,
- OpenCV normalization and line detection,
- paper line/grid mask detection,
- Unicode NFC and space/punctuation normalization,
- deterministic CER/WER/line accuracy.

## Output Schema

Recommended output includes:

- schema version,
- run ID,
- input metadata,
- model metadata,
- pages,
- normalization metadata,
- line-level bbox/crop/raw text/normalized text/confidence/review flag,
- full document text,
- quality summary.

See:

- `04_final_output_schema.md`
- `04_final_output_example.json`

## Issues Encountered

Top issues:

1. CPU-only PyTorch installed initially.
2. Python 3.13 incompatible with selected CUDA PyTorch wheel path.
3. Hugging Face gated dataset access denied until token/access resolved.
4. `hf auth login` failed; solved with `HF_TOKEN` path.
5. HF `DatasetDict` misdetected; fixed.
6. Empty custom train split; solved by public dataset prep.
7. Transformers 5 removed `tokenizer=` Trainer argument; fixed.
8. Transformers 5 generation config validation; fixed.
9. Full-page app still defaults to dummy recognizer.
10. No completed best checkpoint/error-analysis report yet.

See:

- `07_issues_encountered_full.md`
- `07_issues_summary_for_slides.md`

## Missing Work

Critical:

- rerun training after latest fixes,
- produce best checkpoint,
- run validation/test evaluation,
- export model,
- integrate exported model into full-page recognizer.

High priority:

- add confidence/review flags,
- improve checkpoint/eval scheduling,
- add integration tests,
- create slide screenshots from Streamlit/TensorBoard,
- fix mojibake text in docs.

Medium priority:

- learned detector benchmark,
- production API,
- review UI,
- multi-dataset mixing.

## Roadmap

### Phase 1. Stabilize Training

- set `save_steps` lower than `eval_steps`,
- run training from clean config,
- verify checkpoint creation,
- monitor TensorBoard.

### Phase 2. Evaluate

- evaluate best checkpoint,
- generate `metrics_val.json`, `metrics_test.json`,
- create error-analysis CSV,
- compare against base TrOCR if possible.

### Phase 3. Integrate

- export model to `models/trocr`,
- update full-page pipeline to load exported model,
- run end-to-end OCR on sample pages.

### Phase 4. Presentation / Productization

- capture UI screenshots,
- add final result preview,
- define API/review layer,
- add tests and deployment plan.

## Demo Plan

Current safe demo:

1. Show architecture/workflow diagrams.
2. Show synthetic input image.
3. Show preprocessing before/after.
4. Show line detection overlay.
5. Show dataset stats for 60,247 prepared samples.
6. Show training log evidence: RTX 3060 CUDA.
7. Explain current blocker/resolution path for final checkpoint.

Final demo after training:

1. Upload full-page handwritten document.
2. Run fine-tuned OCR.
3. Show line predictions.
4. Show reconstructed text.
5. Export JSON/TXT.
6. Show CER/WER and error analysis.

## Slide Outline

Use `13_updated_slide_outline.md`:

1. Project Overview / New Direction
2. Problem Statement
3. Input & Output Contract
4. Desired End-To-End Workflow
5. Current vs Desired Architecture
6. Core Processing Logic
7. AI/Model/Rule/Fallback Logic
8. Dataset & Training Readiness
9. Structured Output / Final Result
10. Issues Encountered & Lessons Learned
11. Roadmap / Final Target
12. Feedback Request / Q&A

## Assets List

Safe assets:

- `assets/examples/synthetic_sample_page.png`
- `assets/visuals/normalization_input.png`
- `assets/visuals/normalization_output.png`
- `assets/visuals/paper_cleaned.png`
- `assets/visuals/line_detection_overlay.png`
- `assets/visuals/line_crop_example.png`
- `04_final_output_example.json`
- Mermaid diagrams in `03_*_mermaid.md` and `05_end_to_end_workflow_mermaid.md`

Useful but not copied:

- public dataset images: use only if terms/privacy allow.
- TensorBoard event files: screenshot after stable training.
- training logs: use excerpts, not raw terminal dumps.

## Files To Upload To ChatGPT For Final Slide Creation

Recommended upload package:

1. `PROJECT_DIRECTION_BRIEF.md`
2. `13_updated_slide_outline.md`
3. `12_visual_slide_design_plan.md`
4. `03_desired_architecture_mermaid.md`
5. `05_end_to_end_workflow_mermaid.md`
6. `07_issues_summary_for_slides.md`
7. `04_final_output_example.json`
8. `10_assets_inventory.md`
9. `assets/visuals/normalization_input.png`
10. `assets/visuals/normalization_output.png`
11. `assets/visuals/line_detection_overlay.png`
12. `assets/visuals/line_crop_example.png`
13. `training/data/public/metadata/viet_handwriting_ocr_v2_stats.json` if safe to upload.

Do not upload:

- tokens,
- `.venv_train`,
- raw public dataset image folders unless explicitly allowed,
- private/personal document samples.
