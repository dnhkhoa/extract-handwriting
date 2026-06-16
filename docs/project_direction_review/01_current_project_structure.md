# 01 Current Project Structure

Review date: 2026-05-29  
Repository root: `D:\trich xuat chu viet tay\handwriting_ocr`

## Repository Tree Summary

The repository now contains two related but distinct systems:

1. Full-page Vietnamese handwritten document OCR application under `src/`, `app/`, root `configs/`, root `scripts/`, and `outputs/`.
2. Line-recognition training and MLOps subsystem under `training/` and root shim package `htr_training/`.

High-level tree:

```text
handwriting_ocr/
├── app/                         # Streamlit demo for full-page OCR
├── configs/                     # Full-page OCR runtime configs
├── data/                        # Small custom/sample full-page OCR data
├── docs/                        # Existing architecture/dataset/experiment notes
├── docs/project_direction_review/ # This review package
├── htr_training/                # Root import shim for python -m htr_training.*
├── outputs/                     # Full-page OCR sample/debug/evaluation outputs
├── scripts/                     # Full-page OCR helper scripts
├── src/                         # Full-page OCR package
├── tests/                       # Minimal tests for metrics/text normalization
├── training/                    # New line-recognition training subsystem
├── pyproject.toml
├── README.md
└── requirements.txt
```

The repo contains about 60k files after public dataset preparation, mostly saved public dataset line images in `training/data/public/images/viet_handwriting_ocr_v2/`. These are generated assets and should not be treated as source files.

## Important Files Table

| Path | Responsibility | Status | Direction Signal |
|---|---|---:|---|
| `README.md` | Documents full-page OCR scaffold, Streamlit app, dummy recognizer, evaluation. | Current but older than training direction | Original full-page app direction |
| `src/pipeline.py` | Orchestrates input validation, PDF/image loading, normalization, paper cleaning, line detection, recognition, reconstruction, JSON/TXT output. | Partially production-oriented | Full-page inference architecture |
| `app/streamlit_app.py` | Upload image/PDF, choose paper type/recognizer, view original/normalized/boxes/crops/text. | Demo app | UI/demo layer |
| `src/preprocess/*` | Perspective, deskew, illumination, contrast, paper-line/grid cleanup. | Implemented baseline | Deterministic image preprocessing |
| `src/segmentation/*` | OpenCV line detector, line sorting, crop saving. | Implemented baseline | Deterministic line extraction |
| `src/recognition/*` | Dummy recognizer, VietOCR adapter, TrOCR adapter, HTR-VT placeholder. | Mixed: dummy works, TrOCR adapter optional, VietOCR/HTR-VT placeholders | Model-inference boundary |
| `src/evaluation/*` | CER, WER, report generation. | Implemented | Quality measurement |
| `training/README_TRAINING.md` | Main documentation for line-level TrOCR fine-tuning. | Newly added and active | New training/MLOps direction |
| `training/src/htr_training/train_trocr.py` | Real Hugging Face TrOCR fine-tuning loop. | Active, recently patched for Transformers 5.x | Core new direction |
| `training/src/htr_training/prepare_public_datasets.py` | Explicit public HF dataset download/preparation CLI. | Active | Dataset acquisition pipeline |
| `training/src/htr_training/hf_dataset_loader.py` | DatasetDict handling, column inference, image saving, normalized JSONL writing. | Active, recently patched | Public dataset normalization |
| `training/configs/trocr_finetune.yaml` | Current training config; now points to public v2 train/val/test JSONL files. | Active | Training target |
| `training/configs/public_datasets.yaml` | HF public dataset registry and output settings. | Active | Dataset strategy |
| `training/data/public/metadata/viet_handwriting_ocr_v2_stats.json` | Prepared public dataset statistics. | Generated, useful evidence | New dataset readiness |
| `training/experiments/trocr_vietnamese_line_v1/train.log` | Training attempt logs, CUDA confirmation, encountered errors. | Generated, useful evidence | Issue history |
| `outputs/sample_cli_run/debug/*` | Synthetic full-page OCR debug images. | Safe demo assets | Slide visuals for original pipeline |

## Folder Responsibilities

### Root `src/`

Full-page OCR application package. It is modular and intended for production/research extension:

- `src/io/`: file validation and PDF rendering.
- `src/preprocess/`: page normalization, illumination, deskew, perspective, paper cleaning.
- `src/segmentation/`: line detection, sorting, cropping.
- `src/recognition/`: recognizer interface and adapters.
- `src/reconstruct/`: line-to-document text reconstruction.
- `src/postprocess/`: conservative Vietnamese Unicode/text cleanup.
- `src/evaluation/`: CER/WER/report utilities.
- `src/datasets/`: older dataset hooks for custom/HF datasets.
- `src/cli/`: process/evaluate command line entry points.

### `training/`

Newer and currently more active subsystem focused on improving handwritten line recognition:

- `training/src/htr_training/`: training package.
- `training/configs/`: dataset, TrOCR fine-tuning, export, public dataset configs.
- `training/scripts/`: PowerShell and shell helpers for setup, training, evaluation, export, public dataset preparation.
- `training/data/public/`: prepared HF datasets, normalized JSONL, metadata, failures.
- `training/checkpoints/trocr/`: target checkpoint output and TensorBoard event logs.
- `training/experiments/trocr_vietnamese_line_v1/`: training logs/config snapshot.
- `training/reports/error_analysis/`: intended validation/test prediction reports.

### `app/`

Contains only `streamlit_app.py`, a Streamlit UI for the full-page OCR demo. It calls the shared `src.pipeline.process_document`.

### `outputs/`

Contains sample CLI run artifacts from the full-page pipeline. These include non-sensitive synthetic debug images copied into this review package.

## Deployment/Test/Docs Files

| Area | Files | Notes |
|---|---|---|
| Packaging | `pyproject.toml`, `requirements.txt`, `training/requirements-training.txt` | Inference and training dependencies are separate. PyTorch is deliberately installed separately for CUDA wheel control. |
| Tests | `tests/test_metrics.py` | Minimal only; verifies CER/WER/text normalization. |
| Existing docs | `docs/architecture.md`, `docs/dataset_plan.md`, `docs/experiment_plan.md`, `README.md`, `training/README_TRAINING.md` | Useful but split between old full-page app and new training direction. |
| Scripts | root `scripts/*.py`, `training/scripts/*.ps1`, `training/scripts/*.sh` | Root scripts support full-page pipeline; training scripts support MLOps tasks. |

## Recently Modified / New Direction Files

Most recently modified files indicate the new direction is line-level TrOCR training:

- `training/src/htr_training/train_trocr.py`
- `training/src/htr_training/hf_dataset_loader.py`
- `training/src/htr_training/prepare_public_datasets.py`
- `training/configs/trocr_finetune.yaml`
- `training/configs/public_datasets.yaml`
- `training/data/public/metadata/viet_handwriting_ocr_v2_stats.json`
- `training/experiments/trocr_vietnamese_line_v1/train.log`

## Appears Old / Prototype / Deprecated

| Item | Why |
|---|---|
| Root `scripts/download_datasets.py` | Older HF hook for v1/v2 only, superseded by `training/src/htr_training/prepare_public_datasets.py`. |
| `src/recognition/base_recognizer.DummyRecognizer` | For structure testing only; not a production OCR model. |
| `src/recognition/htr_vt_recognizer.py` | Explicit research placeholder. |
| `training/src/htr_training/future_models.py` | Placeholder boundaries for VietOCR/CRNN-CTC; not runnable trainers. |
| `training/data/custom/*` and `training/data/prepared/*` | Empty placeholders after direction moved to public dataset preparation. |

## Git / History

The environment previously reported `git` was not available, so commit history could not be inspected. This review is based on current filesystem state, docs, configs, logs, and generated artifacts.
