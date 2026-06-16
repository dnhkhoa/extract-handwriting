# 06 Current Implementation Status

| Module | Current status | Evidence from code | Missing work | Priority | Notes |
|---|---|---|---|---:|---|
| Full-page CLI processing | Partially done | `src/cli/process.py`, `src/pipeline.py`; sample output in `outputs/sample_cli_run` | production recognizer integration, formal schema | High | Runs end-to-end with dummy recognizer. |
| Streamlit demo | Prototype only | `app/streamlit_app.py` | trained model integration, correction UI, error states | Medium | Useful for visual demo. |
| Input validation | Partially done | `src/io/file_validator.py` | MIME checks, PDF page limits, malicious file handling | High | Validates extension, size, existence. |
| PDF loading | Partially done | `src/io/pdf_loader.py` | performance controls, encrypted PDF handling | Medium | Uses PyMuPDF. |
| Document normalization | Prototype/partial | `src/preprocess/document_normalizer.py`, `perspective.py`, `deskew.py`, `illumination.py` | robust page detection, confidence scores | High | Saves debug images. |
| Paper-type preprocessing | Partially done | `src/preprocess/paper_cleaner.py` | safer raw/clean selection, rule tuning | High | Supports blank/lined/grid/auto. |
| Line detection | Prototype only | `src/segmentation/line_detector.py` | benchmark, learned detector option, failure detection | High | OpenCV baseline. |
| Line sorting/cropping | Partially done | `src/segmentation/line_sorter.py`, `cropper.py` | multi-column/layout cases | Medium | Reading order simple but practical. |
| Dummy recognizer | Done for testing | `src/recognition/base_recognizer.py` | replace in production | Low | Not an OCR model. |
| TrOCR inference adapter | Partially done | `src/recognition/trocr_recognizer.py` | load exported fine-tuned model, batching | High | Uses HF model if dependencies available. |
| VietOCR adapter | Planned/prototype | `src/recognition/vietocr_recognizer.py` | real config/weights/HF integration | Medium | Raises setup instructions if missing. |
| HTR-VT adapter | Planned only | `src/recognition/htr_vt_recognizer.py` | full model implementation | Low/Medium | Research boundary only. |
| Vietnamese text postprocess | Done baseline | `src/postprocess/vietnamese_text.py`, `training/src/htr_training/text_normalizer.py` | optional correction, raw/normalized fields | Medium | Conservative; preserves diacritics. |
| Document reconstruction | Partially done | `src/reconstruct/document_reconstructor.py` | stronger paragraph/layout grouping | Medium | Preserves line breaks. |
| Evaluation metrics | Partially done | `src/evaluation/*`, `training/src/htr_training/metrics.py` | trained-model reports, segmentation metrics | High | CER/WER/line accuracy available. |
| Custom dataset prep | Partially done | `training/src/htr_training/split_dataset.py` | larger real custom dataset | Medium | Empty custom data currently. |
| Public dataset prep | Done for primary v2 | `training/src/htr_training/prepare_public_datasets.py`, `hf_dataset_loader.py`; `viet_handwriting_ocr_v2_stats.json` | prepare v1/HAT2023, merge strategy | High | 60,247 valid v2 samples. |
| TrOCR training | Active/partially done | `training/src/htr_training/train_trocr.py`, train logs | complete stable run, checkpoints, metrics | Critical | Real trainer exists; recent compatibility fixes. |
| Training environment | Partially done | `env_check.py`, setup scripts | pin compatibility matrix, lockfile/container | High | Python 3.10 + CUDA wheel path confirmed. |
| TensorBoard logging | Partially done | event files under `training/checkpoints/trocr/runs` | stable metrics after successful run | Medium | Event files exist. |
| Error analysis | Implemented, no final output yet | `training/src/htr_training/error_analysis.py` | successful val/test predictions | High | Awaiting trained/evaluated checkpoint. |
| Model export | Implemented, blocked by checkpoint | `training/src/htr_training/export_model.py` | successful best checkpoint | High | Exports model/processor/config/metrics. |
| Deployment/API | Not found | no backend service files | FastAPI/job system or packaged app | Medium | Not required for current training focus but needed for productization. |
| Tests | Prototype only | `tests/test_metrics.py` | unit/integration tests across pipeline | High | Very limited coverage. |
| Docs | Partially done | `README.md`, `training/README_TRAINING.md`, this review | consolidate final product docs | Medium | Some README text has mojibake examples. |
