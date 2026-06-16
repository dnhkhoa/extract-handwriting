# 03 Desired Architecture

## A. Current Architecture Found In Code

### Full-Page OCR Application

Current layers:

1. CLI/Streamlit entrypoints
   - `src/cli/process.py`
   - `src/cli/evaluate.py`
   - `app/streamlit_app.py`
2. Pipeline orchestration
   - `src/pipeline.py`
3. Input layer
   - `src/io/file_validator.py`
   - `src/io/pdf_loader.py`
4. Preprocessing
   - `src/preprocess/document_normalizer.py`
   - `src/preprocess/perspective.py`
   - `src/preprocess/deskew.py`
   - `src/preprocess/illumination.py`
   - `src/preprocess/paper_cleaner.py`
5. Segmentation
   - `src/segmentation/line_detector.py`
   - `src/segmentation/line_sorter.py`
   - `src/segmentation/cropper.py`
6. Recognition
   - `src/recognition/base_recognizer.py`
   - `src/recognition/vietocr_recognizer.py`
   - `src/recognition/trocr_recognizer.py`
   - `src/recognition/htr_vt_recognizer.py`
7. Reconstruction/post-processing
   - `src/reconstruct/document_reconstructor.py`
   - `src/postprocess/vietnamese_text.py`
8. Evaluation
   - `src/evaluation/*`

### Training / MLOps Subsystem

Current layers:

1. CLI/scripts
   - `training/scripts/*.ps1`
   - `training/src/htr_training/*.py`
2. Dataset preparation
   - custom JSONL splitter: `split_dataset.py`
   - public HF downloader/normalizer: `prepare_public_datasets.py`, `hf_dataset_loader.py`
3. Training
   - `train_trocr.py`
   - `collator.py`
   - `augmentations.py`
   - `dataset.py`
4. Evaluation/error analysis
   - `evaluate_checkpoint.py`
   - `error_analysis.py`
   - `metrics.py`
5. Export
   - `export_model.py`
6. Environment support
   - `env_check.py`
   - `setup_training_env.ps1`
   - `reinstall_cuda_torch.ps1`

## B. Desired Architecture Recommended For New Direction

### Recommended Production/Research Architecture

```text
User/UI/API
  -> Input validation and ingestion
  -> Page/image normalization
  -> Paper-aware preprocessing
  -> Line/region detection
  -> Line crop manager
  -> Fine-tuned line recognizer inference
  -> Vietnamese post-processing
  -> Rule validation and confidence aggregation
  -> Human review layer
  -> Structured result schema
  -> Export/report/storage
  -> Evaluation and monitoring loop
```

### UI / Frontend Layer

Current: Streamlit demo only.  
Desired:

- Upload image/PDF.
- Select paper type or auto.
- Show original/normalized/line overlay/crops.
- Allow reviewer correction of line text.
- Export JSON/TXT/CSV.
- Show confidence and review-required flags.

### API / Backend Layer

Current: not found.  
Desired:

- FastAPI or similar service wrapping `src.pipeline.process_document`.
- Endpoints:
  - `POST /ocr/document`
  - `GET /ocr/jobs/{job_id}`
  - `GET /ocr/jobs/{job_id}/artifacts`
  - `POST /ocr/feedback`
- Async job handling for multi-page PDFs.

### Input Validation Layer

Current: implemented for extensions, file existence, file size.  
Desired:

- MIME validation.
- pixel/page count limits.
- corrupt image/PDF handling.
- explicit privacy/data-retention policy.

### Preprocessing Layer

Current: OpenCV deterministic baseline.  
Desired:

- robust document boundary detection,
- confidence on correction steps,
- option to preserve raw and cleaned versions,
- batch debug artifact manager.

### Detection / Cropping / Segmentation Layer

Current: OpenCV line detector baseline.  
Desired:

- learned detector plugin path for YOLO/DBNet/CRAFT,
- evaluation metrics for missed/split/merged lines,
- line crop quality checks.

### OCR / Model Inference Layer

Current:

- dummy recognizer works.
- TrOCR inference adapter exists.
- TrOCR training pipeline exists but training is in progress/not yet completed.

Desired:

- load exported fine-tuned TrOCR model from `models/trocr`.
- support batching for line crops.
- return confidence/proxy confidence if available.
- fallback recognizer strategy for failed lines.

### Post-Processing Layer

Current: conservative Unicode/punctuation cleanup.  
Desired:

- optional Vietnamese language model correction with strict non-aggressive mode.
- dictionary/rule validation for domain-specific documents.
- preserve original model output and corrected output separately.

### Result Schema Layer

Current: JSON output exists but lacks formal schema file.  
Desired:

- versioned schema.
- page, line, bbox, crop path, raw text, normalized text, confidence, review status, debug artifacts.

### Human-In-The-Loop Layer

Current: not found.  
Desired:

- UI correction workflow.
- corrected-line export back to training JSONL.
- active learning queue sorted by high CER/low confidence/unknown paper type.

### Storage Layer

Current: filesystem outputs.  
Desired:

- structured run directory with stable manifest.
- optional database for jobs/results/corrections.
- artifact retention policy.

### Export / Report Layer

Current: TXT/JSON/JSONL, evaluation CSV/JSON, training export command.  
Desired:

- final OCR result JSON/TXT/CSV/DOCX optional.
- model card/export README.
- evaluation dashboard.

### Logging / Debug Artifact Layer

Current: debug images and logs saved in filesystem.  
Desired:

- central run manifest.
- redaction/sanitization option.
- configurable debug levels.

### Testing / Evaluation Layer

Current: minimal metric tests; CER/WER implementation; training error analysis intended.  
Desired:

- unit tests for each preprocessing and dataset utility.
- integration tests for sample document.
- regression set for segmentation.
- model evaluation by paper type, writer split, and source dataset.

### Deployment Layer

Current: local CLI/Streamlit.  
Desired:

- reproducible environment lock or container.
- GPU inference option.
- model export consumed by full-page recognizer.
- packaged demo scenario.

## C. Gap Between Current and Desired Architecture

| Area | Current | Desired | Gap |
|---|---|---|---|
| UI | Streamlit demo | Review/correction UI | No human correction loop |
| API | None | Backend OCR service | No FastAPI/job system |
| Recognition | Dummy default; TrOCR adapter; training in progress | Fine-tuned model integrated into full-page pipeline | Export/inference integration incomplete |
| Segmentation | OpenCV baseline | Evaluated/possibly learned detector | No segmentation benchmark |
| Dataset | Public v2 prepared | Multi-source curated dataset with writer splits | Public v2 has unknown writer/paper metadata |
| Training | Real TrOCR trainer | Stable completed run with best checkpoint | Training encountered version issues; no best model yet |
| Evaluation | CER/WER utilities | Full validation/test reports from trained model | Reports not generated yet |
| Deployment | Local scripts | reproducible production/demo deployment | No container/API |
| Security | No secrets found in repo scan; token handled via env var | Formal secret/data policy | Needs documented data handling |
| Testing | Minimal | End-to-end and unit coverage | Significant test gap |
