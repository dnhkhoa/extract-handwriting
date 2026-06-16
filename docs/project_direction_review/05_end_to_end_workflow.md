# 05 End-To-End Workflow

## Workflow Table

| Stage | Purpose | Current implementation status | Source files involved | Expected final behavior | Known issues | Missing improvements |
|---|---|---|---|---|---|---|
| Input | Accept image/PDF or training JSONL. | Partially done | `src/io/file_validator.py`, `src/io/pdf_loader.py`, `training/src/htr_training/dataset.py` | robust MIME/file/page validation | no MIME validation; PDF dependency required | better corrupt PDF/image reports |
| Original copy / ingestion | Preserve source input. | Done for OCR | `src/io/file_validator.py`, `src/pipeline.py` | secure copy + run manifest | no retention policy | storage manifest |
| Document normalization | Resize, page boundary, perspective, illumination, deskew. | Prototype-to-partial | `src/preprocess/*` | robust phone/scanner correction | page boundary may fail; no confidence | better dewarping, quality checks |
| Paper cleaning | Handle blank/lined/grid; save masks/cleaned images. | Partially done | `src/preprocess/paper_cleaner.py` | line/grid cleanup without damaging handwriting | inpainting may damage strokes | choose raw vs cleaned crop adaptively |
| Line detection | Find handwritten text lines and reading order. | OpenCV baseline | `src/segmentation/*` | accurate lines for full A4 pages | no segmentation metrics; OpenCV may merge/split lines | learned detector plugin/evaluation |
| Line cropping | Save crops for recognizer/training/debug. | Done baseline | `src/segmentation/cropper.py` | stable crop paths and quality flags | padding fixed | crop quality scoring |
| Recognition inference | Convert line image to text. | Adapter boundaries; dummy default | `src/recognition/*` | load exported fine-tuned TrOCR model and batch infer | production fine-tuned checkpoint not yet integrated | confidence/proxy confidence |
| Text postprocess | Preserve Vietnamese, normalize Unicode/spaces/punctuation. | Done conservative | `src/postprocess/vietnamese_text.py`, `training/src/htr_training/text_normalizer.py` | non-destructive cleanup | no optional language correction | raw vs normalized text separation |
| Reconstruction | Sort lines and form paragraphs/text. | Done baseline | `src/reconstruct/document_reconstructor.py` | page/document text in reading order | paragraph logic simple | layout-aware paragraph detection |
| Structured output | Save JSON/TXT/JSONL. | Partially done | `src/pipeline.py` | versioned schema with confidence/review flags | no formal schema | schema validation |
| Evaluation | CER/WER/line accuracy. | Implemented basics | `src/evaluation/*`, `training/src/htr_training/metrics.py` | paper/writer/source breakdown | full trained model reports not yet available | segmentation metrics, dashboards |
| Public dataset prep | Download/normalize HF datasets explicitly. | Done for v2 | `training/src/htr_training/prepare_public_datasets.py`, `hf_dataset_loader.py` | multi-source auditable dataset prep | v2 metadata has unknown paper/writer | multi-dataset merge/weights |
| Training | Fine-tune TrOCR. | Active but still stabilizing | `training/src/htr_training/train_trocr.py` | successful best checkpoint on validation CER | encountered Transformers 5 generation API issue | resume/checkpoint schedule hardening |
| Error analysis | Save prediction samples/CSV/metrics. | Implemented, not yet produced from successful run | `training/src/htr_training/error_analysis.py` | val/test reports for slides | no final reports yet | compare base vs fine-tuned |
| Export | Package model/processor/config/metrics. | Implemented command | `training/src/htr_training/export_model.py` | `models/trocr/` consumable by inference | no trained checkpoint yet | integrate with `src/recognition` |
| UI/demo | Visualize pipeline and final output. | Streamlit demo exists | `app/streamlit_app.py` | reviewer-friendly demo with corrected output | no trained model integration | correction UI |

## Current Concrete Evidence

- Full-page synthetic sample run exists at `outputs/sample_cli_run`.
- Public dataset v2 preparation succeeded: 60,247 valid samples, 0 failures.
- Training logs confirm GPU use: `NVIDIA GeForce RTX 3060 (12.0 GB VRAM)`.
- Training has started but encountered compatibility issues at evaluation; fixes were applied in code.

## Recommended Final Workflow

1. Prepare public/custom line datasets.
2. Train/fine-tune TrOCR until best checkpoint is produced.
3. Evaluate checkpoint and generate error-analysis reports.
4. Export model to `models/trocr`.
5. Configure full-page pipeline to load exported model.
6. Run Streamlit/CLI demo on full-page document.
7. Present debug artifacts, line crops, recognized text, structured result, and metrics.
