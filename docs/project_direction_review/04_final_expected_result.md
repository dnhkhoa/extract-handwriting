# 04 Final Expected Result

## Final Product Description

The final product should be a Vietnamese handwritten document OCR system with a trainable and deployable line recognizer. It should accept full-page handwritten document images or PDFs, normalize the pages, detect/crop text lines, recognize Vietnamese handwriting with diacritics, reconstruct text in reading order, and export structured results. The model-training subsystem should continuously improve the recognizer from public/custom line-level datasets and produce deployable checkpoints.

## Expected User Workflow

### OCR User

1. Upload or select an A4 handwritten document image/PDF.
2. Choose paper type: `auto`, `blank`, `lined`, `grid`.
3. Run OCR.
4. Inspect:
   - original image,
   - normalized page,
   - cleaned paper image,
   - line boxes,
   - line crops and predictions.
5. Optionally correct low-confidence lines.
6. Export TXT/JSON/CSV.

### Model Training User

1. Authenticate to Hugging Face if needed.
2. Prepare public datasets or custom line-level JSONL.
3. Train/fine-tune TrOCR with GPU.
4. Monitor TensorBoard and validation CER/WER.
5. Evaluate best checkpoint on test split.
6. Export model for inference integration.

## Expected Input Examples

Full-page OCR:

- `sample_page.jpg`
- `scan_001.png`
- `phone_capture.webp`
- `handwritten_assignment.pdf`

Training:

```json
{
  "image_path": "training/data/public/images/viet_handwriting_ocr_v2/sample_000001.jpg",
  "text": "Nội dung chữ viết tay tiếng Việt",
  "paper_type": "unknown",
  "writer_id": null,
  "source": "5CD-AI/Viet-Handwriting-OCR-v2",
  "split": "train",
  "granularity": "unknown"
}
```

## Expected Output Examples

Full-page output:

- `outputs/<run>/predictions/document.txt`
- `outputs/<run>/predictions/document.json`
- `outputs/<run>/predictions/predictions.jsonl`
- `outputs/<run>/debug/page_0001/*.png`
- `outputs/<run>/line_crops/page_0001/*.png`

Training output:

- `training/checkpoints/trocr/checkpoint-*`
- `training/checkpoints/trocr/best`
- `training/reports/error_analysis/metrics_val.json`
- `training/reports/error_analysis/error_analysis_val.csv`
- `models/trocr/model/`
- `models/trocr/processor/`

## Supported File Formats

Current full-page input:

- `.jpg`
- `.jpeg`
- `.png`
- `.webp`
- `.pdf`

Training image input/output:

- public preparation writes `.jpg` by default.
- custom dataset validator accepts `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.tif`, `.tiff`.

## Structured Result Schema

See `04_final_output_schema.md`.

## UI / API Behavior

Current UI:

- Streamlit local app.
- file upload,
- paper type selection,
- recognizer selection,
- original/normalized/line-box display,
- line crop display,
- final text export.

Desired API:

- submit OCR job,
- poll status,
- retrieve result and artifacts,
- submit human corrections,
- export result.

## Export Formats

Current:

- TXT
- JSON
- JSONL
- CSV/JSON evaluation reports

Desired:

- TXT
- JSON
- JSONL
- CSV
- optional DOCX/PDF report
- model export package for deployment

## Success Criteria

Technical:

- full-page OCR runs end to end on image/PDF input.
- line detector crops lines in reading order.
- fine-tuned TrOCR model trains on public/custom data and exports.
- evaluation produces CER/WER/line accuracy reports.
- GPU training is reproducible from configs.

Quality:

- validation CER improves against base TrOCR.
- Vietnamese diacritics are preserved.
- blank/lined/grid paper are handled explicitly.
- debug artifacts support error diagnosis.

Presentation:

- show input page,
- show normalization/cleaning,
- show detected line boxes,
- show line crop predictions,
- show structured JSON,
- show dataset/training statistics,
- show current issues and roadmap.

## Demo Scenario

Recommended demo:

1. Use synthetic sample page from `docs/project_direction_review/assets/examples/synthetic_sample_page.png`.
2. Show full-page pipeline debug images copied into `assets/visuals/`.
3. Show public dataset preparation stats: 60,247 valid samples, 0 failures.
4. Show training log evidence of CUDA RTX 3060 usage.
5. Explain that trained model export is the next milestone after stable training completion.
