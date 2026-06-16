# Vietnamese Handwritten Document OCR

Production-oriented OCR scaffold for Vietnamese full-page handwritten documents. The system processes A4-style images or PDFs, normalizes the page, handles blank/lined/grid paper, detects text lines, recognizes each line through a pluggable recognizer, reconstructs document text, and evaluates CER/WER.

## Install

```bash
cd handwriting_ocr
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

PDF support uses PyMuPDF. Model adapters require their optional packages and real model artifacts; no fake weights are included.

## Run the Pipeline

The default recognizer is `dummy`, which returns empty text but exercises the full page pipeline, debug image saving, line cropping, JSON output, and TXT output.

```bash
python -m src.cli.process --input path/to/image.jpg --paper-type auto --output outputs/run_001
```

Outputs:

- `outputs/run_001/original/`
- `outputs/run_001/debug/page_0001/`
- `outputs/run_001/line_crops/page_0001/`
- `outputs/run_001/predictions/document.txt`
- `outputs/run_001/predictions/document.json`
- `outputs/run_001/predictions/predictions.jsonl`

## Streamlit Demo

```bash
streamlit run app/streamlit_app.py
```

The app supports image/PDF upload, paper type selection, normalized image preview, detected line boxes, line crops, predictions, reconstructed text, and JSON/TXT export.

## Dataset Format

Prepare the custom dataset skeleton:

```bash
python scripts/prepare_custom_dataset.py --root data/custom
```

Expected structure:

```text
data/custom/pages/
data/custom/lines/
data/custom/annotations/page_annotations.jsonl
data/custom/annotations/line_annotations.jsonl
```

Line annotations use:

```json
{"line_id":"line_0001","image_path":"data/custom/lines/line_0001.png","page_id":"page_0001","paper_type":"blank","bbox":[0,0,100,32],"text":"Ví dụ chữ viết tay"}
```

Hugging Face hooks exist for `5CD-AI/Viet-Handwriting-OCR` and `5CD-AI/Viet-Handwriting-OCR-v2`, but datasets are not downloaded automatically:

```bash
python scripts/download_datasets.py viet_handwriting_ocr --streaming
```

## Recognition Adapters

`DummyRecognizer` is for structure testing only.

`VietOCRRecognizer` is the main production boundary for VietOCR/VGG-Transformer style line recognition. Install VietOCR, download compatible config and weights yourself, then set `recognition.recognizer: vietocr` plus paths in `configs/recognition.yaml` or extend `src/pipeline.py` to merge that config.

`TrOCRRecognizer` uses Hugging Face `microsoft/trocr-base-handwritten` by default:

```bash
python -m src.cli.process --input page.jpg --paper-type auto --output outputs/trocr_run --recognizer trocr
```

`HTRVTRecognizer` is a research placeholder. Add the model code, tokenizer/alphabet, preprocessing, and checkpoint loading before use.

## Evaluation

```bash
python -m src.cli.evaluate --pred outputs/run_001/predictions/predictions.jsonl --gt data/custom/annotations/line_annotations.jsonl
```

The evaluator writes:

- `evaluation_lines.csv`
- `evaluation_summary.json`

Metrics include CER, WER, line-level exact accuracy, and grouped metrics by `paper_type`.

## Design Notes

- Full-page processing is first-class; recognition is line-based.
- Debug artifacts are saved at every stage.
- Paper cleaning preserves both original and cleaned views.
- Vietnamese text post-processing is intentionally conservative and preserves diacritics.
- Paths use `pathlib`; no absolute paths are hard-coded.
