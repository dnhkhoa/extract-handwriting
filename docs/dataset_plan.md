# Dataset Plan

## Custom Format

The local dataset format is:

```text
data/custom/pages/
data/custom/lines/
data/custom/annotations/page_annotations.jsonl
data/custom/annotations/line_annotations.jsonl
```

`page_annotations.jsonl` should contain page-level metadata:

```json
{"page_id":"page_0001","image_path":"data/custom/pages/page_0001.png","paper_type":"lined","line_ids":["line_0001"]}
```

`line_annotations.jsonl` should contain line-level labels:

```json
{"line_id":"line_0001","image_path":"data/custom/lines/line_0001.png","page_id":"page_0001","paper_type":"lined","bbox":[40,120,980,42],"text":"Tôi đang học tiếng Việt."}
```

## Collection Guidance

- Capture blank, lined, and grid paper separately.
- Keep phone captures with realistic shadows and perspective distortion.
- Store original pages even after line extraction.
- Label Vietnamese text in Unicode NFC.
- Do not remove diacritics during annotation.
- Split writers across train/validation/test to measure generalization.

## Hugging Face Hooks

Hooks exist for:

- `5CD-AI/Viet-Handwriting-OCR`
- `5CD-AI/Viet-Handwriting-OCR-v2`

They are loaded only when `scripts/download_datasets.py` is explicitly run.
