# Training Data

This folder is for line-level handwritten OCR data only. Do not train TrOCR on full A4 pages directly.

Custom annotations must be JSONL:

```json
{"image_path":"training/data/custom/lines/line_000001.jpg","text":"Hôm nay chúng em thực hiện bài thí nghiệm xử lý ảnh","paper_type":"grid","writer_id":"writer_001","source":"custom","split":null}
```

Required fields:

- `image_path`: path to a cropped text line image, relative to the project root or absolute.
- `text`: exact Vietnamese transcription with diacritics.

Recommended fields:

- `paper_type`: `blank`, `lined`, `grid`, or `unknown`.
- `writer_id`: used for writer-disjoint train/val/test splits.
- `source`: dataset origin.
- `split`: optional fixed split value: `train`, `val`, or `test`.

Run:

```bash
python -m htr_training.split_dataset --config training/configs/dataset.yaml
```

Prepared files are written to `training/data/prepared/`.
