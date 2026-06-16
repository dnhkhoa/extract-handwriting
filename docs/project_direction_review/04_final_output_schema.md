# 04 Final Output Schema

Recommended versioned OCR result schema:

```json
{
  "schema_version": "1.0",
  "run_id": "string",
  "created_at": "ISO-8601 timestamp",
  "input": {
    "original_filename": "string",
    "file_type": "image|pdf",
    "page_count": 1,
    "paper_type_requested": "auto|blank|lined|grid"
  },
  "model": {
    "recognizer_name": "string",
    "model_path": "string|null",
    "model_version": "string|null"
  },
  "pages": [
    {
      "page_id": "page_0001",
      "paper_type_detected": "blank|lined|grid|unknown",
      "normalization": {
        "resize_scale": 1.0,
        "skew_angle": 0.0,
        "page_boundary_found": false
      },
      "artifacts": {
        "original_copy": "path",
        "normalized_image": "path",
        "cleaned_image": "path",
        "line_boxes_image": "path"
      },
      "lines": [
        {
          "line_id": "line_0001",
          "bbox": [0, 0, 100, 32],
          "crop_path": "path",
          "raw_text": "string",
          "normalized_text": "string",
          "confidence": 0.0,
          "model_name": "string",
          "review_required": false,
          "warnings": []
        }
      ],
      "text": "page text with line breaks"
    }
  ],
  "document_text": "full reconstructed document text",
  "quality": {
    "num_pages": 1,
    "num_lines": 0,
    "low_confidence_lines": 0,
    "review_required": false
  }
}
```

Notes:

- Current code already outputs a similar page/line JSON but does not formalize `schema_version`, `review_required`, `quality`, or `raw_text` vs `normalized_text`.
- Confidence may be `null` for some recognizers. A proxy confidence strategy may be needed for TrOCR.
