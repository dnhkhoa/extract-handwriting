# 10 Assets Inventory

## Copied Safe Assets

These assets were copied into `docs/project_direction_review/assets/` because they are synthetic or generated from a synthetic sample and are safe for slides.

| Path | Type | Content | Sensitive? | Mask needed? | Useful for slides | Recommended use |
|---|---|---|---|---|---|---|
| `assets/examples/synthetic_sample_page.png` | PNG | Synthetic lined-page sample generated locally. | No | No | Yes | Input example |
| `assets/examples/synthetic_dummy_output_document.json` | JSON | Dummy recognizer output from synthetic sample. | No | No | Yes, with caveat | Shows schema before real recognizer |
| `assets/visuals/normalization_input.png` | PNG | Initial page image from sample run. | No | No | Yes | Preprocessing before |
| `assets/visuals/normalization_output.png` | PNG | Deskewed/normalized image. | No | No | Yes | Preprocessing after |
| `assets/visuals/paper_cleaned.png` | PNG | Paper-cleaned grayscale image. | No | No | Yes | Paper preprocessing |
| `assets/visuals/line_detection_overlay.png` | PNG | Detected line boxes overlay. | No | No | Yes | Segmentation slide |
| `assets/visuals/line_crop_example.png` | PNG | Example cropped line from synthetic sample. | No | No | Yes | Line recognizer input |

## Useful Generated Assets Not Copied

| Path | Type | Content | Sensitive? | Mask needed? | Useful for slides | Recommendation |
|---|---|---|---|---|---|---|
| `training/data/public/images/viet_handwriting_ocr_v2/*.jpg` | JPG | Public handwritten line images. | Potentially | Possibly | Yes | Use only if license/terms allow; otherwise use synthetic/masked examples. |
| `training/data/public/normalized/viet_handwriting_ocr_v2_train.jsonl` | JSONL | 48,198 normalized train rows. | Low/medium | Avoid raw text screenshots if uncertain | Yes | Show counts/schema, not raw samples. |
| `training/data/public/metadata/viet_handwriting_ocr_v2_stats.json` | JSON | Dataset statistics. | No secrets | No | Yes | Dataset readiness slide. |
| `training/data/public/metadata/prepare_public_datasets.log` | Log | Dataset preparation log. | No token shown | No | Maybe | Evidence of prep pipeline. |
| `training/experiments/trocr_vietnamese_line_v1/train.log` | Log | Training attempts, CUDA confirmation, errors. | No token shown | No | Yes | Issue/lessons slide. |
| `training/checkpoints/trocr/runs/*/events.out.tfevents.*` | TensorBoard | Training loss events. | No | No | Yes after TensorBoard screenshot | Use screenshot if training stabilizes. |
| `outputs/sample_cli_run/predictions/predictions.jsonl` | JSONL | Dummy predictions from synthetic sample. | No | No | Maybe | Shows current dummy limitation. |
| `outputs/reports/sample_eval/evaluation_summary.json` | JSON | Dummy evaluation result. | No | No | Low | Demonstrates evaluator only. |

## Files / Values Intentionally Not Copied

- HF access tokens: not present in repo scan and must not be copied.
- `.venv_train/`: excluded; environment dependencies only.
- Public dataset handwriting examples: not copied into slide assets due to possible personal handwriting/privacy concerns.

## Asset Gaps

| Needed visual | Current availability | How to obtain |
|---|---|---|
| Real trained OCR line prediction overlay | Not available | Complete training, export model, run full-page inference. |
| CER/WER chart | Not available | Run `evaluate_checkpoint.py` after best checkpoint. |
| TensorBoard training curve | Event files exist | Run TensorBoard and screenshot loss/CER after stable run. |
| Production UI review screen | Not implemented | Create mockup or add review UI later. |
| Model export folder screenshot | Not available | Run export after best checkpoint. |
