# 11 Visual Asset Generation Notes

## Visual Assets Created / Copied

Safe assets copied into `docs/project_direction_review/assets/visuals/`:

| Visual | Path | Status |
|---|---|---|
| Input example | `assets/examples/synthetic_sample_page.png` | Created earlier from synthetic local sample |
| Preprocessing before | `assets/visuals/normalization_input.png` | Copied |
| Preprocessing after | `assets/visuals/normalization_output.png` | Copied |
| Paper cleaned image | `assets/visuals/paper_cleaned.png` | Copied |
| Line detection overlay | `assets/visuals/line_detection_overlay.png` | Copied |
| Line crop example | `assets/visuals/line_crop_example.png` | Copied |
| Example JSON output | `04_final_output_example.json` and `assets/examples/synthetic_dummy_output_document.json` | Created/copied |
| Current architecture diagram | `03_current_architecture_mermaid.md` | Created |
| Desired architecture diagram | `03_desired_architecture_mermaid.md` | Created |
| Workflow diagram | `05_end_to_end_workflow_mermaid.md` | Created |

## Manual Screenshot Instructions

### Streamlit Demo Screen

Run:

```powershell
streamlit run app/streamlit_app.py
```

Then:

1. Upload `docs/project_direction_review/assets/examples/synthetic_sample_page.png`.
2. Select `paper_type = lined` or `auto`.
3. Select recognizer `dummy` for current structure demo, or `trocr` after model integration.
4. Screenshot:
   - original image,
   - normalized image,
   - detected line boxes,
   - line crops/predictions panel.

Save screenshot as:

```text
docs/project_direction_review/assets/visuals/streamlit_demo_screen.png
```

### TensorBoard Training Curve

Run:

```powershell
tensorboard --logdir training/checkpoints/trocr/runs
```

Open the local TensorBoard URL and screenshot:

- training loss,
- learning rate,
- validation CER/WER when available.

Save as:

```text
docs/project_direction_review/assets/visuals/tensorboard_training_curve.png
```

### Dataset Statistics Visual

Use:

```text
training/data/public/metadata/viet_handwriting_ocr_v2_stats.json
```

Recommended slide numbers:

- 60,247 valid samples.
- 0 failed samples.
- Train/val/test: 48,198 / 6,025 / 6,024.
- Label length mean: 45.5 characters.
- Image height mean: 67.3 px.

Create a simple bar chart manually or in PowerPoint:

- sample count by split,
- label length distribution summary.

### Real OCR Result Preview

Not currently available because training/export has not completed. After a successful model:

1. Run evaluation.
2. Export model.
3. Integrate or configure inference.
4. Run full-page demo.
5. Screenshot line crop predictions and final reconstructed text.

Save as:

```text
docs/project_direction_review/assets/visuals/final_ocr_result_preview.png
```

## Privacy Notes

- Do not use raw public dataset line images in slides unless dataset terms permit display.
- Prefer synthetic examples or manually anonymized crops.
- Do not screenshot terminal sections containing tokens or environment secrets.
