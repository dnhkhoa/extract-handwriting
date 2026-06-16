# 07 Issues Encountered Full Log

## Environment / Setup Issues

### 1. Git unavailable in environment

- Where: initial repository inspection.
- Evidence/source: terminal reported `git : The term 'git' is not recognized`.
- Symptom: commit history could not be inspected.
- Likely cause: Git not installed or not on PATH.
- Workaround: filesystem-based review only.
- Proposed fix: install Git and add to PATH if history/review metadata is required.
- Priority: Low.
- Impact on demo/presentation: mention that commit chronology is unavailable.

### 2. Missing OpenCV during initial pipeline smoke test

- Where: running `python -m src.cli.process`.
- Evidence/source: earlier runtime error `ModuleNotFoundError: No module named 'cv2'`.
- Symptom: full-page pipeline could not start until dependencies installed.
- Likely cause: requirements not installed in current env.
- Workaround: `pip install -r requirements.txt`.
- Proposed fix: add environment bootstrap/check command for inference app.
- Priority: Medium.
- Impact: demo setup risk.

### 3. PyTorch CPU-only wheel installed in training venv

- Where: `python -m htr_training.env_check`.
- Evidence/source: user log: `torch: 2.12.0+cpu`, `torch.version.cuda: None`.
- Symptom: trainer raised `CUDA is not available`.
- Likely cause: Python 3.13 and/or default PyPI CPU wheel selection.
- Workaround: rebuild `.venv_train` with Python 3.10 and install CUDA wheel from PyTorch index.
- Proposed fix: retain script guards in `setup_training_env.ps1` and document Python 3.10/3.12 requirement.
- Priority: High.
- Impact: blocks real training.

### 4. Python 3.13 incompatible with selected CUDA PyTorch wheel index

- Where: CUDA reinstall attempt.
- Evidence/source: `ERROR: Could not find a version that satisfies the requirement torch`.
- Symptom: CUDA torch installation failed and torch became missing after uninstall.
- Likely cause: no CUDA wheel for Python 3.13 in selected Windows index.
- Workaround: use installed Python 3.10.
- Proposed fix: preflight Python version before uninstalling torch; already added.
- Priority: High.
- Impact: setup failure.

## Dependency / Version Issues

### 5. Transformers 5.x removed `Seq2SeqTrainer(tokenizer=...)`

- Where: `training/src/htr_training/train_trocr.py`.
- Evidence/source: user log: `TypeError: Seq2SeqTrainer.__init__() got an unexpected keyword argument 'tokenizer'`.
- Symptom: training failed at trainer construction.
- Likely cause: Transformers 5 uses `processing_class`.
- Workaround/fix: version-adaptive `_trainer_cls_kwargs` added.
- Priority: High.
- Impact: blocked training startup.

### 6. Transformers 5.x rejects generation params on `model.config`

- Where: first evaluation at step 500.
- Evidence/source: user log: `ValueError: You have modified the pretrained model configuration to control generation`.
- Symptom: training ran until evaluation then crashed.
- Likely cause: generation settings must be stored in `model.generation_config`.
- Workaround/fix: moved generation params to `model.generation_config`.
- Priority: High.
- Impact: blocked validation/checkpoint selection.

### 7. Deprecation warnings for `warmup_ratio` and `logging_dir`

- Where: training log.
- Evidence/source: `[transformers] warmup_ratio is deprecated`, `logging_dir is deprecated`.
- Symptom: warnings but not failures.
- Likely cause: Transformers 5 API changes.
- Workaround: none required now.
- Proposed fix: compute explicit `warmup_steps`; set `TENSORBOARD_LOGGING_DIR` or new API.
- Priority: Medium.
- Impact: future compatibility.

## Data / Input Issues

### 8. Training prepared custom splits were empty

- Where: `training/data/prepared/train.jsonl`.
- Evidence/source: trainer error `Prepared dataset is empty`.
- Symptom: training could not start.
- Likely cause: custom line dataset placeholders had no real data.
- Workaround/fix: public dataset preparation pipeline added and config now points to public v2.
- Priority: High.
- Impact: blocked training.

### 9. HF gated dataset access denied

- Where: `load_dataset('5CD-AI/Viet-Handwriting-OCR-v2')`.
- Evidence/source: `Dataset ... is a gated dataset ... ask for access`.
- Symptom: public dataset download blocked.
- Likely cause: account had not accepted/requested access.
- Workaround: use valid HF token and accept dataset access/terms.
- Proposed fix: keep clear error message and token support.
- Priority: High.
- Impact: dataset acquisition blocker.

### 10. `hf auth login` failed with Bad Request

- Where: HF CLI login.
- Evidence/source: user log: `Bad request`.
- Symptom: login flow failed despite token page.
- Likely cause: token/gateway/git credential issue.
- Workaround/fix: pass `HF_TOKEN` directly; script supports `-HfToken`.
- Priority: Medium.
- Impact: setup friction.

### 11. HF DatasetDict misclassified as dataset

- Where: `hf_dataset_loader.py`.
- Evidence/source: error `Invalid key: 0. Please first select a split`.
- Symptom: public dataset preparation crashed after download.
- Likely cause: `DatasetDict` exposed `column_names`, so split detection condition was wrong.
- Workaround/fix: explicit `DatasetDict` detection.
- Priority: High.
- Impact: blocked public dataset preparation.

### 12. Public dataset metadata lacks paper/writer labels

- Where: `viet_handwriting_ocr_v2_stats.json`.
- Evidence/source: `paper_type_counts: unknown`, `writer_id_counts: unknown`.
- Symptom: cannot evaluate by writer/paper type from this dataset alone.
- Likely cause: source dataset columns do not provide metadata or loader did not infer them.
- Workaround: use `unknown` defaults.
- Proposed fix: inspect dataset docs/columns further; add metadata mapping if available.
- Priority: Medium.
- Impact: limits stratified evaluation.

## Model / OCR / AI Inference Issues

### 13. Full-page OCR default recognizer is dummy

- Where: `configs/default.yaml`, `src/recognition/base_recognizer.py`.
- Evidence/source: README states dummy returns empty text.
- Symptom: full-page demo currently outputs empty text unless real adapter configured.
- Likely cause: safe scaffold without fake weights.
- Workaround: train/export TrOCR and configure real recognizer.
- Proposed fix: integrate `models/trocr` export into full-page pipeline.
- Priority: Critical.
- Impact: final demo cannot show real OCR until fixed.

### 14. VietOCR and HTR-VT are placeholders/adapters only

- Where: `src/recognition/vietocr_recognizer.py`, `htr_vt_recognizer.py`, `training/src/htr_training/future_models.py`.
- Evidence: `NotImplementedError`.
- Symptom: only TrOCR training path is real.
- Proposed fix: keep as future roadmap unless needed.
- Priority: Low/Medium.
- Impact: not a blocker for TrOCR-first direction.

### 15. No confidence score for TrOCR outputs

- Where: recognition/training design.
- Evidence: `RecognitionResult.confidence` often `None`.
- Symptom: no robust review-required flag.
- Proposed fix: compute sequence log-prob proxy during generation or use calibration set.
- Priority: Medium.
- Impact: affects human-review workflow.

## Preprocessing / Segmentation Issues

### 16. OpenCV line detection is baseline only

- Where: `src/segmentation/line_detector.py`.
- Evidence: docs call it initial implementation.
- Symptom: may fail on messy handwriting, multi-column layouts, dense lines.
- Proposed fix: add learned detector plugin and segmentation metrics.
- Priority: High.
- Impact: full-page OCR accuracy risk.

### 17. Paper-line/grid removal can damage handwriting

- Where: `docs/experiment_plan.md`, `paper_cleaner.py`.
- Evidence: experiment plan says compare original vs cleaned crops.
- Symptom: inpainting may remove strokes/diacritics.
- Proposed fix: run recognizer on both raw and cleaned crops or select adaptively.
- Priority: Medium/High.
- Impact: diacritic accuracy risk.

## Performance Issues

### 18. Training speed is long on RTX 3060

- Where: user log: about `1.4-1.6 it/s`, 180,750 steps estimated.
- Evidence: progress bars and config: 30 epochs, batch 4, grad accum 2.
- Symptom: estimated many hours/days.
- Likely cause: 60k samples, generation eval every 500 steps, CPU image augmentation/decode.
- Workaround: reduce epochs for first full run; increase eval interval; save more often; tune workers/batch.
- Proposed fix: staged training plan: smoke, 1 epoch, then full; cached preprocessed features optional.
- Priority: High.
- Impact: demo timeline.

### 19. Evaluation generation is expensive

- Where: crash occurred at first evaluation; `predict_with_generate=True`.
- Symptom: eval can be slow and memory-heavy.
- Proposed fix: evaluate less frequently; cap validation sample subset during early debugging.
- Priority: Medium.
- Impact: training iteration time.

## Export / Reporting Issues

### 20. No trained best checkpoint yet

- Where: `training/checkpoints/trocr` has `best`, `latest`, `runs`, but no successful new `checkpoint-*` found in current inspection.
- Symptom: export/evaluation cannot produce final model yet.
- Likely cause: training interrupted by compatibility issues before stable checkpoint.
- Proposed fix: rerun after latest patches; set `save_steps < eval_steps`.
- Priority: Critical.
- Impact: final product incomplete.

### 21. No final error-analysis reports yet

- Where: `training/reports/error_analysis`.
- Evidence: only `.gitkeep` found at time of review.
- Symptom: no validation/test predictions for slides.
- Proposed fix: run `evaluate_checkpoint.py` after best checkpoint.
- Priority: High.
- Impact: missing accuracy evidence.

## Documentation / Encoding Issues

### 22. README examples show mojibake in some Vietnamese text

- Where: `README.md`, `training/README_TRAINING.md`, docs.
- Evidence: strings like `HÃ´m nay`.
- Symptom: presentation/docs look unprofessional and could confuse Unicode handling.
- Likely cause: terminal/file encoding display or earlier write encoding mismatch.
- Proposed fix: normalize docs to UTF-8 and verify rendering.
- Priority: Medium.
- Impact: presentation polish.

## Security / Privacy Issues

### 23. HF token handling must stay out of repo

- Where: user token workflow.
- Evidence: `prepare_public_datasets.ps1` supports `-HfToken`; no token file found in repo scan.
- Symptom: possible accidental command history exposure outside repo.
- Current workaround: use env var or one-run argument; review does not copy token.
- Proposed fix: document token handling and avoid logging token.
- Priority: High.
- Impact: security/privacy.

### 24. Public handwriting samples may contain personal handwriting

- Where: `training/data/public/images/viet_handwriting_ocr_v2`.
- Evidence: 60,247 public line images.
- Symptom: slide copying could expose handwriting text.
- Workaround: this review copies only synthetic sample assets.
- Proposed fix: use anonymized/synthetic examples unless dataset license explicitly allows display.
- Priority: Medium.
- Impact: presentation compliance.

## Testing / Evaluation Issues

### 25. Test coverage is minimal

- Where: `tests/test_metrics.py`.
- Evidence: only three tests.
- Symptom: many pipeline changes are untested.
- Proposed fix: add dataset prep tests, image IO tests, full-page smoke integration, trainer config compatibility tests.
- Priority: High.
- Impact: regression risk.
