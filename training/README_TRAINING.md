# Vietnamese Handwritten Line Recognition Training

This folder contains a production-oriented training pipeline for Vietnamese handwritten text line recognition. It is separate from the full-page OCR application: the full-page system detects and crops lines, while this training pipeline improves the line recognizer.

## Why Line-Level Training

TrOCR and similar handwritten text recognizers are designed to map one cropped text line image to one transcription. Training directly on full A4 pages mixes layout analysis, line detection, reading order, and recognition into one problem and usually produces worse recognizers. Use full pages to generate line crops, then train on those crops with exact line-level labels.

## Dataset Format

Custom annotations live at:

```text
training/data/custom/lines/
training/data/custom/annotations/line_annotations.jsonl
```

Each JSONL row:

```json
{"image_path":"training/data/custom/lines/line_000001.jpg","text":"Hôm nay chúng em thực hiện bài thí nghiệm xử lý ảnh","paper_type":"grid","writer_id":"writer_001","source":"custom","split":null}
```

`image_path` and `text` are required. `writer_id` is strongly recommended because the splitter uses it to avoid writer leakage.

## Preparing Line Crops

Use the main OCR/layout pipeline to crop handwritten lines from A4 pages. Keep labels in Unicode NFC, preserve Vietnamese diacritics, and avoid auto-correcting the writer’s text unless the transcription is truly wrong.

Then run:

```bash
python -m htr_training.split_dataset --config training/configs/dataset.yaml
```

The splitter validates image paths, rejects empty labels, rejects unreadable images, normalizes Vietnamese Unicode, removes control characters, writes train/val/test JSONL files, and saves dataset reports.

Check dataset readiness:

```bash
python -m htr_training.dataset_status --config training/configs/dataset.yaml
```

## Setup

PowerShell on Windows:

```powershell
training\scripts\setup_training_env.ps1
```

On Windows, use Python 3.10 or 3.12 for the training venv. CUDA PyTorch wheels may not be available for Python 3.13 in the selected PyTorch CUDA index. The setup script prefers `py -3.10` when it creates `.venv_train`.

The setup script installs a CUDA PyTorch wheel by default:

```powershell
training\scripts\setup_training_env.ps1 -TorchIndexUrl https://download.pytorch.org/whl/cu121
```

Use CPU PyTorch only for smoke tests:

```powershell
training\scripts\setup_training_env.ps1 -CpuTorch
```

Manual setup:

```bash
python -m venv .venv_train
.venv_train\Scripts\activate
pip install -r training/requirements-training.txt
pip uninstall -y torch torchvision torchaudio
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
python -m htr_training.env_check
```

## Train TrOCR

```bash
python -m htr_training.train_trocr --config training/configs/trocr_finetune.yaml
```

PowerShell:

```powershell
training\scripts\run_train_trocr.ps1
```

Default model: `microsoft/trocr-base-handwritten`.

The trainer uses `VisionEncoderDecoderModel`, `TrOCRProcessor`/`AutoProcessor`, mixed precision when CUDA is available, gradient accumulation, gradient clipping, warmup, cosine scheduling, early stopping on validation CER, TensorBoard logging, and best-checkpoint selection by lowest validation CER.

## Unsloth VLM R&D

Unsloth is not used as a replacement for TrOCR in the production OCR path. It is added as a separate R&D branch for testing a vision-language model on the same cropped line OCR task.

Install optional dependencies only after CUDA PyTorch works:

```powershell
pip install -r training/requirements-unsloth.txt
```

Run the R&D trainer:

```powershell
powershell -ExecutionPolicy Bypass -File training/scripts/run_train_unsloth_vlm.ps1
```

Direct command:

```powershell
python -m htr_training.train_unsloth_vlm --config training/configs/unsloth_vlm_ocr.yaml
```

See `training/UNSLOTH_RND.md` for the decision rationale, hardware notes, and benchmark plan. Keep TrOCR-base as the main recognizer unless Unsloth VLM beats it on CER/WER for the same validation set.

## Downloading Public Datasets

Public Hugging Face dataset preparation is explicit. It never runs during normal app startup or training startup.

Login first if the dataset is private, gated, or rate-limited:

```powershell
hf auth login
```

Download and prepare the primary dataset:

```powershell
python -m htr_training.prepare_public_datasets --config training/configs/public_datasets.yaml --dataset 5CD-AI/Viet-Handwriting-OCR-v2
```

Small debug subset:

```powershell
python -m htr_training.prepare_public_datasets --config training/configs/public_datasets.yaml --dataset 5CD-AI/Viet-Handwriting-OCR-v2 --max-samples 200
```

All enabled datasets:

```powershell
python -m htr_training.prepare_public_datasets --config training/configs/public_datasets.yaml --all-enabled
```

PowerShell wrapper examples:

```powershell
powershell -ExecutionPolicy Bypass -File training/scripts/prepare_public_datasets.ps1 -DatasetName "5CD-AI/Viet-Handwriting-OCR-v2"
powershell -ExecutionPolicy Bypass -File training/scripts/prepare_public_datasets.ps1 -DatasetName "5CD-AI/Viet-Handwriting-OCR-v2" -MaxSamples 200
powershell -ExecutionPolicy Bypass -File training/scripts/prepare_public_datasets.ps1 -AllEnabled
```

Images are saved under:

```text
training/data/public/images/<output_name>/
```

Normalized JSONL files are saved under:

```text
training/data/public/normalized/<output_name>_train.jsonl
training/data/public/normalized/<output_name>_val.jsonl
training/data/public/normalized/<output_name>_test.jsonl
```

Metadata and failed rows are saved under:

```text
training/data/public/metadata/
training/data/public/failed/
```

If access is denied, run `hf auth login`, then open the dataset page on Hugging Face and accept its terms if required. The downloader prints available splits and columns, infers image/text columns, and stops with the available columns if inference is uncertain.

If `hf auth login` fails, you can pass a token only for this run:

```powershell
powershell -ExecutionPolicy Bypass -File training/scripts/prepare_public_datasets.ps1 -DatasetName "5CD-AI/Viet-Handwriting-OCR-v2" -HfToken "hf_your_token"
```

Or set it in the current shell without saving it:

```powershell
$env:HF_TOKEN = "hf_your_token"
python -m htr_training.prepare_public_datasets --config training/configs/public_datasets.yaml --dataset 5CD-AI/Viet-Handwriting-OCR-v2
```

To train on the prepared primary dataset, point `training/configs/trocr_finetune.yaml` to:

```yaml
paths:
  train_jsonl: training/data/public/normalized/viet_handwriting_ocr_v2_train.jsonl
  val_jsonl: training/data/public/normalized/viet_handwriting_ocr_v2_val.jsonl
  test_jsonl: training/data/public/normalized/viet_handwriting_ocr_v2_test.jsonl
```

Then run the normal training command. Dataset preparation does not start training automatically.

## Resume

```bash
python -m htr_training.train_trocr --config training/configs/trocr_finetune.yaml --resume
```

You can also set `training.resume_from_checkpoint` in `training/configs/trocr_finetune.yaml`.

If resume fails because Transformers refuses to load optimizer state with PyTorch below 2.6, use weights-only resume:

```bash
python -m htr_training.train_trocr --config training/configs/trocr_finetune.yaml --resume-weights-only
```

For staged training:

```bash
python -m htr_training.run_stage --config training/configs/stages/stage1_trocr_base_public_v2.yaml --resume-weights-only
```

This loads model weights from the latest `checkpoint-*` folder, but restarts optimizer, scheduler, and step count. Exact optimizer-state resume requires upgrading CUDA PyTorch to 2.6 or newer.

## Evaluate

```bash
python -m htr_training.evaluate_checkpoint --config training/configs/trocr_finetune.yaml --checkpoint training/checkpoints/trocr/best
```

Reports are written to:

```text
training/reports/error_analysis/
```

Files include predictions JSONL, per-line CSV error analysis, and metrics JSON for validation and test splits.

## Export

```bash
python -m htr_training.export_model --config training/configs/export.yaml --checkpoint training/checkpoints/trocr/best --output models/trocr
```

Export layout:

```text
models/trocr/
model/
processor/
config.yaml
metrics.json
README.md
```

## Metrics

CER is character error rate. It is the most important metric for Vietnamese OCR because accent marks and individual characters matter.

WER is word error rate. It is useful for readability but can over-penalize a line with one small character error inside a word.

Line accuracy is exact-match accuracy after conservative normalization. It is strict and usually low early in training.

## RTX 3060 12GB Defaults

Recommended starting settings:

- `batch_size: 4`
- `gradient_accumulation_steps: 2`
- `image_height: 64`
- `max_image_width: 1024`
- `fp16: true`
- `max_target_length: 192`

If CUDA memory is tight, reduce `batch_size` to 2 or `max_image_width` to 768.

## Stronger GPU Settings

For 24GB or larger GPUs, try:

- `batch_size: 8`
- `gradient_accumulation_steps: 1` or `2`
- `max_image_width: 1280`
- lower `eval_steps` if validation is affordable

Keep augmentation conservative; Vietnamese diacritics are easy to damage.

## Common Problems

CUDA out of memory: reduce `batch_size`, reduce `max_image_width`, increase `gradient_accumulation_steps`, keep `fp16: true`, or use a larger GPU.

CUDA is not available: run `python -m htr_training.env_check`. If `torch.version.cuda` is `None`, reinstall CUDA PyTorch with `pip uninstall -y torch torchvision torchaudio` then `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`. If `nvidia-smi` is not available, update the NVIDIA driver first.

Resume fails with `torch.load` / CVE-2025-32434: upgrade CUDA PyTorch to 2.6 or newer for exact resume, or use `--resume-weights-only` to continue from model weights without loading optimizer/scheduler state.

If an existing `.venv_train` shows `torch: ...+cpu`, repair it with:

```powershell
training\scripts\reinstall_cuda_torch.ps1
```

If the venv was created with Python 3.13, rebuild it:

```powershell
deactivate
Remove-Item .venv_train -Recurse -Force
py -3.10 -m venv .venv_train
.\.venv_train\Scripts\Activate.ps1
pip install -r training\requirements-training.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
python -m htr_training.env_check
```

Corrupted image: `split_dataset` writes rejected rows to `failed_samples.jsonl`. Replace or remove bad files.

Empty label: labels with only spaces/control characters are rejected. Fix the annotation.

Wrong path: paths are resolved from the project root. Use `training/data/custom/lines/...` or absolute paths.

Vietnamese Unicode issue: keep labels in NFC. The normalizer preserves diacritics and removes invalid control characters only.

No improvement after training: inspect line crops, check label quality, make sure validation writers are not in train, reduce learning rate, and verify the model is seeing enough Vietnamese handwriting examples.

Overfitting: add more writers, strengthen mild augmentation, increase weight decay slightly, or stop earlier.

Validation CER unstable: increase validation set size, split by writer, lower learning rate, or evaluate less frequently if the validation set is tiny.

## Future Model Placeholders

TrOCR is implemented and runnable. VietOCR/VGG-Transformer and CRNN-CTC boundaries are documented in `htr_training.future_models` for future trainers that reuse the same JSONL data and metrics.

## High-Quality Training Plan

This section upgrades the training direction from a single TrOCR-base run into a staged, auditable fine-tuning plan.

### Why Line-Level HTR Is Used

The recognizer is trained on cropped handwritten text lines, not full A4 pages. Full-page OCR mixes layout analysis, line detection, reading order, and recognition into one task. Line-level HTR keeps the model target clean: one image line in, one Vietnamese transcription out.

### Why `5CD-AI/Viet-Handwriting-OCR-v2` Is The Default Primary Dataset

`5CD-AI/Viet-Handwriting-OCR-v2` is currently the strongest prepared public source in this repo:

- 60,247 valid samples
- 48,198 train
- 6,025 validation
- 6,024 test
- 0 failed samples during normalization

It is the best default for Stage 1 because it provides Vietnamese handwriting with diacritics at scale.

### Why Public Training Is Not Enough For Grid/Lined Paper Deployment

Public OCR datasets may not match the deployment domain. The final application must handle A4 pages, blank paper, lined paper, and grid paper captured by phone/scanner. Public validation CER alone can select a model that performs well on public data but fails on real page crops. Final model selection should prioritize custom A4/lined/grid validation sets.

### When To Use TrOCR-Base

Use `trocr_base_handwritten` when:

- GPU is RTX 3060 12GB or similar
- you need the stable fallback
- you are debugging data, augmentation, or evaluation
- you want lower memory risk

Run:

```powershell
python -m htr_training.run_stage --config training/configs/stages/stage1_trocr_base_public_v2.yaml
```

or:

```powershell
training\scripts\run_stage1_base.ps1
```

### When To Use TrOCR-Large

Use `trocr_large_handwritten` when:

- GPU has 24GB+ VRAM
- public dataset prep and base training are already verified
- you want higher model capacity and can afford slower training

Recommended GPU: RTX 3090/4090, A5000/A6000, or equivalent 24GB+ VRAM.

Run:

```powershell
python -m htr_training.run_stage --config training/configs/stages/stage1_trocr_large_public_v2.yaml
```

or:

```powershell
training\scripts\run_stage1_large.ps1
```

If VRAM is below 20GB, the script warns or stops. Use `-ForceLarge` only after accepting OOM risk.

### Stage 1: Public Vietnamese Handwriting Training

Goal: adapt a handwritten OCR model to Vietnamese text and diacritics.

Configs:

```text
training/configs/stages/stage1_trocr_base_public_v2.yaml
training/configs/stages/stage1_trocr_large_public_v2.yaml
```

### Stage 2: Mixed Public Training

Goal: improve diversity and robustness by mixing public Vietnamese handwriting sources.

Expected sources:

- `5CD-AI/Viet-Handwriting-OCR-v2`: weight `1.0`
- `5CD-AI/Viet-Handwriting-OCR`: weight `0.8`
- `DataStudio/OCR_handwritting_HAT2023`: weight `0.4` only if verified line-level or intentionally included

Config:

```text
training/configs/stages/stage2_trocr_large_mixed_public.yaml
```

Before Stage 2, create merged JSONL files with `htr_training.merge_datasets`. Example:

```powershell
python -m htr_training.merge_datasets --output training/data/mixed/stage2_public_train.jsonl --inputs training/data/public/normalized/viet_handwriting_ocr_v2_train.jsonl training/data/public/normalized/viet_handwriting_ocr_v1_train.jsonl
python -m htr_training.merge_datasets --output training/data/mixed/stage2_public_val.jsonl --inputs training/data/public/normalized/viet_handwriting_ocr_v2_val.jsonl training/data/public/normalized/viet_handwriting_ocr_v1_val.jsonl
python -m htr_training.merge_datasets --output training/data/mixed/stage2_public_test.jsonl --inputs training/data/public/normalized/viet_handwriting_ocr_v2_test.jsonl training/data/public/normalized/viet_handwriting_ocr_v1_test.jsonl
```

Run:

```powershell
training\scripts\run_stage2_mixed_large.ps1
```

### Stage 3: Custom Domain Adaptation

Goal: optimize for the actual deployment domain:

- custom A4 blank paper
- custom lined paper
- custom grid paper

Stage 3 continues from the Stage 2 best checkpoint, uses a lower learning rate, weaker augmentation, and source/paper-type weighted sampling.

Configs:

```text
training/configs/stages/stage3_trocr_large_domain_adapt.yaml
training/configs/stages/stage3_trocr_base_domain_adapt.yaml
```

Final model selection should use custom A4/lined/grid validation CER, not public validation CER only.

### Final Benchmark

The final benchmark evaluates a checkpoint with `model.generate()` and saves:

```text
training/reports/final_benchmark/metrics_by_dataset.json
training/reports/final_benchmark/metrics_by_paper_type.json
training/reports/final_benchmark/error_analysis.csv
training/reports/final_benchmark/predictions.jsonl
training/reports/final_benchmark/summary.md
```

Run:

```powershell
python -m htr_training.final_benchmark --config training/configs/stages/stage1_trocr_base_public_v2.yaml --checkpoint training/checkpoints/trocr_base/stage1_public_v2/best
```

or:

```powershell
training\scripts\run_final_benchmark.ps1 -Checkpoint training/checkpoints/trocr_base/stage1_public_v2/best -Config training/configs/stages/stage1_trocr_base_public_v2.yaml
```

Metrics are reported by:

- dataset
- source
- paper type
- text length bucket
- image width bucket

### How To Select The Final Model

Use this priority order:

1. custom A4/lined/grid validation CER
2. custom paper-type breakdown, especially grid/lined
3. public v2 test CER/WER
4. exact line accuracy
5. qualitative error analysis on diacritics and long lines

Do not select the final deployment model using public validation only; public samples may not reflect real A4 phone/scanner crops.
