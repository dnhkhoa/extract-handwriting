# Unsloth R&D Plan For Vietnamese Handwritten OCR

## Decision

Unsloth is not a drop-in replacement for the current TrOCR line recognizer. The current production path should remain:

```text
line crop image -> TrOCR line recognizer -> Vietnamese post-processing -> full-page reconstruction
```

Unsloth should be used as a separate R&D branch for vision-language OCR, mainly to test whether a VLM such as Qwen2.5-VL can outperform or complement TrOCR on difficult handwritten Vietnamese lines.

## Why

Unsloth's vision fine-tuning documentation describes fine-tuning multimodal LLMs with image + text conversations and the `FastVisionModel` / `UnslothVisionDataCollator` path. That is a different architecture from TrOCR, which is a dedicated OCR-style vision encoder + text decoder. The VLM route can be useful for hard cases, but it is heavier and less predictable for pure OCR.

## Proposed Experiment

Primary experiment:

```text
model: unsloth/Qwen2.5-VL-3B-Instruct-unsloth-bnb-4bit
task: cropped Vietnamese handwritten line image -> exact transcription
dataset: training/data/public/normalized/viet_handwriting_ocr_v2_{train,val}.jsonl
metric: CER, WER, exact line accuracy using the existing evaluation tools after inference export
```

Use RTX 3060 12GB only for small R&D runs first. Keep `batch_size: 1`, `gradient_accumulation_steps: 8`, and 4-bit loading. Larger VLMs should be moved to a 24GB+ GPU.

## Files Added

- `training/configs/unsloth_vlm_ocr.yaml`
- `training/src/htr_training/unsloth_vlm_dataset.py`
- `training/src/htr_training/train_unsloth_vlm.py`
- `training/scripts/run_train_unsloth_vlm.ps1`
- `training/requirements-unsloth.txt`

## Setup

First verify the normal CUDA training environment:

```powershell
cd "D:\trich xuat chu viet tay\handwriting_ocr"
.\.venv_train\Scripts\Activate.ps1
$env:PYTHONPATH="training/src"
python -m htr_training.env_check
```

Then install Unsloth separately:

```powershell
pip install -r training/requirements-unsloth.txt
```

On Windows, Unsloth installation is CUDA/PyTorch sensitive. Do not install it into the environment until `torch.cuda.is_available()` is already true.

If `torch.cuda.is_available()` is true but Unsloth fails with `module 'torch' has no attribute 'int1'`, the installed PyTorch build is too old for the current Unsloth/torchao stack. Repair the stack with:

```powershell
powershell -ExecutionPolicy Bypass -File training/scripts/install_unsloth_stack.ps1
```

## Run

For the first run, download/cache the Hugging Face model before training. This supports retry/resume and avoids the trainer appearing stuck while downloading a multi-GB `model.safetensors` file:

```powershell
powershell -ExecutionPolicy Bypass -File training/scripts/predownload_unsloth_model.ps1
```

If the download stalls, stop it with `Ctrl+C` and run the same command again. Hugging Face cache files are stored under `training/cache/huggingface`.

```powershell
powershell -ExecutionPolicy Bypass -File training/scripts/run_train_unsloth_vlm.ps1
```

Direct command:

```powershell
python -m htr_training.train_unsloth_vlm --config training/configs/unsloth_vlm_ocr.yaml
```

## Expected Output

```text
training/checkpoints/unsloth_vlm/qwen25_vl_3b_line_ocr/final_lora/
training/experiments/unsloth_qwen25_vl_3b_line_ocr_rnd/train.log
training/experiments/unsloth_qwen25_vl_3b_line_ocr_rnd/config_snapshot.yaml
```

## Recommendation

Continue training TrOCR-base as the main model. Use Unsloth VLM as a controlled experiment:

1. Start with 500-2000 samples to validate installation and formatting.
2. Compare CER/WER against the current TrOCR checkpoint on the same validation split.
3. Keep the VLM only if it beats TrOCR on hard handwritten lines or if it can act as a fallback/correction model.
