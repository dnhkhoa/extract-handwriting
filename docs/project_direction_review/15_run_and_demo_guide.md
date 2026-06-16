# 15 Run And Demo Guide

## Environment Setup

### Full-Page OCR App

```powershell
cd "D:\trich xuat chu viet tay\handwriting_ocr"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Training Environment

Recommended on Windows: Python 3.10 or 3.12.

```powershell
cd "D:\trich xuat chu viet tay\handwriting_ocr"
py -3.10 -m venv .venv_train
.\.venv_train\Scripts\Activate.ps1
pip install -r training\requirements-training.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
python -m htr_training.env_check
```

Expected GPU confirmation:

```text
CUDA available: yes
GPU 0: NVIDIA GeForce RTX 3060, VRAM=12.0 GB
```

## Full-Page OCR Demo

CLI:

```powershell
python -m src.cli.process --input data/samples/sample_page.png --paper-type lined --output outputs/demo_run
```

Streamlit:

```powershell
streamlit run app/streamlit_app.py
```

Use:

```text
docs/project_direction_review/assets/examples/synthetic_sample_page.png
```

Known current behavior:

- default recognizer is `dummy`, so text output may be empty.
- debug images and line crops still demonstrate the pipeline.

## Public Dataset Preparation

Authenticate if needed:

```powershell
$env:HF_TOKEN = "hf_your_token"
```

Primary full dataset:

```powershell
python -m htr_training.prepare_public_datasets --config training/configs/public_datasets.yaml --dataset 5CD-AI/Viet-Handwriting-OCR-v2
```

Debug subset:

```powershell
python -m htr_training.prepare_public_datasets --config training/configs/public_datasets.yaml --dataset 5CD-AI/Viet-Handwriting-OCR-v2 --max-samples 200
```

PowerShell wrapper:

```powershell
powershell -ExecutionPolicy Bypass -File training/scripts/prepare_public_datasets.ps1 -DatasetName "5CD-AI/Viet-Handwriting-OCR-v2"
```

Prepared output:

```text
training/data/public/images/viet_handwriting_ocr_v2/
training/data/public/normalized/viet_handwriting_ocr_v2_train.jsonl
training/data/public/normalized/viet_handwriting_ocr_v2_val.jsonl
training/data/public/normalized/viet_handwriting_ocr_v2_test.jsonl
training/data/public/metadata/viet_handwriting_ocr_v2_stats.json
```

## Training Command

Current config already points to public v2 normalized JSONL files.

```powershell
python -m htr_training.train_trocr --config training/configs/trocr_finetune.yaml
```

Resume:

```powershell
python -m htr_training.train_trocr --config training/configs/trocr_finetune.yaml --resume
```

Recommended checkpoint/eval hardening before long runs:

```yaml
training:
  save_steps: 250
  eval_steps: 1000
```

## TensorBoard

```powershell
tensorboard --logdir training/checkpoints/trocr/runs
```

## Evaluate Best Checkpoint

After training produces a best checkpoint:

```powershell
python -m htr_training.evaluate_checkpoint --config training/configs/trocr_finetune.yaml --checkpoint training/checkpoints/trocr/best
```

Reports should appear in:

```text
training/reports/error_analysis/
```

## Export Model

```powershell
python -m htr_training.export_model --config training/configs/export.yaml --checkpoint training/checkpoints/trocr/best --output models/trocr
```

Expected export:

```text
models/trocr/model/
models/trocr/processor/
models/trocr/config.yaml
models/trocr/metrics.json
models/trocr/README.md
```

## Tests

```powershell
pytest tests
```

Current tests are minimal and cover metrics/text normalization only.

## Known Troubleshooting

| Symptom | Fix |
|---|---|
| `torch.version.cuda: None` | Rebuild `.venv_train` with Python 3.10 and install CUDA PyTorch wheel. |
| HF access denied | Run `hf auth login` or set `HF_TOKEN`; accept dataset terms on Hugging Face. |
| Dataset empty | Run public dataset preparation or add custom line annotations. |
| `DatasetDict` indexing error | Fixed in current loader; rerun after latest code. |
| `Seq2SeqTrainer tokenizer` error | Fixed with version-adaptive Trainer args. |
| generation config error at eval | Fixed by using `model.generation_config`. |
| GPU looks idle in Task Manager | Check `nvidia-smi`; Task Manager may show activity under CUDA/Compute, not 3D. |
