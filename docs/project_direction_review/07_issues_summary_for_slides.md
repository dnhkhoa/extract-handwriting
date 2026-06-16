# 07 Issues Summary For Slides

| # | Issue | Category | Impact | Current status |
|---:|---|---|---|---|
| 1 | CPU-only PyTorch installed initially | Environment | Blocked GPU training | Fixed by Python 3.10 + CUDA wheel guidance |
| 2 | Python 3.13 had no matching CUDA wheel | Environment | Torch CUDA install failed | Fixed by script guard and Python 3.10 venv |
| 3 | HF gated dataset access denied | Data access | Blocked dataset preparation | Resolved after token/access workflow |
| 4 | `hf auth login` failed | Auth | Setup friction | Workaround: `HF_TOKEN` / `-HfToken` |
| 5 | HF `DatasetDict` misdetected | Data pipeline | Public prep crashed | Fixed in `hf_dataset_loader.py` |
| 6 | Custom train split empty | Data | Training could not start | Public v2 dataset prepared |
| 7 | Transformers 5 removed `tokenizer=` | Dependency | Trainer construction failed | Fixed with version-adaptive trainer args |
| 8 | Transformers 5 rejected generation config on model config | Dependency | Training crashed at first eval | Fixed by using `model.generation_config` |
| 9 | Full-page app still uses dummy recognizer by default | Product | Demo text output empty | Needs exported fine-tuned model integration |
| 10 | No completed best checkpoint / error analysis yet | MLOps | No final accuracy evidence | Rerun training after patches |
| 11 | OpenCV segmentation is baseline only | Accuracy | Line errors affect OCR | Add segmentation benchmark/learned detector |
| 12 | Public v2 lacks writer/paper metadata | Evaluation | Limited stratified metrics | Need metadata enrichment/custom data |
