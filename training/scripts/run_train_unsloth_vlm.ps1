param(
    [string]$Config = "training/configs/unsloth_vlm_ocr.yaml"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $ProjectRoot

if (-not (Test-Path ".venv_train\Scripts\Activate.ps1")) {
    throw "Missing .venv_train. Run training\scripts\setup_training_env.ps1 first."
}

& ".\.venv_train\Scripts\Activate.ps1"
$env:PYTHONPATH = "training/src"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force -Path "training\cache\huggingface" | Out-Null
New-Item -ItemType Directory -Force -Path "training\cache\huggingface\hub" | Out-Null
$env:HF_HOME = (Resolve-Path "training\cache\huggingface").Path
$env:HF_HUB_CACHE = (Resolve-Path "training\cache\huggingface\hub").Path
$env:HF_HUB_ENABLE_HF_TRANSFER = "1"
$env:HF_XET_HIGH_PERFORMANCE = "1"

@'
import torch
import transformers
import yaml
from PIL import Image

if torch.version.cuda is None or not torch.cuda.is_available():
    raise SystemExit(
        "CUDA PyTorch is not available in .venv_train, so Unsloth VLM training cannot run.\n"
        "Fix it first with:\n"
        "  training\\scripts\\reinstall_cuda_torch.ps1\n"
        "Then rerun:\n"
        "  powershell -ExecutionPolicy Bypass -File training/scripts/run_train_unsloth_vlm.ps1\n"
        f"Current torch: {torch.__version__}, torch.version.cuda={torch.version.cuda}"
    )

if not hasattr(torch, "int1"):
    raise SystemExit(
        "This Unsloth/torchao stack requires torch.int1, but the current PyTorch build does not expose it.\n"
        "Fix it with:\n"
        "  powershell -ExecutionPolicy Bypass -File training/scripts/install_unsloth_stack.ps1\n"
        f"Current torch: {torch.__version__}, torch.version.cuda={torch.version.cuda}"
    )

print(f"CUDA PyTorch OK: torch={torch.__version__}, cuda={torch.version.cuda}, gpu={torch.cuda.get_device_name(0)}")
print(f"transformers OK: {transformers.__version__}")
print("yaml/Pillow OK")
'@ | python -
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

@'
try:
    import unsloth
    import trl
except Exception as exc:
    raise SystemExit(
        "Unsloth dependencies are missing or broken. Install explicitly with:\n"
        "  pip install -r training/requirements-unsloth.txt\n"
        f"Original error: {exc}"
    )
print("Unsloth stack import: ok")
'@ | python -
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

python -m htr_training.train_unsloth_vlm --config $Config
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
