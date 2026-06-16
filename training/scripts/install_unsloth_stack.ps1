param(
    [string]$TorchIndexUrl = "https://download.pytorch.org/whl/cu126",
    [string]$TorchVersion = "2.10.0+cu126",
    [string]$TorchVisionVersion = "0.25.0+cu126"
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

Write-Host "Checking NVIDIA driver..."
nvidia-smi | Out-Host

Write-Host "Removing old torch/vision/audio and Unsloth-side packages that can pin incompatible builds..."
python -m pip uninstall -y torch torchvision torchaudio torchao unsloth unsloth_zoo triton triton-windows xformers bitsandbytes | Out-Host

Write-Host "Installing CUDA PyTorch from $TorchIndexUrl ..."
python -m pip install --no-cache-dir --index-url $TorchIndexUrl "torch==$TorchVersion" "torchvision==$TorchVisionVersion"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Verifying CUDA PyTorch and low-bit integer dtype support..."
@'
import torch
print("torch:", torch.__version__)
print("torch.version.cuda:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
print("has torch.int1:", hasattr(torch, "int1"))
if torch.version.cuda is None or not torch.cuda.is_available():
    raise SystemExit("CUDA PyTorch install failed.")
if not hasattr(torch, "int1"):
    raise SystemExit("Installed torch does not expose torch.int1; Unsloth/torchao will fail. Use a newer CUDA torch wheel.")
'@ | python -
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Installing Unsloth optional stack..."
$ConstraintPath = Join-Path $env:TEMP "htr_unsloth_constraints.txt"
@"
torch==$TorchVersion
torchvision==$TorchVisionVersion
"@ | Set-Content -LiteralPath $ConstraintPath -Encoding UTF8

python -m pip install --no-cache-dir --extra-index-url $TorchIndexUrl --constraint $ConstraintPath -r training/requirements-unsloth.txt
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Verifying CUDA PyTorch survived Unsloth dependency installation..."
@'
import torch
print("torch:", torch.__version__)
print("torch.version.cuda:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("has torch.int1:", hasattr(torch, "int1"))
if torch.version.cuda is None or not torch.cuda.is_available():
    raise SystemExit("Unsloth dependency install replaced CUDA PyTorch with a CPU build. Check constraints.")
if not hasattr(torch, "int1"):
    raise SystemExit("Installed torch does not expose torch.int1; Unsloth/torchao will fail.")
'@ | python -
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Checking Unsloth import..."
@'
import torch
import unsloth
import trl
import peft
print("Unsloth import OK")
print("torch:", torch.__version__)
print("cuda:", torch.version.cuda)
print("gpu:", torch.cuda.get_device_name(0))
'@ | python -
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Unsloth stack is ready."
