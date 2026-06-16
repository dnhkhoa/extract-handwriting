param(
    [string]$TorchIndexUrl = "https://download.pytorch.org/whl/cu121",
    [switch]$CpuTorch
)

$ErrorActionPreference = "Stop"

$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $Root

if (-not (Test-Path ".venv_train")) {
    $Py310 = py -3.10 -c "import sys; print(sys.executable)" 2>$null
    if ($LASTEXITCODE -eq 0 -and $Py310) {
        Write-Host "Creating .venv_train with Python 3.10: $Py310"
        py -3.10 -m venv .venv_train
    } else {
        Write-Host "Creating .venv_train with the default python executable."
        python -m venv .venv_train
    }
}

& ".\.venv_train\Scripts\Activate.ps1"
python -m pip install --upgrade pip

$PythonMinor = python -c "import sys; print(sys.version_info.minor)"
if (-not $CpuTorch -and ([int]$PythonMinor -gt 12)) {
    throw "CUDA PyTorch wheels on Windows are not available for this Python version in the selected index. Recreate .venv_train with Python 3.10 or 3.12. Run: deactivate; Remove-Item .venv_train -Recurse -Force; py -3.10 -m venv .venv_train"
}

python -m pip install -r training\requirements-training.txt

if ($CpuTorch) {
    Write-Host "Installing CPU PyTorch build. This is only recommended for debugging, not real TrOCR fine-tuning."
    python -m pip uninstall -y torch torchvision torchaudio | Out-Host
    python -m pip install torch torchvision
} else {
    Write-Host "Installing CUDA PyTorch build from $TorchIndexUrl"
    python -m pip uninstall -y torch torchvision torchaudio | Out-Host
    python -m pip install torch torchvision --index-url $TorchIndexUrl
}

$env:PYTHONPATH = (Resolve-Path "training\src").Path
python -m htr_training.env_check

@'
import sys
import torch
if torch.version.cuda is None:
    print("\nCUDA PyTorch was not installed successfully.")
    print(f"Python version: {sys.version.split()[0]}")
    print("If pip keeps installing a +cpu build on Windows, create .venv_train with Python 3.12 and rerun setup.")
    raise SystemExit(1)
'@ | python -
