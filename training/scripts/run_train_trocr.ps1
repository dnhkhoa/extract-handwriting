$ErrorActionPreference = "Stop"

$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $Root

if (-not (Test-Path ".venv_train\Scripts\Activate.ps1")) {
    throw "Training virtual environment not found. Run training\scripts\setup_training_env.ps1 first."
}

& ".\.venv_train\Scripts\Activate.ps1"
$env:PYTHONPATH = (Resolve-Path "training\src").Path
$LogDir = "training\experiments\trocr_vietnamese_line_v1"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

python -m htr_training.split_dataset --config training\configs\dataset.yaml 2>&1 | Tee-Object -FilePath "$LogDir\split_dataset.console.log"
python -m htr_training.train_trocr --config training\configs\trocr_finetune.yaml 2>&1 | Tee-Object -FilePath "$LogDir\train.console.log"
