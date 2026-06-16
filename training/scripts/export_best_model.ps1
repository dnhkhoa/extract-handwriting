$ErrorActionPreference = "Stop"

$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $Root

if (-not (Test-Path ".venv_train\Scripts\Activate.ps1")) {
    throw "Training virtual environment not found. Run training\scripts\setup_training_env.ps1 first."
}

& ".\.venv_train\Scripts\Activate.ps1"
$env:PYTHONPATH = (Resolve-Path "training\src").Path
python -m htr_training.export_model --config training\configs\export.yaml --checkpoint training\checkpoints\trocr\best --output models\trocr
