param(
    [string]$DatasetName,
    [switch]$AllEnabled,
    [int]$MaxSamples = 0,
    [string]$HfToken
)

$ErrorActionPreference = "Stop"

$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $Root

if (-not (Test-Path ".venv_train\Scripts\Activate.ps1")) {
    throw "Training virtual environment not found. Run training\scripts\setup_training_env.ps1 first."
}

& ".\.venv_train\Scripts\Activate.ps1"
$env:PYTHONPATH = (Resolve-Path "training\src").Path

if ($HfToken) {
    $env:HF_TOKEN = $HfToken
}

@'
import importlib.util
missing = [name for name in ["datasets", "huggingface_hub"] if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit("Missing dependencies: " + ", ".join(missing) + "\nInstall with: pip install -r training/requirements-training.txt")
'@ | python -

Write-Host "Hugging Face auth status:"
if ($env:HF_TOKEN) {
    @'
import os
from huggingface_hub import HfApi
print(HfApi().whoami(token=os.environ["HF_TOKEN"]).get("name", "authenticated"))
'@ | python -
} else {
    hf auth whoami
}
if ($LASTEXITCODE -ne 0) {
    Write-Host "Not logged in or hf CLI unavailable. If dataset access fails, run: hf auth login or pass -HfToken."
}

$ArgsList = @(
    "-m", "htr_training.prepare_public_datasets",
    "--config", "training/configs/public_datasets.yaml"
)

if ($AllEnabled) {
    $ArgsList += "--all-enabled"
} elseif ($DatasetName) {
    $ArgsList += @("--dataset", $DatasetName)
} else {
    throw "Specify -DatasetName or -AllEnabled."
}

if ($MaxSamples -gt 0) {
    $ArgsList += @("--max-samples", [string]$MaxSamples)
}

python @ArgsList
