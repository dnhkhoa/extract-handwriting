param(
    [string]$Checkpoint = "training/checkpoints/trocr_base/stage1_public_v2/best",
    [string]$Config = "training/configs/stages/stage1_trocr_base_public_v2.yaml"
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $Root
if (-not (Test-Path ".venv_train\Scripts\Activate.ps1")) {
    throw "Training virtual environment not found. Run training\scripts\setup_training_env.ps1 first."
}
& ".\.venv_train\Scripts\Activate.ps1"
$env:PYTHONPATH = (Resolve-Path "training\src").Path
$LogDir = "training\reports\final_benchmark"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
python -m htr_training.final_benchmark --config $Config --checkpoint $Checkpoint --output-dir $LogDir 2>&1 |
    Tee-Object -FilePath "$LogDir\console.log"
