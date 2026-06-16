param(
    [switch]$SkipDryRun,
    [switch]$ForceLarge
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $Root
if (-not (Test-Path ".venv_train\Scripts\Activate.ps1")) {
    throw "Training virtual environment not found. Run training\scripts\setup_training_env.ps1 first."
}
& ".\.venv_train\Scripts\Activate.ps1"
$env:PYTHONPATH = (Resolve-Path "training\src").Path
$StageName = "stage3_trocr_large_domain_adapt"
$LogDir = "training\experiments\$StageName"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$ArgsList = @("-m", "htr_training.run_stage", "--config", "training/configs/stages/$StageName.yaml")
if ($SkipDryRun) { $ArgsList += "--skip-dry-run" }
if ($ForceLarge) { $ArgsList += "--force-large" }
python @ArgsList 2>&1 | Tee-Object -FilePath "$LogDir\console.log"
