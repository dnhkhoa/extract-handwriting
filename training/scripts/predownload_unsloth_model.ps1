param(
    [string]$Config = "training/configs/unsloth_vlm_ocr.yaml",
    [int]$MaxRetries = 5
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
$env:HF_HUB_ENABLE_HF_TRANSFER = "1"
$env:HF_XET_HIGH_PERFORMANCE = "1"

@'
from pathlib import Path
from htr_training.config import load_yaml, resolve_path

cfg = load_yaml(Path(r"__CONFIG__"))
cache_dir = resolve_path(cfg.get("paths", {}).get("hf_cache_dir", "training/cache/huggingface"))
cache_dir.mkdir(parents=True, exist_ok=True)
hub_cache_dir = cache_dir / "hub"
hub_cache_dir.mkdir(parents=True, exist_ok=True)
print(cache_dir)
'@.Replace("__CONFIG__", $Config) | python - | ForEach-Object {
    $env:HF_HOME = $_
}
$env:HF_HUB_CACHE = Join-Path $env:HF_HOME "hub"

Write-Host "HF_HOME=$env:HF_HOME"
Write-Host "HF_HUB_CACHE=$env:HF_HUB_CACHE"

for ($attempt = 1; $attempt -le $MaxRetries; $attempt++) {
    Write-Host "Downloading Unsloth model attempt $attempt/$MaxRetries ..."
    @'
from pathlib import Path
from huggingface_hub import snapshot_download
from htr_training.config import load_yaml, resolve_path

cfg = load_yaml(Path(r"__CONFIG__"))
repo_id = cfg["model"]["name_or_path"]
cache_dir = resolve_path(cfg.get("paths", {}).get("hf_cache_dir", "training/cache/huggingface"))
hub_cache_dir = cache_dir / "hub"
hub_cache_dir.mkdir(parents=True, exist_ok=True)
print(f"repo_id={repo_id}")
print(f"cache_dir={hub_cache_dir}")
path = snapshot_download(
    repo_id=repo_id,
    cache_dir=str(hub_cache_dir),
    resume_download=True,
    local_files_only=False,
)
print(f"snapshot={path}")
'@.Replace("__CONFIG__", $Config) | python -
    if ($LASTEXITCODE -eq 0) {
        Write-Host "Model download/cache completed."
        exit 0
    }
    Write-Host "Download attempt failed with exit code $LASTEXITCODE. Retrying in 20 seconds..."
    Start-Sleep -Seconds 20
}

throw "Model download failed after $MaxRetries attempts."
