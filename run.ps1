# CampusLens AI — Offline Startup Script (Windows 11 PowerShell)
# Enforces offline HuggingFace/Transformers flags, disables Streamlit telemetry,
# and verifies OLLAMA_NO_CLOUD=1 on loopback before launching Streamlit.

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$VenvPy = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    throw "Virtual environment not found. Run .\setup.ps1 first."
}

$env:HF_HUB_OFFLINE = "1"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:STREAMLIT_BROWSER_GATHER_USAGE_STATS = "false"
$env:TOKENIZERS_PARALLELISM = "false"
$env:OLLAMA_NO_CLOUD = "1"

Write-Host "Running CampusLens doctor..." -ForegroundColor Cyan
& $VenvPy -m campuslens doctor

Write-Host "Launching Streamlit on http://127.0.0.1:8501 (offline)..." -ForegroundColor Green
& $VenvPy -m streamlit run app.py --server.address 127.0.0.1 --server.headless true
