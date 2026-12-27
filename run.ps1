# CampusLens AI — Offline Startup Script (Windows 11 PowerShell)
# Enforces offline HuggingFace/Transformers flags, disables telemetry,
# and verifies OLLAMA_NO_CLOUD=1 on loopback before launching Gradio.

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
$env:GRADIO_ANALYTICS_ENABLED = "False"
$env:TOKENIZERS_PARALLELISM = "false"
$env:OLLAMA_NO_CLOUD = "1"

Write-Host "Running CampusLens doctor..." -ForegroundColor Cyan
& $VenvPy -m campuslens doctor

Write-Host "Launching Gradio UI on http://127.0.0.1:7860 (offline)..." -ForegroundColor Green
& $VenvPy app.py
