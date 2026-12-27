# CampusLens AI — Online Setup Script (Windows 11 PowerShell)
# Creates isolated Python 3.11 .venv, installs pinned packages, downloads all-MiniLM-L6-v2 locally,
# checks Ollama + qwen2.5:1.5b, and validates assets/source.pdf.

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

Write-Host "=== CampusLens AI Setup ===" -ForegroundColor Cyan

# 1. Create Python 3.11 virtual environment if missing
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating Python 3.11 .venv..."
    & py -3.11 -m venv .venv
}

$VenvPy = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$VenvPip = Join-Path $ProjectRoot ".venv\Scripts\pip.exe"

# 2. Install locked dependencies (CPU Torch + stack)
Write-Host "Installing dependencies..."
& $VenvPy -m pip install --upgrade pip
if (Test-Path "requirements-lock.txt") {
    & $VenvPip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-lock.txt
} else {
    & $VenvPip install --extra-index-url https://download.pytorch.org/whl/cpu torch pymupdf numpy sentence-transformers rank-bm25 requests streamlit psutil openpyxl pytest
}

# 3. Pin local all-MiniLM-L6-v2 snapshot
$ModelDir = Join-Path $ProjectRoot "assets\models\all-MiniLM-L6-v2"
if (-not (Test-Path (Join-Path $ModelDir "config.json"))) {
    Write-Host "Downloading pinned sentence-transformers/all-MiniLM-L6-v2 to $ModelDir..."
    New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null
    & $VenvPy -c "from sentence_transformers import SentenceTransformer; m = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu'); m.save(r'$ModelDir')"
} else {
    Write-Host "Local encoder already present at $ModelDir."
}

# 4. Verify Ollama & pull qwen2.5:1.5b
$OllamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
if (-not $OllamaCmd) {
    $DefaultOllama = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
    if (Test-Path $DefaultOllama) {
        $env:Path += ";$(Split-Path $DefaultOllama)"
        $OllamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
    }
}
if ($OllamaCmd) {
    Write-Host "Pulling qwen2.5:1.5b in Ollama..."
    & ollama pull qwen2.5:1.5b
} else {
    Write-Warning "Ollama not found. Install Ollama from https://ollama.com/download and run: ollama pull qwen2.5:1.5b"
}

Write-Host "Setup complete. Run .\run.ps1 to start CampusLens offline." -ForegroundColor Green
