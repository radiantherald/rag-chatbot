$ErrorActionPreference = "Stop"

Write-Host "Setting up BBPS Circular Compliance Assistant offline from .\wheels ..." -ForegroundColor Cyan

if (-not (Test-Path ".\wheels")) {
    throw "Missing .\wheels directory. Make sure you copied the full project folder."
}

if (-not (Test-Path ".\.venv")) {
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        uv venv .venv --python 3.12 --seed
    } elseif (Get-Command py -ErrorAction SilentlyContinue) {
        py -3.12 -m venv .venv
    } else {
        python -m venv .venv
    }
}

Write-Host "Installing dependencies from .\wheels (offline)..." -ForegroundColor Cyan
if (Get-Command uv -ErrorAction SilentlyContinue) {
    uv pip install --python .\.venv\Scripts\python.exe --no-index --find-links .\wheels -r requirements.txt
} else {
    .\.venv\Scripts\python.exe -m pip install --no-index --find-links .\wheels -r requirements.txt
}

Write-Host ""
Write-Host "Setup complete!" -ForegroundColor Green
Write-Host "Before starting, ensure:" -ForegroundColor Yellow
Write-Host "  1. PostgreSQL is running with database 'vision_rag_db' and table 'users' (see auth.py)."
Write-Host "  2. Either Ollama is running locally (ollama pull gemma4:e4b-it-qat) OR .env has OPENROUTER_API_KEY."
Write-Host "Run .\start_app.ps1 to start the server on http://localhost:8000" -ForegroundColor Cyan
