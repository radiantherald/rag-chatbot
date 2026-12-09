$ErrorActionPreference = "Stop"

if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    throw "Virtual environment not found. Run .\setup_offline.ps1 first."
}

Write-Host "Starting BBPS Circular Compliance Assistant on http://localhost:8000 ..." -ForegroundColor Cyan
.\.venv\Scripts\python.exe -m uvicorn api_server:app --host 0.0.0.0 --port 8000
