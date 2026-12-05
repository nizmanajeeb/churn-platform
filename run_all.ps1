# Customer Churn Platform - Combined Launcher
# Starts both the FastAPI backend and the Vite React frontend concurrently from project root.

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "==========================================================" -ForegroundColor Yellow
Write-Host "     STARTING CUSTOMER CHURN PREDICTION PLATFORM" -ForegroundColor Yellow
Write-Host "==========================================================" -ForegroundColor Yellow

# Set PYTHONPATH so backend/src/churn resolves when running uvicorn from project root
$env:PYTHONPATH = Join-Path $PSScriptRoot "backend\src"

$backendProcess = Start-Process -FilePath ".\.venv\Scripts\python.exe" -ArgumentList "-m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000" -WorkingDirectory $PSScriptRoot -PassThru -NoNewWindow
Write-Host "Backend API started at: http://127.0.0.1:8000 (PID: $($backendProcess.Id))" -ForegroundColor Green

Set-Location (Join-Path $PSScriptRoot "frontend")
Write-Host "Starting Vite frontend dev server at: http://localhost:5173..." -ForegroundColor Cyan
npm run dev
