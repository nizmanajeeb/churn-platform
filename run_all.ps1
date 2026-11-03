# Customer Churn Platform - Combined Launcher
# Starts both the FastAPI backend and the Vite React frontend concurrently.

Write-Host "==========================================================" -ForegroundColor Yellow
Write-Host "     STARTING CUSTOMER CHURN PREDICTION PLATFORM" -ForegroundColor Yellow
Write-Host "==========================================================" -ForegroundColor Yellow

$backendProcess = Start-Process -FilePath ".\.venv\Scripts\python.exe" -ArgumentList "-m uvicorn app.main:app --host 127.0.0.1 --port 8000" -PassThru -NoNewWindow
Write-Host "Backend API started at: http://127.0.0.1:8000 (PID: $($backendProcess.Id))" -ForegroundColor Green

Set-Location frontend
Write-Host "Starting Vite frontend dev server at: http://localhost:5173..." -ForegroundColor Cyan
npm run dev
