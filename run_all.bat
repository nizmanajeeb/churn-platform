@echo off
cd /d "%~dp0"
echo ==========================================================
echo      STARTING CUSTOMER CHURN PREDICTION PLATFORM
echo ==========================================================

set "PYTHONPATH=%cd%\backend\src"
start "FastAPI Backend" .\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
echo Backend API started at http://127.0.0.1:8000

cd /d "%~dp0frontend"
echo Starting Frontend at http://localhost:5173
npm run dev
