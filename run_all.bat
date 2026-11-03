@echo off
echo ==========================================================
echo      STARTING CUSTOMER CHURN PREDICTION PLATFORM
echo ==========================================================

start "FastAPI Backend" .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
echo Backend API started at http://127.0.0.1:8000

cd frontend
echo Starting Frontend at http://localhost:5173
npm run dev
