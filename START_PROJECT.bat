@echo off
echo ============================================================
echo Starting Dairy ^& Medical Management System...
echo Node.js Version Required: v24.15.0
echo ============================================================
echo.

echo Launching Python FastAPI AI Service (http://127.0.0.1:8000)...
start "Gauseva AI Service" cmd /k "cd /d %~dp0 && uvicorn ai_service.app:app --host 127.0.0.1 --port 8000"

echo Launching Backend Server (http://localhost:5000)...
start "Dairy ^& Medical Backend" cmd /k "cd /d %~dp0server && npm run dev"

echo Launching Frontend Client (http://localhost:5173)...
start "Dairy ^& Medical Frontend" cmd /k "cd /d %~dp0client && npm run dev"

echo.
echo All services are launching in separate windows.
echo - AI Service:  http://127.0.0.1:8000/health
echo - Backend API: http://localhost:5000/api/health
echo - Frontend Web: http://localhost:5173
echo.
pause
