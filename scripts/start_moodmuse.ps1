"""Windows launcher script for MoodMuse (Backend + Frontend)."""

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root ".venv\Scripts\python.exe"

Write-Host "Starting MoodMuse Backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$Backend = Start-Process -FilePath $Python -ArgumentList "-m uvicorn app.main:app --host 127.0.0.1 --port 8000" -WorkingDirectory $Root -PassThru

Write-Host "Starting MoodMuse Frontend on http://localhost:5173 ..." -ForegroundColor Magenta
$Frontend = Start-Process -FilePath "npm" -ArgumentList "run dev" -WorkingDirectory (Join-Path $Root "frontend") -PassThru

Write-Host "`nMoodMuse is launching! Press Ctrl+C to stop both services.`n" -ForegroundColor Green
try {
    Wait-Process -Id $Backend.Id, $Frontend.Id
} finally {
    if (!$Backend.HasExited) { Stop-Process -Id $Backend.Id -Force }
    if (!$Frontend.HasExited) { Stop-Process -Id $Frontend.Id -Force }
}
