# Windows launcher: starts the API, then the UI, and opens the browser only when both are ready.
#   powershell -ExecutionPolicy Bypass -File run.ps1
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$venv = "C:\ai-ecommerce-playground\.venv\Scripts\Activate.ps1"
$env:PYTHONPATH = "$root\src"
# Use 127.0.0.1, not "localhost": on Windows "localhost" tries IPv6 first and adds ~2 s to every request
$env:API_BASE_URL = "http://127.0.0.1:8000"

function Wait-Url($url, $name, $seconds = 120) {
    Write-Host "Waiting for $name " -NoNewline
    for ($i = 0; $i -lt $seconds; $i++) {
        try {
            Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 5 | Out-Null
            Write-Host " ready"
            return $true
        } catch {
            Write-Host "." -NoNewline
            Start-Sleep -Seconds 1
        }
    }
    Write-Host " not ready after $seconds s - check its window for errors"
    return $false
}

# 1. API
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root'; & '$venv'; python -m uvicorn ecomai.api.main:app --reload --app-dir src --host 127.0.0.1 --port 8000"
Wait-Url "http://127.0.0.1:8000/health" "API" | Out-Null

# 2. Website
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root'; & '$venv'; python -m streamlit run ui/app.py --server.headless true --server.address 127.0.0.1"
if (Wait-Url "http://127.0.0.1:8501" "website") { Start-Process "http://127.0.0.1:8501" }