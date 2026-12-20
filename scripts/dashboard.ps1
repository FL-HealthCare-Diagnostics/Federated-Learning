# Start the read-only results dashboard (like "npm run dev").
# Usage, from the repository root:  .\scripts\dashboard.ps1            (port 8501, opens the browser)
#                                   .\scripts\dashboard.ps1 -Port 8600
#                                   .\scripts\dashboard.ps1 -NoBrowser
# Stop it with Ctrl+C.
param([int]$Port = 8501, [switch]$NoBrowser)

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$url = "http://localhost:$Port"
Write-Host "Dashboard: $url   (Ctrl+C to stop)" -ForegroundColor Cyan

# Headless mode skips Streamlit's first-run e-mail prompt; the browser is opened here once the app answers.
if (-not $NoBrowser) {
    $null = Start-Job -ArgumentList $url -ScriptBlock {
        param($u)
        for ($i = 0; $i -lt 60; $i++) {
            Start-Sleep -Milliseconds 500
            try { if ((Invoke-WebRequest -UseBasicParsing "$u/_stcore/health" -TimeoutSec 2).Content -eq "ok") { Start-Process $u; break } } catch {}
        }
    }
}

& "$root\.venv\Scripts\python.exe" -m streamlit run frontend/app.py `
    --server.port $Port --server.headless true --client.toolbarMode viewer --browser.gatherUsageStats false
