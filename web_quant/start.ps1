$ErrorActionPreference = 'Stop'
$workspace = Split-Path -Parent $PSScriptRoot
Push-Location $workspace
try {
    uv sync --locked --extra web
    if ($LASTEXITCODE -ne 0) { throw 'Python dependency installation failed.' }
    npm --prefix web_quant/frontend ci
    if ($LASTEXITCODE -ne 0) { throw 'Frontend dependency installation failed.' }
    npm --prefix web_quant/frontend run build
    if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed.' }
    Write-Host 'QuantLab Web http://127.0.0.1:8765'
    & (Join-Path $workspace '.venv/Scripts/python.exe') web_quant/start.py
} finally {
    Pop-Location
}
