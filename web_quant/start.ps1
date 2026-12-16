$ErrorActionPreference = 'Stop'
$webProject = $PSScriptRoot
$workspace = Split-Path -Parent $webProject
$python = Join-Path $workspace '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw '请先在原项目中安装 Python 依赖并创建 .venv。'
}
if (-not (Test-Path -LiteralPath (Join-Path $webProject 'frontend/dist/index.html'))) {
    Push-Location (Join-Path $webProject 'frontend')
    try {
        npm install
        if ($LASTEXITCODE -ne 0) { throw '前端依赖安装失败。' }
        npm run build
        if ($LASTEXITCODE -ne 0) { throw '前端构建失败。' }
    } finally {
        Pop-Location
    }
}
& $python -m pip install -r (Join-Path $webProject 'requirements.txt')
if ($LASTEXITCODE -ne 0) { throw 'Web 后端依赖安装失败。' }
Write-Host '浏览器打开 http://127.0.0.1:8765'
& $python (Join-Path $webProject 'start.py')
