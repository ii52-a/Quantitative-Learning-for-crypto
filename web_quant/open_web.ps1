param([switch]$NoBrowser, [switch]$Restart)
$ErrorActionPreference = 'Stop'
$webProjectPath = $PSScriptRoot
$workspacePath = Split-Path -Parent $webProjectPath
$pythonExecutable = Join-Path $workspacePath '.venv/Scripts/python.exe'
$timer = [Diagnostics.Stopwatch]::StartNew()
Write-Host "[1/3] Checking local files..."
$portable = Join-Path $workspacePath 'runtime/python.exe'
if (Test-Path -LiteralPath $portable) {
    $pythonExecutable = $portable
    $env:PYTHONPATH = Join-Path $workspacePath 'src'
    $env:PYTHONNOUSERSITE = '1'
}
$runtimeDirectory = Join-Path $webProjectPath 'runtime'
$serviceUrl = 'http://127.0.0.1:8765'

function Test-QuantService {
    try {
        $healthResult = Invoke-RestMethod -Uri "$serviceUrl/api/health" -TimeoutSec 2
        if ($healthResult.status -eq 'ok' -and $healthResult.project -eq $webProjectPath) {
            if ($env:QUANTLAB_WORKSPACE) {
                $current = Invoke-RestMethod -Uri "$serviceUrl/api/workspace" -TimeoutSec 2
                if ($current.workspace -ne [IO.Path]::GetFullPath($env:QUANTLAB_WORKSPACE)) {
                    throw 'Another workspace is running. Finish active jobs before switching.'
                }
            }
            return $true
        }
        throw 'Port 8765 is serving another application.'
    } catch [System.Net.WebException] {
        return $false
    }
}

if (-not (Test-Path -LiteralPath $pythonExecutable)) {
    throw 'Missing project .venv. Run web_quant/start.ps1 to set up the application.'
}
if (-not (Test-Path -LiteralPath (Join-Path $webProjectPath 'frontend/dist/index.html'))) {
    throw 'Missing frontend build. Run web_quant/start.ps1 first.'
}
Write-Host "[2/3] Checking service and workspace... $($timer.Elapsed.TotalSeconds)s"
if ($Restart -and (Test-QuantService)) {
    $jobStates = Invoke-RestMethod -Uri "$serviceUrl/api/jobs" -TimeoutSec 5
    $runningJobs = @($jobStates | Where-Object { $_.status -notin @('completed', 'failed', 'cancelled', 'interrupted') })
    if ($runningJobs.Count -gt 0) {
        throw 'Research tasks are active. Nothing was stopped; retry after they finish.'
    }
    $listener = Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction Stop | Select-Object -First 1
    $backendProcessId = $listener.OwningProcess
    $backendProcess = Get-CimInstance Win32_Process -Filter "ProcessId = $backendProcessId"
    if ($backendProcess.CommandLine -notlike '*web_quant/start.py*') {
        throw 'Unexpected service process. Refusing to stop it.'
    }
    Stop-Process -Id $backendProcessId -ErrorAction Stop
    Wait-Process -Id $backendProcessId -Timeout 5 -ErrorAction SilentlyContinue
}
if (-not (Test-QuantService)) {
    New-Item -ItemType Directory -Force -Path $runtimeDirectory | Out-Null
    $stdoutPath = Join-Path $runtimeDirectory 'server.stdout.log'
    $stderrPath = Join-Path $runtimeDirectory 'server.stderr.log'
    Start-Process -FilePath $pythonExecutable -ArgumentList @('-u', 'web_quant/start.py', '--port', '8765') -WorkingDirectory $workspacePath -WindowStyle Hidden -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath | Out-Null
    $serviceReady = $false
    $startupDeadline = (Get-Date).AddSeconds(30)
    while ((Get-Date) -lt $startupDeadline) {
        if (Test-QuantService) { $serviceReady = $true; break }
        Start-Sleep -Milliseconds 300
    }
    if (-not $serviceReady) {
        if (Test-Path -LiteralPath $stderrPath) { Get-Content -LiteralPath $stderrPath -Tail 25 | Write-Host }
        throw 'Backend startup failed. See web_quant/runtime/server.stderr.log. For a fresh demo, open TryDemo.cmd.'
    }
}
Write-Host "[3/3] Ready in $($timer.Elapsed.TotalSeconds)s: $serviceUrl"
if (-not $NoBrowser) { Start-Process $serviceUrl }
