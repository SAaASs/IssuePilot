param([switch]$NoBrowser, [switch]$SkipLocalServices)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
$url = 'http://127.0.0.1:8000'
$logs = Join-Path $env:LOCALAPPDATA 'IssuePilot'
New-Item -ItemType Directory -Force -Path $logs | Out-Null
if (!$env:DATABASE_URL) {
    $env:DATABASE_URL = & $python -c "from dotenv import dotenv_values; print(dotenv_values('.env').get('DATABASE_URL') or '')"
}
if (!$env:DATABASE_URL) { . "$PSScriptRoot\dev_postgres.ps1" }
function Test-IssuePilotEndpoint($endpoint) {
    try { Invoke-RestMethod $endpoint -TimeoutSec 2 | Out-Null; return $true }
    catch { return $false }
}
function Start-IssuePilotDependencies {
    $local = & $python -c "import os; from dotenv import load_dotenv; load_dotenv('.env'); print(' '.join(k for k,p in [('OLLAMA_URL',11434),('QDRANT_URL',6333)] if os.getenv(k,'http://localhost:'+str(p)).rstrip('/') in ('http://localhost:'+str(p),'http://127.0.0.1:'+str(p))))"
    if ($local -match 'OLLAMA_URL' -and !(Test-IssuePilotEndpoint 'http://127.0.0.1:11434/api/tags') -and (Get-Command ollama.exe -ErrorAction SilentlyContinue)) {
        Start-Process -FilePath 'ollama.exe' -ArgumentList 'serve' -WindowStyle Hidden
    }
    if ($local -notmatch 'QDRANT_URL' -or (Test-IssuePilotEndpoint 'http://127.0.0.1:6333/collections')) { return }
    if (!(Get-Command docker.exe -ErrorAction SilentlyContinue)) { return }
    $desktop = Join-Path $env:ProgramFiles 'Docker\Docker\Docker Desktop.exe'
    if (!(Test-Path '\\.\pipe\dockerDesktopLinuxEngine') -and (Test-Path $desktop) -and !(Get-Process 'Docker Desktop' -ErrorAction SilentlyContinue)) {
        Start-Process -FilePath $desktop -WindowStyle Hidden
    }
    $deadline = (Get-Date).AddSeconds(45)
    while (!(Test-Path '\\.\pipe\dockerDesktopLinuxEngine') -and (Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 1
    }
    if (!(Test-Path '\\.\pipe\dockerDesktopLinuxEngine')) { return }
    $engine = 'npipe:////./pipe/dockerDesktopLinuxEngine'
    $containers = docker.exe --host $engine ps -a --format '{{.Names}} {{.Image}} {{.State}}'
    if ($LASTEXITCODE -ne 0) { return }
    foreach ($name in @('issuepilot-web-qdrant','qdrant')) {
        if ($containers -match "^$name qdrant/qdrant(:\S+)? running$") { break }
        if ($containers -match "^$name qdrant/qdrant(:\S+)? (exited|created)$") {
            docker.exe --host $engine start $name | Out-Null
            break
        }
    }
}
if (!$SkipLocalServices) {
    try { Start-IssuePilotDependencies }
    catch { Write-Warning 'Check local Qdrant and Ollama on the diagnostics page.' }
}
if (!(Test-Path 'frontend\dist\index.html')) {
    if (!(Test-Path 'frontend\node_modules\.bin\vite.cmd')) {
        npm.cmd --prefix frontend ci
        if ($LASTEXITCODE) { throw 'npm ci failed' }
    }
    npm.cmd --prefix frontend run build
    if ($LASTEXITCODE) { throw 'Frontend build failed' }
}
function Start-IssuePilotService($name, $arguments) {
    Start-Process -FilePath $python -ArgumentList $arguments -WindowStyle Hidden -WorkingDirectory (Get-Location).Path -PassThru -RedirectStandardOutput (Join-Path $logs "$name.out.log") -RedirectStandardError (Join-Path $logs "$name.err.log")
}
function Test-IssuePilotServer {
    try { return (Invoke-RestMethod "$url/openapi.json" -TimeoutSec 2).info.title -eq 'IssuePilot' }
    catch { return $false }
}
if (!(Test-IssuePilotServer)) {
    $api = Start-IssuePilotService 'api' @('-m','uvicorn','backend.api:app','--host','127.0.0.1','--port','8000')
    $deadline = (Get-Date).AddSeconds(30)
    while (!(Test-IssuePilotServer)) {
        if ($api.HasExited -or (Get-Date) -gt $deadline) { throw "API unavailable. See $logs\api.err.log" }
        Start-Sleep -Milliseconds 300
    }
}
Invoke-RestMethod "$url/api/repositories" -TimeoutSec 10 | Out-Null
$workerPidFile = Join-Path $logs 'worker.pid'
$running = $false
if (Test-Path $workerPidFile) {
    $workerId = [int](Get-Content $workerPidFile)
    $running = (Get-CimInstance Win32_Process -Filter "ProcessId=$workerId").CommandLine -match 'backend\.worker'
}
if (!$running) {
    $worker = Start-IssuePilotService 'worker' @('-m','backend.worker')
    Set-Content $workerPidFile $worker.Id
}
Write-Output "IssuePilot: $url"
if (!$NoBrowser) { Start-Process $url }
