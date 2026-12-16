# Keep the OpenAI-compatible SGF API running for an external agent.
#
# Usage:
#   .\scripts\serve.ps1
#   .\scripts\serve.ps1 -Ctx 12288 -Budget 9000      # more room, more VRAM
#   .\scripts\serve.ps1 -BindHost 0.0.0.0            # WSL/Docker clients
#
# Endpoint: http://127.0.0.1:8090/v1
# Ctrl+C stops both servers. Logs: logs\llama.*.log, logs\sgf.*.log
param(
    [int]$Ctx = 16384,
    [int]$Budget = 13000,
    [int]$Port = 8080,
    [int]$ProxyPort = 8090,
    [string]$Device = "Vulkan0",
    [string]$BindHost = "127.0.0.1"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$model = Join-Path $root "models\Nanbeige4.3-3B-Q4_K_M.gguf"
if (-not (Test-Path $model)) {
    throw "model not found: $model"
}

$logDir = Join-Path $root "logs"
New-Item -ItemType Directory -Force $logDir | Out-Null

function Wait-Healthy {
    param([string]$Url, [int]$Seconds, [System.Diagnostics.Process]$Process)
    $deadline = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $deadline) {
        if ($Process -and $Process.HasExited) { return $false }
        try {
            $response = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 3
            if ($response.StatusCode -ge 200 -and $response.StatusCode -lt 300) { return $true }
        } catch { }
        Start-Sleep -Milliseconds 800
    }
    return $false
}

$llama = (Get-Command llama -ErrorAction Stop).Source
$llamaArgs = @(
    "serve",
    "-m", $model,
    "-c", "$Ctx",
    "-ngl", "99",
    "-fa", "on",
    "-ctk", "q5_1", "-ctv", "q5_1",
    "--cache-reuse", "256",
    "-b", "256", "-ub", "64",
    "-np", "1",
    "--device", $Device,
    "--split-mode", "none",
    "--jinja",
    "--host", "127.0.0.1",
    "--port", "$Port"
)

Write-Host "Starting llama-server (ctx=$Ctx, kv=q5_1, device=$Device)..."
$llamaProc = Start-Process -FilePath $llama -ArgumentList $llamaArgs `
    -RedirectStandardOutput (Join-Path $logDir "llama.out.log") `
    -RedirectStandardError (Join-Path $logDir "llama.err.log") `
    -WindowStyle Hidden -PassThru

# The proxy reads these before .env; environment wins.
$env:MAX_CONTEXT_TOKENS = "$Budget"
$env:SGF_PROXY_PORT = "$ProxyPort"
$env:SGF_PROXY_HOST = "$BindHost"
$env:SGF_LLAMA_EXTRA_PAYLOAD = '{"max_tokens":2048,"chat_template_kwargs":{"enable_thinking":false}}'

$proxyProc = $null
try {
    if (-not (Wait-Healthy -Url "http://127.0.0.1:$Port/health" -Seconds 300 -Process $llamaProc)) {
        Write-Host "llama-server failed to start:" -ForegroundColor Red
        Get-Content (Join-Path $logDir "llama.err.log") -Tail 30 -ErrorAction SilentlyContinue
        throw "llama-server did not become healthy"
    }
    Write-Host "llama-server ready on http://127.0.0.1:$Port" -ForegroundColor Green

    $proxyArgs = @(
        "-m", "uvicorn", "sgf_local.server:app",
        "--host", $BindHost,
        "--port", "$ProxyPort"
    )
    $proxyProc = Start-Process -FilePath (Get-Command python -ErrorAction Stop).Source -ArgumentList $proxyArgs `
        -RedirectStandardOutput (Join-Path $logDir "sgf.out.log") `
        -RedirectStandardError (Join-Path $logDir "sgf.err.log") `
        -WindowStyle Hidden -PassThru

    if (-not (Wait-Healthy -Url "http://127.0.0.1:$ProxyPort/health" -Seconds 90 -Process $proxyProc)) {
        Write-Host "SGF proxy failed to start:" -ForegroundColor Red
        Get-Content (Join-Path $logDir "sgf.err.log") -Tail 30 -ErrorAction SilentlyContinue
        throw "SGF proxy did not become healthy"
    }

    Write-Host ""
    Write-Host "OpenAI-compatible endpoint" -ForegroundColor Green
    Write-Host "  base URL : http://${BindHost}:$ProxyPort/v1"
    Write-Host "  model    : sgf-local (any model name is accepted)"
    Write-Host "  api key  : local (any value)"
    Write-Host "  context  : $Ctx tokens/request; prompt budget $Budget; reply cap 2048"
    Write-Host "  agent    : tool_calls/tool messages are passed through verbatim"
    Write-Host ""
    Write-Host "Long-term memory is unbounded on disk; the per-call context stays $Ctx."
    Write-Host "Press Ctrl+C to stop." -ForegroundColor Yellow
    Write-Host ""

    while ($true) {
        if ($llamaProc.HasExited) { throw "llama-server exited" }
        if ($proxyProc.HasExited) { throw "SGF proxy exited" }
        Start-Sleep -Seconds 5
    }
}
finally {
    Write-Host ""
    Write-Host "Stopping servers..."
    if ($proxyProc -and -not $proxyProc.HasExited) {
        Stop-Process -Id $proxyProc.Id -Force -ErrorAction SilentlyContinue
    }
    if ($llamaProc -and -not $llamaProc.HasExited) {
        Stop-Process -Id $llamaProc.Id -Force -ErrorAction SilentlyContinue
    }
}
