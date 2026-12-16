# One-command launcher: loads Nanbeige4.3-3B, starts the SGF proxy, then opens
# the chat client. Servers are stopped when you exit the CLI (or press Ctrl+C).
#
# Usage:
#   .\scripts\run.ps1
#   .\scripts\run.ps1 -ProxyPort 8091
#
# Logs: logs\llama.out.log / llama.err.log / sgf.out.log / sgf.err.log
param(
    [int]$Port = 8080,
    [int]$ProxyPort = 8090,
    [string]$Device = "Vulkan0"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$model = Join-Path $root "models\Nanbeige4.3-3B-Q4_K_M.gguf"
if (-not (Test-Path $model)) {
    throw "model not found: $model. Run: hf download Nanbeige/Nanbeige4.3-3B-GGUF --include ""Nanbeige4.3-3B-Q4_K_M.gguf"" --local-dir models"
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
    "-c", "4096",
    "-ngl", "99",
    "-fa", "on",
    "-ctk", "q5_1", "-ctv", "q5_1",
    "--cache-reuse", "256",
    "-b", "512", "-ub", "128",
    "-np", "1",
    "--device", $Device,
    "--split-mode", "none",
    "--jinja",
    "--host", "127.0.0.1",
    "--port", "$Port"
)

Write-Host "Starting llama-server (ctx=4096, ngl=99, kv=q5_1, device=$Device)..."
$llamaProc = Start-Process -FilePath $llama -ArgumentList $llamaArgs `
    -RedirectStandardOutput (Join-Path $logDir "llama.out.log") `
    -RedirectStandardError (Join-Path $logDir "llama.err.log") `
    -WindowStyle Hidden -PassThru

$proxyProc = $null
try {
    if (-not (Wait-Healthy -Url "http://127.0.0.1:$Port/health" -Seconds 300 -Process $llamaProc)) {
        Write-Host ""
        Write-Host "llama-server failed to start. Last log lines:" -ForegroundColor Red
        Get-Content (Join-Path $logDir "llama.err.log") -Tail 40 -ErrorAction SilentlyContinue
        Get-Content (Join-Path $logDir "llama.out.log") -Tail 20 -ErrorAction SilentlyContinue
        Write-Host ""
        Write-Host "If this is CUDA out-of-memory, retry with fewer GPU layers:"
        Write-Host "  .\scripts\start_llama.ps1 -GpuLayers 32 -Ctx 3072"
        throw "llama-server did not become healthy"
    }
    Write-Host "llama-server ready on http://127.0.0.1:$Port" -ForegroundColor Green

    $env:SGF_PROXY_PORT = "$ProxyPort"
    $proxyArgs = @(
        "-m", "uvicorn", "sgf_local.server:app",
        "--host", "127.0.0.1",
        "--port", "$ProxyPort"
    )
    $proxyProc = Start-Process -FilePath (Get-Command python -ErrorAction Stop).Source -ArgumentList $proxyArgs `
        -RedirectStandardOutput (Join-Path $logDir "sgf.out.log") `
        -RedirectStandardError (Join-Path $logDir "sgf.err.log") `
        -WindowStyle Hidden -PassThru

    if (-not (Wait-Healthy -Url "http://127.0.0.1:$ProxyPort/health" -Seconds 90 -Process $proxyProc)) {
        Write-Host "SGF proxy failed to start. Last log lines:" -ForegroundColor Red
        Get-Content (Join-Path $logDir "sgf.err.log") -Tail 40 -ErrorAction SilentlyContinue
        throw "SGF proxy did not become healthy"
    }
    Write-Host "SGF proxy ready on http://127.0.0.1:$ProxyPort/v1" -ForegroundColor Green
    Write-Host ""

    python -m sgf_local.cli --url "http://127.0.0.1:$ProxyPort/v1/chat/completions"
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
