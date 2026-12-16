# Start the SGF memory proxy on http://127.0.0.1:8090.
# Requires llama-server to be running on http://127.0.0.1:8080.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$port = if ($env:SGF_PROXY_PORT) { $env:SGF_PROXY_PORT } else { "8090" }
Write-Host "SGF proxy: http://127.0.0.1:$port/v1"
python -m uvicorn sgf_local.server:app --host 127.0.0.1 --port $port
