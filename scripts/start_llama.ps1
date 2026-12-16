# Start llama-server with Nanbeige4.3-3B Q4_K_M, tuned for a 4 GB RTX 3050.
#
# Usage:
#   .\scripts\start_llama.ps1
#   .\scripts\start_llama.ps1 -Ctx 3072 -GpuLayers 32   # if you hit CUDA OOM
#
# Foreground process; Ctrl+C stops it.
param(
    [int]$Ctx = 4096,
    [int]$GpuLayers = 99,
    [string]$KvType = "q5_1",
    [int]$Batch = 512,
    [int]$Ubatch = 128,
    [string]$Device = "Vulkan0",
    [int]$Port = 8080
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$model = Join-Path $root "models\Nanbeige4.3-3B-Q4_K_M.gguf"

if (-not (Test-Path $model)) {
    throw "model not found: $model (run: hf download Nanbeige/Nanbeige4.3-3B-GGUF --include ""Nanbeige4.3-3B-Q4_K_M.gguf"" --local-dir models)"
}

$llama = (Get-Command llama -ErrorAction Stop).Source
Write-Host "llama-server: $model"
Write-Host "ctx=$Ctx ngl=$GpuLayers kv=$KvType batch=$Batch/$Ubatch device=$Device port=$Port"
Write-Host "thinking is disabled per-request by the SGF proxy (.env SGF_LLAMA_EXTRA_PAYLOAD)"

& $llama serve `
    -m $model `
    -c $Ctx `
    -ngl $GpuLayers `
    -fa on `
    -ctk $KvType -ctv $KvType `
    --cache-reuse 256 `
    -b $Batch -ub $Ubatch `
    -np 1 `
    --device $Device `
    --split-mode none `
    --jinja `
    --host 127.0.0.1 `
    --port $Port
