# Download the Nanbeige4.3-3B Q4_K_M GGUF into .\models (resumable).
#
# Usage:
#   .\scripts\download_model.ps1
#
# If the download is interrupted, run it again: curl resumes with -C -.
param(
    [string]$Repo = "Nanbeige/Nanbeige4.3-3B-GGUF",
    [string]$File = "Nanbeige4.3-3B-Q4_K_M.gguf"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$models = Join-Path $root "models"
$dest = Join-Path $models $File
New-Item -ItemType Directory -Force $models | Out-Null

$url = "https://huggingface.co/$Repo/resolve/main/$File?download=true"
$expected = 2793675360  # Q4_K_M size from the model card

if ((Test-Path $dest) -and ((Get-Item $dest).Length -eq $expected)) {
    Write-Host "already downloaded: $dest ($([math]::Round($expected / 1GB, 2)) GiB)"
    exit 0
}

Write-Host "downloading $File to $models"
& curl.exe -L --fail --retry 5 --retry-delay 3 -C - -o $dest $url
if ($LASTEXITCODE -ne 0) { throw "curl failed with exit code $LASTEXITCODE" }

$size = (Get-Item $dest).Length
if ($size -ne $expected) {
    throw "size mismatch: got $size bytes, expected $expected"
}

$magic = [System.Text.Encoding]::ASCII.GetString([System.IO.File]::ReadAllBytes($dest)[0..3])
if ($magic -ne "GGUF") { throw "not a GGUF file (magic: $magic)" }

Write-Host "ok: $dest ($([math]::Round($size / 1GB, 2)) GiB, GGUF)"
