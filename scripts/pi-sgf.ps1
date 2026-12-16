# Launch the Pi coding agent against the local SGF model.
#
# Usage (from any project directory):
#   .\scripts\pi-sgf.ps1
#   .\scripts\pi-sgf.ps1 -p "Explain this repo"
#
# Why the flags: Pi's full extension/skill/MCP toolset produces a ~12K-token
# system prompt, which does not fit the 8K llama.cpp window. This launcher keeps
# the four core coding tools (read, bash, edit, write) so the request stays
# around 3.5K tokens. Start the API first with .\scripts\serve.ps1.

$ErrorActionPreference = "Stop"

try {
    $health = Invoke-RestMethod -Uri "http://127.0.0.1:8090/health" -TimeoutSec 3
    if ($health.status -ne "ok") { throw "status not ok" }
} catch {
    Write-Host "SGF API is not running on http://127.0.0.1:8090." -ForegroundColor Red
    Write-Host "Start it first:  $PSScriptRoot\serve.ps1" -ForegroundColor Yellow
    exit 1
}

$pi = (Get-Command pi -ErrorAction Stop).Source
& $pi --model sgf/sgf-local --no-extensions --no-skills --no-mcp @args
exit $LASTEXITCODE
