# Stop the local llama-server and SGF proxy started by run.ps1 / serve.ps1.
foreach ($port in @(8080, 8090)) {
    $owners = (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue).OwningProcess |
        Sort-Object -Unique
    foreach ($owner in $owners) {
        Stop-Process -Id $owner -Force -ErrorAction SilentlyContinue
        Write-Host "stopped port $port (pid $owner)"
    }
}
Get-Process -Name llama -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Write-Host "done"
