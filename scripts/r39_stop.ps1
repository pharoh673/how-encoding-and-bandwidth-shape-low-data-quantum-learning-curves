# STOP the registered follow-ups R2-R6 safely (DECISIONS.md #39), from any window:
#
#   powershell -ExecutionPolicy Bypass -File scripts\r39_stop.ps1
#
# Creates results\r39\STOP. Every experiment process stops within about 15 s (CPU workers and the GPU window);
# units that were running are dropped and redone on RESUME; finished runs are complete files and are kept. The
# launcher restores the sleep settings when it ends; if it is gone already, this script restores them.
$Py = if ($env:QLOWDATA_PYTHON) { $env:QLOWDATA_PYTHON } else { (Get-Command python -CommandType Application -ErrorAction Stop).Source }
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:PYTHONPATH = Join-Path (Get-Location).Path "src"
New-Item -ItemType Directory -Force -Path "results/r39" | Out-Null
"stop requested $(Get-Date -Format s)" | Out-File -Encoding ascii "results/r39/STOP"
Write-Host "STOP requested; waiting for the experiment processes to end (up to 2 min) ..."
$venvDir = Split-Path -Parent (Split-Path -Parent $Py)
$deadline = (Get-Date).AddMinutes(2)
do {
    Start-Sleep -Seconds 5
    $procs = @(Get-Process -Name python -ErrorAction SilentlyContinue | Where-Object { $_.Path -and $_.Path.StartsWith($venvDir, [System.StringComparison]::OrdinalIgnoreCase) })
} while ($procs.Count -gt 0 -and (Get-Date) -lt $deadline)
if ($procs.Count -gt 0) {
    Write-Host "$($procs.Count) python process(es) still running after 2 min; ending them (finished runs are safe)."
    $procs | Stop-Process -Force -ErrorAction SilentlyContinue
}
# give the launcher a moment to restore the sleep settings itself
$pidFile = "results/r39/launcher.pid"
for ($i = 0; $i -lt 12 -and (Test-Path $pidFile); $i++) {
    $lp = [int](Get-Content $pidFile | Select-Object -First 1)
    if (-not (Get-Process -Id $lp -ErrorAction SilentlyContinue)) { Remove-Item $pidFile -ErrorAction SilentlyContinue; break }
    Start-Sleep -Seconds 5
}
$backup = "results/r39/power_settings_backup.txt"
if ((Test-Path $backup) -and (Get-Command powercfg -ErrorAction SilentlyContinue)) {
    foreach ($line in Get-Content $backup) {
        $p = $line -split ' '
        if ($p.Count -ne 4) { continue }
        if ($p[2] -eq "AC") { powercfg /setacvalueindex SCHEME_CURRENT $p[0] $p[1] $p[3] 2>$null | Out-Null }
        else { powercfg /setdcvalueindex SCHEME_CURRENT $p[0] $p[1] $p[3] 2>$null | Out-Null }
    }
    powercfg /setactive SCHEME_CURRENT 2>$null | Out-Null
    Remove-Item $backup -ErrorAction SilentlyContinue
    Write-Host "sleep settings restored"
}
Write-Host "Stopped. Finished runs are saved. To continue, run the START command again (it removes the STOP file)." -ForegroundColor Green
