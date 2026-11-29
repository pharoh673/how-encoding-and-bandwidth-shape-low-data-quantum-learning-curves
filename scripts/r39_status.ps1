# STATUS of the registered follow-ups R2-R6 (DECISIONS.md #39). Safe to run at any time, from any window:
#
#   powershell -ExecutionPolicy Bypass -File scripts\r39_status.ps1          (add -Smoke for the smoke test)
param([switch]$Smoke)
$Py = if ($env:QLOWDATA_PYTHON) { $env:QLOWDATA_PYTHON } else { (Get-Command python -CommandType Application -ErrorAction Stop).Source }
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:PYTHONPATH = Join-Path (Get-Location).Path "src"
$SmokeArg = @()
if ($Smoke) { $SmokeArg = @("--smoke") }
& $Py -m qlowdata.r39 status @SmokeArg
$venvDir = Split-Path -Parent (Split-Path -Parent $Py)
$procs = @(Get-Process -Name python -ErrorAction SilentlyContinue | Where-Object { $_.Path -and $_.Path.StartsWith($venvDir, [System.StringComparison]::OrdinalIgnoreCase) })
$pidFile = "results/r39/launcher.pid"
$launcher = $false
if (Test-Path $pidFile) { $lp = [int](Get-Content $pidFile | Select-Object -First 1); $launcher = [bool](Get-Process -Id $lp -ErrorAction SilentlyContinue) }
Write-Host ("launcher running: {0}; python processes: {1}" -f $(if ($launcher) { "yes" } else { "no" }), $procs.Count)
$last = Get-ChildItem "results/r39/logs/launcher_*.log" -ErrorAction SilentlyContinue | Sort-Object LastWriteTime | Select-Object -Last 1
if ($last) {
    Write-Host "last lines of $($last.Name):"
    Get-Content $last.FullName -Tail 6 | ForEach-Object { Write-Host "  $_" }
}
