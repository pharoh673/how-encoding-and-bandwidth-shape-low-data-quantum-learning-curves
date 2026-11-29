# Stage 6: the full Tier 1 run.
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_stage6.ps1
#
# With a CUDA GPU the grid is shared by 9 CPU workers (this window) and one GPU process for the VQC (a second
# window that opens by itself). To pause: close BOTH windows. To resume: run this same command again; finished
# runs are never redone. Logs: results\logs\.
$ErrorActionPreference = "Continue"
$Py = if ($env:QLOWDATA_PYTHON) { $env:QLOWDATA_PYTHON } else { (Get-Command python -CommandType Application -ErrorAction Stop).Source }
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:PYTHONPATH = Join-Path (Get-Location).Path "src"
$Here = (Get-Location).Path
# git refuses repositories it considers "dubiously owned"; trust this one folder for these calls only
$Repo = $Here -replace '\\', '/'
function G { & git -c "safe.directory=$Repo" @args }

function Stop-Stage($msg) { Write-Host "STOPPED: $msg" -ForegroundColor Red; exit 1 }
function Step($msg) { Write-Host ""; Write-Host "=== $msg ($(Get-Date -Format 'yyyy-MM-dd HH:mm')) ===" -ForegroundColor Cyan }

# 0) nothing from an earlier session may still be running; the code must be the committed code
Step "Checking for running experiment processes"
$venvDir = Split-Path -Parent (Split-Path -Parent $Py)
$others = Get-Process -Name python -ErrorAction SilentlyContinue | Where-Object { $_.Path -and $_.Path.StartsWith($venvDir, [System.StringComparison]::OrdinalIgnoreCase) }
if ($others) { Stop-Stage "Python from $venvDir is still running (PID $($others.Id -join ', ')). Close the old experiment window(s), or end them in Task Manager, then start again." }

Step "Checking the preregistration commit"
$pre = G log -1 --format=%H -- PREREGISTRATION.md
if (-not $pre) { Stop-Stage "PREREGISTRATION.md is not committed (git log is empty)" }
G diff --quiet HEAD -- PREREGISTRATION.md configs src tests vendor data/raw
if ($LASTEXITCODE -ne 0) { Stop-Stage "PREREGISTRATION.md, the config or the code differ from the last commit (see: git status)" }
Write-Host "preregistration commit $pre; code at $(G log -1 --format=%h)"

# sleep stops the work: warn if Windows is set to sleep while plugged in
$m = $null
if (Get-Command powercfg -ErrorAction SilentlyContinue) {
    $m = powercfg /query SCHEME_CURRENT SUB_SLEEP STANDBYIDLE 2>$null | Select-String "Current AC Power Setting Index: 0x([0-9a-fA-F]+)"
}
if ($m) {
    $sec = [Convert]::ToInt32($m.Matches[0].Groups[1].Value, 16)
    if ($sec -ne 0) { Write-Host "WARNING: this PC sleeps after $([math]::Round($sec / 60)) min when plugged in, which pauses the run. Settings > System > Power > Screen and sleep > 'put my device to sleep after' = Never." -ForegroundColor Yellow }
    else { Write-Host "sleep when plugged in: never (good)" }
}

# 1) record the exact environment beside the output
Step "Recording the Python environment"
New-Item -ItemType Directory -Force -Path results/logs | Out-Null
& $Py -m pip freeze | Out-File -Encoding utf8 results/logs/tier1-environment.txt
if ($LASTEXITCODE -ne 0) { Stop-Stage "could not record the Python environment" }

# 2) tests
Step "Running the test suite"
& $Py -m pytest -q
if ($LASTEXITCODE -ne 0) { Stop-Stage "tests failed (results\logs\pytest_summary.txt)" }

# 3) cheap dataset-level parts (skipped when already done)
if (-not (Test-Path results\tier1\geometric_difference.csv)) {
    Step "Geometric difference g_CQ"
    & $Py -m qlowdata.run --config configs\tier1.yaml --geometric
    if ($LASTEXITCODE -ne 0) { Stop-Stage "geometric difference failed" }
}
Step "H2 fixed-hyperparameter KRR curves + eigenlearning theory (finished parts are skipped)"
& $Py -m qlowdata.run --config configs\tier1.yaml --h2
if ($LASTEXITCODE -ne 0) { Stop-Stage "H2 runs failed" }

# 4) main grid
Step "Main grid: 4 datasets x d in {4,8} x 8 N x 25 seeds x 11 models (+ random labels); VQC at d=8 up to N=512 (DECISIONS.md #35)"
& $Py -m qlowdata.run --config configs\tier1.yaml --clear-claims
& $Py -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"
if ($LASTEXITCODE -eq 0) {
    Write-Host "GPU found: VQC runs are shared between a GPU process and 9 CPU workers (this window)."
    $gpu = Start-Process -FilePath $Py -ArgumentList @("-m", "qlowdata.run", "--config", "configs\tier1.yaml", "--role", "gpu") -WorkingDirectory $Here -WindowStyle Hidden -PassThru
    Start-Sleep -Seconds 3
    try { $gpu.PriorityClass = [System.Diagnostics.ProcessPriorityClass]::AboveNormal } catch { }
    & $Py -m qlowdata.run --config configs\tier1.yaml --role cpu --reserve-gpu --n-jobs 9
    $cpuCode = $LASTEXITCODE
    if ($cpuCode -ne 0) { Stop-Stage "the CPU workers stopped (exit $cpuCode). Close the GPU window too, then run this script again to resume." }
    Write-Host "CPU share finished; waiting for the GPU process to finish its share ..."
    $gpu.WaitForExit()
    if ($gpu.ExitCode -ne 0) { Stop-Stage "the GPU process stopped (exit $($gpu.ExitCode)); see results\logs\tier1-gpu_*.log, then run this script again to resume." }
} else {
    Write-Host "No CUDA GPU available: everything runs on the CPU (10 workers)."
}
# whatever is left (nothing, after a complete hybrid session) is done here on the CPU
& $Py -m qlowdata.run --config configs\tier1.yaml
if ($LASTEXITCODE -ne 0) { Stop-Stage "main grid stopped; run this script again to resume" }

# 5) analysis (reads runs.parquet only)
Step "Section 4 analysis"
& $Py -m qlowdata.analysis --config configs\tier1.yaml --results results\tier1 --out figures\tier1
if ($LASTEXITCODE -ne 0) { Stop-Stage "analysis failed" }

Write-Host ""
Write-Host "Stage 6 finished: tables in results\tier1\analysis, figures in figures\tier1." -ForegroundColor Green
