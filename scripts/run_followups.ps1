# Exploratory follow-ups M1-M5 and O1 (registered in DECISIONS.md #37 before they were run), then the three post-hoc
# checks of DECISIONS.md #38.
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_followups.ps1
#
# Reproduces results\followup\, results\robustness_bandwidth\ and figures\paper\ from the committed code and data.
# The main-grid rerun and the per-task steps (M1 dense curves, M4, O1, anisotropy, light cone) resume from their
# finished part files.
$ErrorActionPreference = "Continue"
$Py = if ($env:QLOWDATA_PYTHON) { $env:QLOWDATA_PYTHON } else { (Get-Command python -CommandType Application -ErrorAction Stop).Source }
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:PYTHONPATH = Join-Path (Get-Location).Path "src"
$Jobs = 10

function Run($label, [string[]]$argv) {
    Write-Host ""
    Write-Host "=== $label ($(Get-Date -Format 'yyyy-MM-dd HH:mm')) ===" -ForegroundColor Cyan
    & $Py @argv
    if ($LASTEXITCODE -ne 0) { Write-Host "STOPPED: $label failed (exit $LASTEXITCODE)" -ForegroundColor Red; exit 1 }
}

Run "M2 spectral diagnostics + MAGIC eigenlearning check" @("scripts\spectral_diagnostics.py", "--n-jobs", "$Jobs")
Run "M1 kernel models on the widened grid" @("-m", "qlowdata.run", "--config", "configs\robustness_bandwidth.yaml", "--n-jobs", "$Jobs")
Run "M1 dense fixed-bandwidth curves + small-gamma analysis" @("scripts\bandwidth_curves.py", "--n-jobs", "$Jobs")
Run "M3 scaling with d (no training)" @("scripts\dsweep.py")
Run "M4 double-descent location" @("scripts\double_descent.py", "--n-jobs", "$Jobs")
Run "O1 classical models on ZZ phase features" @("scripts\phase_features.py", "--n-jobs", "$Jobs")
Run "M1 analysis (branch rule)" @("scripts\robustness_analysis.py")
Run "M5 equivalence tests + per-N tables" @("scripts\equivalence_tests.py")
# post hoc, not registered (DECISIONS.md #38)
Run "Post hoc: MAGIC class-balance check" @("scripts\magic_balance_check.py")
Run "Post hoc: small-gamma anisotropy check" @("scripts\anisotropy_check.py", "--n-jobs", "$Jobs")
Run "Post hoc: VQC-L1 light-cone check" @("scripts\light_cone_check.py", "--n-jobs", "$Jobs")
Run "Figures F1-F6" @("scripts\make_figures.py")
Write-Host ""
Write-Host "Follow-ups finished: results\followup, results\robustness_bandwidth, figures\paper." -ForegroundColor Green
