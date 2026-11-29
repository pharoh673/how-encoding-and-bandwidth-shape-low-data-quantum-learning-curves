# Registered follow-ups R2-R6 (DECISIONS.md #39): one launcher for the whole unattended run.
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_r39.ps1 -Smoke    # SMOKE: tiny end-to-end test (~10 min)
#   powershell -ExecutionPolicy Bypass -File scripts\run_r39.ps1           # START, and RESUME (same command)
#   powershell -ExecutionPolicy Bypass -File scripts\r39_status.ps1        # STATUS
#   powershell -ExecutionPolicy Bypass -File scripts\r39_stop.ps1          # STOP (safe stop)
#
# Order: tests -> data/caches -> R2 pilot (1 seed, all N, HM d = 4 + Ad-hoc d = 8; GPU and CPU) -> projection and
# the registered fallback -> full R2 on the GPU (own window) while the CPU runs R3, R4, R5 -> the CPU joins R2 ->
# R6 -> leftovers. Every finished run is a part file; rerunning this command skips finished runs. Windows is kept
# awake and the sleep settings are restored at the end. New results go to results\r39\ only.
param([switch]$Smoke)
$ErrorActionPreference = "Continue"
$Py = if ($env:QLOWDATA_PYTHON) { $env:QLOWDATA_PYTHON } else { (Get-Command python -CommandType Application -ErrorAction Stop).Source }
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:PYTHONPATH = Join-Path (Get-Location).Path "src"
$Here = (Get-Location).Path
$Repo = $Here -replace '\\', '/'
function G { & git -c "safe.directory=$Repo" @args }

$R39 = Join-Path $Here "results/r39"
$Logs = Join-Path $R39 "logs"
New-Item -ItemType Directory -Force -Path $Logs | Out-Null
$Stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$Mode = if ($Smoke) { "smoke" } else { "run" }
$Transcript = Join-Path $Logs "launcher_${Mode}_$Stamp.log"
Start-Transcript -Path $Transcript -Append | Out-Null
$StopFile = Join-Path $R39 "STOP"
$PidFile = Join-Path $R39 "launcher.pid"
$PowerBackup = Join-Path $R39 "power_settings_backup.txt"
$SmokeArg = @()
if ($Smoke) { $SmokeArg = @("--smoke") }
$Sfx = if ($Smoke) { "_smoke" } else { "" }
$TimingRef = Join-Path $R39 "timing_reference$Sfx.json"
$FallbackFile = Join-Path $R39 "r2_fallback$Sfx.json"
$Guard = @("--guard", "--timing-ref", $TimingRef, "--stop-file", $StopFile)
$Cfg = [ordered]@{ r2 = "configs/r39/r2.yaml"; r3_s100 = "configs/r39/r3_s100.yaml"; r3_s1000 = "configs/r39/r3_s1000.yaml";
                   r3_s10000 = "configs/r39/r3_s10000.yaml"; r4 = "configs/r39/r4.yaml"; r5_k1 = "configs/r39/r5_k1.yaml";
                   r5_k2 = "configs/r39/r5_k2.yaml"; r6 = "configs/r39/r6.yaml" }
$CpuQueue = @("r3_s100", "r3_s1000", "r3_s10000", "r4", "r5_k1", "r5_k2")
$Outcome = [ordered]@{}
$Completed = $false
$GpuProc = $null

function Step($msg) { Write-Host ""; Write-Host "=== $msg ($(Get-Date -Format 'yyyy-MM-dd HH:mm')) ===" -ForegroundColor Cyan }
function Fail($msg) { Write-Host "STOPPED: $msg" -ForegroundColor Red; throw "r39-stop" }
function ExpRoot($name) { $sub = if ($Smoke) { "smoke" } else { "runs" }; return Join-Path $R39 "$name/$sub" }
function ExpStopped($name) { return (Test-Path (Join-Path (ExpRoot $name) "STOP")) }
function Note($name, $code) {
    switch ($code) {
        0 { $Outcome[$name] = "ok" }
        4 { $Outcome[$name] = "STOPPED by rule 1 (more than 5 % failed runs)" }
        5 { $Outcome[$name] = "STOPPED by rule 2 (a run over 3 x its reference time)" }
        6 { if (Test-Path $StopFile) { $Outcome[$name] = "stopped on request (STOP)" } else { $Outcome[$name] = "stopped (its other process hit a rule)" } }
        default { $Outcome[$name] = "exited with code $code (see results\r39\$name\logs)" }
    }
    if ($code -ne 0) { Write-Host "[$name] $($Outcome[$name])" -ForegroundColor Yellow }
}
function UserStop { if (Test-Path $StopFile) { Write-Host "STOP file found: stopping (finished runs are saved; START/RESUME continues)." -ForegroundColor Yellow; throw "r39-stop" } }
function RunPy($name, [string[]]$argv) {
    UserStop
    & $Py @argv | Out-Host
    $c = $LASTEXITCODE
    Note $name $c
    UserStop
    return $c
}

# ----------------------------------------------------------------------------- power settings
$PowerItems = @(@("SUB_SLEEP", "STANDBYIDLE"), @("SUB_SLEEP", "HIBERNATEIDLE"))
function Get-PowerIndex($sub, $set, $which) {
    $out = powercfg /query SCHEME_CURRENT $sub $set 2>$null
    $m = $out | Select-String "Current $which Power Setting Index: 0x([0-9a-fA-F]+)"
    if ($m) { return [Convert]::ToInt64($m.Matches[0].Groups[1].Value, 16) }
    return $null
}
function Disable-Sleep {
    try {
        Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);' -ErrorAction SilentlyContinue
        [Win32.Power]::SetThreadExecutionState([uint32]2147483649) | Out-Null     # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    } catch { }
    if (-not (Get-Command powercfg -ErrorAction SilentlyContinue)) { Write-Host "powercfg not found; relying on the keep-awake request only"; return }
    if (-not (Test-Path $PowerBackup)) {     # keep the oldest backup: a crashed session must not overwrite the original values
        $lines = @()
        foreach ($it in $PowerItems) { foreach ($w in @("AC", "DC")) {
            $v = Get-PowerIndex $it[0] $it[1] $w
            if ($null -ne $v) { $lines += "$($it[0]) $($it[1]) $w $v" } } }
        $lines | Out-File -Encoding ascii $PowerBackup
    }
    foreach ($it in $PowerItems) {
        powercfg /setacvalueindex SCHEME_CURRENT $it[0] $it[1] 0 2>$null | Out-Null
        powercfg /setdcvalueindex SCHEME_CURRENT $it[0] $it[1] 0 2>$null | Out-Null
    }
    powercfg /setactive SCHEME_CURRENT 2>$null | Out-Null
    $now = Get-PowerIndex "SUB_SLEEP" "STANDBYIDLE" "AC"
    if ($now -eq 0) { Write-Host "sleep: off for this run (original settings saved in results\r39\power_settings_backup.txt)" }
    else { Write-Host "WARNING: could not switch sleep off ($now s); the keep-awake request still holds while this window is open" -ForegroundColor Yellow }
}
function Restore-Sleep {
    try { [Win32.Power]::SetThreadExecutionState([uint32]2147483648) | Out-Null } catch { }
    if (-not (Test-Path $PowerBackup)) { return }
    foreach ($line in Get-Content $PowerBackup) {
        $p = $line -split ' '
        if ($p.Count -ne 4) { continue }
        if ($p[2] -eq "AC") { powercfg /setacvalueindex SCHEME_CURRENT $p[0] $p[1] $p[3] 2>$null | Out-Null }
        else { powercfg /setdcvalueindex SCHEME_CURRENT $p[0] $p[1] $p[3] 2>$null | Out-Null }
    }
    powercfg /setactive SCHEME_CURRENT 2>$null | Out-Null
    Remove-Item $PowerBackup -ErrorAction SilentlyContinue
    Write-Host "sleep settings restored"
}
function Start-Py([string[]]$argv) {
    $sp = @{ FilePath = $Py; ArgumentList = $argv; WorkingDirectory = $Here; PassThru = $true }
    if ($env:OS -eq "Windows_NT") { $sp.WindowStyle = "Hidden" }
    $p = Start-Process @sp
    $null = $p.Handle      # keeps the exit code readable after the process ends
    return $p
}
function FileHash($p) { if (Test-Path $p) { return (Get-FileHash -Algorithm SHA256 $p).Hash } return "absent" }

try {
    Step ("Registered follow-ups R2-R6 (DECISIONS.md #39)" + $(if ($Smoke) { " -- SMOKE TEST" } else { "" }))
    Write-Host "log: $Transcript"
    # 0) nothing from an earlier session may still be running; the code must be the committed code
    $venvDir = Split-Path -Parent (Split-Path -Parent $Py)
    $others = Get-Process -Name python -ErrorAction SilentlyContinue | Where-Object { $_.Path -and $_.Path.StartsWith($venvDir, [System.StringComparison]::OrdinalIgnoreCase) }
    if ($others) { Fail "Python from $venvDir is still running (PID $($others.Id -join ', ')). Run scripts\r39_stop.ps1 (or close the old windows), then start again." }
    "$PID" | Out-File -Encoding ascii $PidFile
    if (Test-Path $StopFile) { Remove-Item $StopFile; Write-Host "removed an old STOP request" }
    foreach ($k in $Cfg.Keys) { $s = Join-Path (ExpRoot $k) "STOP"; if (Test-Path $s) { Remove-Item $s; Write-Host "[$k] removed the stop mark of an earlier session; retrying it" } }

    Step "Checking the registration commit (DECISIONS.md #39) and that the code is committed"
    $reg = G show HEAD:DECISIONS.md 2>$null | Select-String -Pattern "^39\. "
    if (-not $reg) { Fail "DECISIONS.md #39 is not in the last commit" }
    G diff --quiet HEAD -- DECISIONS.md PREREGISTRATION.md configs src tests vendor data/raw data/processed data/r39 scripts
    if ($LASTEXITCODE -ne 0) { Fail "code, configs or data differ from the last commit (see: git status)" }
    Write-Host "DECISIONS #39 registered in commit $(G log -1 --format=%h -- DECISIONS.md); code at $(G log -1 --format=%h)"
    $T1 = @("results/tier1/runs_all.parquet", "results/robustness_bandwidth/tier1/runs_all.parquet")
    $T1Hash = @{}
    foreach ($f in $T1) { $T1Hash[$f] = FileHash $f }

    Disable-Sleep

    # 1) pre-launch tests: the whole suite (includes tests\test_r39.py), then the R4 bandwidths on this machine's data
    Step "Pre-launch tests (pytest; R2 feature-map and dependence tests, R6 dependence test, shots, grids, stop rules)"
    & $Py -m pytest -q
    if ($LASTEXITCODE -ne 0) { Fail "pre-launch tests failed (details: results\logs\pytest_summary.txt). Nothing was launched." }
    & $Py -m qlowdata.r39 verify-r4
    if ($LASTEXITCODE -ne 0) { Fail "the R4 bandwidths do not reproduce on this machine's data. Nothing was launched." }

    # 2) data and statevector caches for every config (R4 builds its own cache once; R5 data are committed)
    Step "Data and statevector caches"
    foreach ($k in $Cfg.Keys) {
        & $Py -m qlowdata.run --config $Cfg[$k] --prepare-only @SmokeArg
        if ($LASTEXITCODE -ne 0) { Fail "preparing $k failed. Nothing was launched." }
    }
    G diff --quiet HEAD -- data
    if ($LASTEXITCODE -ne 0) { Fail "preparing the data changed a committed data file (see: git status). Nothing was launched." }
    foreach ($k in $Cfg.Keys) { & $Py -m qlowdata.run --config $Cfg[$k] --clear-claims @SmokeArg | Out-Null }
    & $Py -m qlowdata.r39 timing-ref @SmokeArg
    if ($LASTEXITCODE -ne 0) { Fail "could not write the timing reference" }

    & $Py -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"
    $HasGpu = ($LASTEXITCODE -eq 0)
    if ($env:QLOWDATA_TEST_HYBRID -eq "1") { $HasGpu = $true }   # tests only (with QLOWDATA_GPU_ROLE_DEVICE=cpu)
    if ($HasGpu) { Write-Host "GPU found: R2 is shared between a GPU process (own window) and 9 CPU workers." }
    else { Write-Host "No CUDA GPU: everything runs on 10 CPU workers." -ForegroundColor Yellow }
    $Jobs = if ($HasGpu) { 9 } else { 10 }

    # 3) R2 pilot: 1 seed, all N, Hidden Manifold d = 4 and Ad-hoc ZZ d = 8 (the GPU takes Ad-hoc d = 8, N = 256, 512)
    $CapArg = @()
    $R2ok = $true
    if (Test-Path $FallbackFile) {
        Step "R2 pilot: already done (decision in $FallbackFile)"
    } else {
        Step "R2 pilot (seed 0): CPU part here, GPU part in its own window"
        $t0 = Get-Date
        if ($Smoke) { $gpuSel = @("--N", "16"); $cpuSel = @("--N", "8") }
        else { $gpuSel = @("--seeds", "0", "--panels", "adhoc_zz:8", "--N", "256,512")
               $cpuSel = @("--seeds", "0", "--panels", "hidden_manifold:4,adhoc_zz:8", "--reserve-gpu", "--longest-first") }
        $gp = $null
        if ($HasGpu) {
            $gp = Start-Py (@("-m", "qlowdata.run", "--config", $Cfg.r2, "--role", "gpu") + $SmokeArg + $gpuSel + $Guard)
        } elseif ($Smoke) { $cpuSel = @() }
        else { $cpuSel = @("--seeds", "0", "--panels", "hidden_manifold:4,adhoc_zz:8") }
        $c = RunPy "r2_pilot_cpu" (@("-m", "qlowdata.run", "--config", $Cfg.r2, "--role", "cpu", "--n-jobs", "$Jobs") + $SmokeArg + $cpuSel + $Guard)
        if ($gp) { $gp.WaitForExit(); Note "r2_pilot_gpu" $gp.ExitCode; UserStop; if ($gp.ExitCode -ne 0) { $R2ok = $false } }
        if ($c -ne 0) { $R2ok = $false }
        $elapsed = ((Get-Date) - $t0).TotalHours
        & $Py -m qlowdata.r39 timing-ref @SmokeArg
        if ($R2ok) {
            $eh = [string]::Format([Globalization.CultureInfo]::InvariantCulture, "{0:F3}", $elapsed)
            $proj = & $Py -m qlowdata.r39 project @SmokeArg --pilot-elapsed-h $eh
            $proj | ForEach-Object { Write-Host $_ }
            if ($LASTEXITCODE -ne 0) { $R2ok = $false; $Outcome["r2"] = "skipped: the pilot is incomplete or its projection failed (see above)"; Write-Host "R2 is skipped, the other runs go on." -ForegroundColor Red }
        } else { $Outcome["r2"] = "skipped: the pilot did not finish cleanly (see results\r39\r2\logs)"; Write-Host "R2 pilot failed: R2 is skipped, the other runs go on." -ForegroundColor Red }
    }
    if ($R2ok -and (Test-Path $FallbackFile)) {
        $dec = Get-Content $FallbackFile -Raw | ConvertFrom-Json
        if ($dec.fallback) { $CapArg = @("--cap-d8", "$($dec.cap_d8)"); Write-Host "R2: registered fallback in force, d = 8 capped at N <= $($dec.cap_d8) (projection $([math]::Round($dec.projection_h, 1)) h)" -ForegroundColor Yellow }
        else { Write-Host "R2: full grid (projection $([math]::Round($dec.projection_h, 1)) h <= $($dec.threshold_h) h)" }
    }

    # 4) full R2 on the GPU (own window) while the CPU runs R3, R4, R5
    if ($R2ok -and $HasGpu -and -not (ExpStopped "r2")) {
        Step "R2 on the GPU (own window, log in results\r39\r2\logs)"
        $GpuProc = Start-Py (@("-m", "qlowdata.run", "--config", $Cfg.r2, "--role", "gpu") + $SmokeArg + $CapArg + $Guard)
        Start-Sleep -Seconds 3
        try { $GpuProc.PriorityClass = [System.Diagnostics.ProcessPriorityClass]::AboveNormal } catch { }
    }
    foreach ($k in $CpuQueue) {
        if (ExpStopped $k) { continue }
        Step "$k on $Jobs CPU workers"
        $null = RunPy $k (@("-m", "qlowdata.run", "--config", $Cfg[$k], "--n-jobs", "$Jobs") + $SmokeArg + $Guard)
    }

    # 5) the CPU joins R2 (cheapest units first, meets the GPU in the middle), then R6
    if ($R2ok -and -not (ExpStopped "r2")) {
        Step "R2 on $Jobs CPU workers"
        $r2args = @("-m", "qlowdata.run", "--config", $Cfg.r2, "--role", "cpu", "--n-jobs", "$Jobs") + $SmokeArg + $CapArg + $Guard
        if ($GpuProc -and -not $GpuProc.HasExited) { $r2args += "--reserve-gpu" }
        $null = RunPy "r2" $r2args
    }
    if (-not (ExpStopped "r6")) {
        Step "R6 on $Jobs CPU workers"
        $null = RunPy "r6" (@("-m", "qlowdata.run", "--config", $Cfg.r6, "--n-jobs", "$Jobs") + $SmokeArg + $Guard)
    }
    if ($GpuProc) {
        Step "Waiting for the GPU process to finish its share of R2"
        while (-not $GpuProc.HasExited) { Start-Sleep -Seconds 30; UserStop }
        Note "r2_gpu" $GpuProc.ExitCode
        UserStop
    }

    # 6) leftovers (units of a stopped or crashed process; nothing after a clean session), all on the CPU
    Step "Leftovers on 10 CPU workers (finished runs are skipped)"
    foreach ($k in (@("r2") + $CpuQueue + @("r6"))) {
        if ($k -eq "r2" -and -not $R2ok) { continue }
        if (ExpStopped $k) { continue }
        & $Py -m qlowdata.run --config $Cfg[$k] --clear-claims @SmokeArg | Out-Null
        $extra = if ($k -eq "r2") { $CapArg } else { @() }
        $c = RunPy "${k}_leftovers" (@("-m", "qlowdata.run", "--config", $Cfg[$k], "--n-jobs", "10") + $SmokeArg + $extra + $Guard)
        if ($c -eq 0) { $Outcome.Remove("${k}_leftovers") }
    }

    # 7) smoke only: the STOP mechanism itself (a run must refuse to start while STOP exists, exit code 6)
    if ($Smoke) {
        Step "Smoke: checking the STOP mechanism"
        "smoke test" | Out-File -Encoding ascii $StopFile
        & $Py -m qlowdata.run --config $Cfg.r6 --smoke @Guard | Out-Null
        $sc = $LASTEXITCODE
        Remove-Item $StopFile
        if ($sc -ne 6) { $Outcome["stop_mechanism"] = "FAILED (exit $sc, expected 6)" } else { $Outcome["stop_mechanism"] = "ok" }
        Write-Host "STOP file -> exit code $sc (expected 6)"
    }

    Step "Status"
    & $Py -m qlowdata.r39 status @SmokeArg
    foreach ($f in $T1) {
        if ((FileHash $f) -ne $T1Hash[$f]) { Write-Host "WARNING: $f changed during the session!" -ForegroundColor Red; $Outcome["tier1_files"] = "CHANGED" }
    }
    if (-not $Outcome.Contains("tier1_files")) { Write-Host "Tier 1 result files unchanged (SHA-256 checked)." }
    $Completed = $true
} catch {
    if ("$_" -ne "r39-stop") { Write-Host "launcher error: $_" -ForegroundColor Red; $Outcome["launcher"] = "error: $_" }
} finally {
    if (-not $Completed) {
        # interrupted (Ctrl+C, an error or a STOP request): make every other process stop as well
        if (-not (Test-Path $StopFile)) { "launcher interrupted" | Out-File -Encoding ascii $StopFile }
        if ($GpuProc -and -not $GpuProc.HasExited) { Write-Host "asking the GPU process to stop ..."; $GpuProc.WaitForExit(60000) | Out-Null }
    }
    Restore-Sleep
    Remove-Item $PidFile -ErrorAction SilentlyContinue
    Write-Host ""
    Write-Host "Outcome:" -ForegroundColor Cyan
    if ($Outcome.Count -eq 0) { Write-Host "  (nothing ran)" }
    foreach ($k in $Outcome.Keys) { Write-Host ("  {0,-16} {1}" -f $k, $Outcome[$k]) }
    $bad = @($Outcome.Values | Where-Object { $_ -ne "ok" })
    if ($Completed -and $bad.Count -eq 0) {
        if ($Smoke) { Write-Host "SMOKE PASSED: every step ran and every exit code was as expected. Now run the START command." -ForegroundColor Green }
        else { Write-Host "ALL DONE: R2-R6 finished. Results in results\r39\ (Tier 1 files untouched)." -ForegroundColor Green }
    } elseif ($Completed) {
        if ($Smoke) { Write-Host "SMOKE FAILED: see the lines above and $Transcript" -ForegroundColor Red }
        else { Write-Host "FINISHED WITH PROBLEMS: see the lines above. Run the same command again to retry what is missing." -ForegroundColor Yellow }
    } else {
        Write-Host "STOPPED. Finished runs are saved; run the same command again to continue." -ForegroundColor Yellow
    }
    Write-Host "log: $Transcript"
    Stop-Transcript | Out-Null
}
if (-not $Completed -or $bad.Count -gt 0) { exit 1 }
