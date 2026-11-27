param(
    [Parameter(Mandatory = $true)][string]$VictoryExe,
    [Parameter(Mandatory = $true)][string]$ShadersTarget,
    [Parameter(Mandatory = $true)][string]$LogBase,
    [int]$Shards = 4,
    [int]$JobsPerShard = 2,
    [int]$EarlyOnly = 1,
    [int]$MaxAttempts = 10
)

$ErrorActionPreference = 'Stop'

function Quote-Arg([string]$s) {
    if ($s -match '[\s"]') {
        return '"' + ($s -replace '"', '\"') + '"'
    }
    return $s
}

function Launch-Shard([int]$idx, [int]$attempt) {
    $suffix = if ($attempt -eq 1) { "s$idx" } else { "s${idx}_a${attempt}" }
    $outLog = "${LogBase}_${suffix}.out.log"
    $errLog = "${LogBase}_${suffix}.err.log"

    $cliArgs = @(
        'translate', '--cache', '--pipelines',
        '--jobs', "$JobsPerShard",
        '--shard', "${idx}/${Shards}"
    )
    if ($EarlyOnly -ne 0) {
        $cliArgs += '--early-only'
    }
    $cliArgs += (Quote-Arg $ShadersTarget)

    $proc = Start-Process -FilePath $VictoryExe `
        -ArgumentList $cliArgs `
        -NoNewWindow `
        -PassThru `
        -RedirectStandardOutput $outLog `
        -RedirectStandardError $errLog

    return [PSCustomObject]@{
        Index   = $idx
        Attempt = $attempt
        Proc    = $proc
        OutLog  = $outLog
        ErrLog  = $errLog
        Done    = $false
        Code    = $null
        LastMsg = 'starting...'
    }
}

function Read-LastProgress([string]$errPath, [string]$outPath) {
    $line = $null
    if (Test-Path $errPath) {
        try {
            $tail = Get-Content -Path $errPath -Tail 8 -ErrorAction SilentlyContinue
            foreach ($l in $tail) {
                if ($l -match 'pipelines|WATCHDOG|shader pack') { $line = $l.Trim() }
            }
        } catch {}
    }
    if (-not $line -and (Test-Path $outPath)) {
        try {
            $tail = Get-Content -Path $outPath -Tail 5 -ErrorAction SilentlyContinue
            foreach ($l in $tail) {
                if ($l -match 'pipelines|early-only|crashes') { $line = $l.Trim() }
            }
        } catch {}
    }
    return $line
}

$started = Get-Date
$states = @()
for ($i = 0; $i -lt $Shards; $i++) {
    $states += Launch-Shard -idx $i -attempt 1
}

Write-Host ("[Arc A580 SHARDS] Launched {0} isolated victory.exe workers (jobs/shard={1}, early_only={2}, max_retries={3})" -f $Shards, $JobsPerShard, $EarlyOnly, $MaxAttempts)
Write-Host ("[Arc A580 SHARDS] Per-shard logs: {0}_s0..s{1}.out.log / .err.log" -f $LogBase, ($Shards - 1))

$overallCode = 0
$lastReport = [DateTime]::MinValue

try {
    while ($true) {
        $alive = 0
        $ramBytes = [int64]0

        foreach ($s in $states) {
            if ($s.Done) { continue }
            $s.Proc.Refresh()
            if ($s.Proc.HasExited) {
                $code = $s.Proc.ExitCode
                if ($code -eq 3 -and $s.Attempt -lt $MaxAttempts) {
                    $nextAttempt = $s.Attempt + 1
                    Write-Host ("[Arc A580 SHARDS] Shard {0}/{1} hit IGC watchdog (exit 3) -> recorded in warm-bad.txt; restarting attempt {2}/{3}..." -f $s.Index, $Shards, $nextAttempt, $MaxAttempts)
                    $newState = Launch-Shard -idx $s.Index -attempt $nextAttempt
                    $s.Attempt = $newState.Attempt
                    $s.Proc    = $newState.Proc
                    $s.OutLog  = $newState.OutLog
                    $s.ErrLog  = $newState.ErrLog
                    $s.LastMsg = "restarted (attempt $nextAttempt)"
                    $alive++
                } else {
                    $s.Done = $true
                    $s.Code = $code
                    $summary = Read-LastProgress $s.ErrLog $s.OutLog
                    if ($summary) { $s.LastMsg = $summary }
                    Write-Host ("[Arc A580 SHARDS] Shard {0}/{1} FINISHED (exit={2}): {3}" -f $s.Index, $Shards, $code, $s.LastMsg)
                    if ($code -ne 0 -and $overallCode -eq 0) {
                        $overallCode = $code
                    }
                }
            } else {
                $alive++
                try { $ramBytes += $s.Proc.WorkingSet64 } catch {}
                $prog = Read-LastProgress $s.ErrLog $s.OutLog
                if ($prog) { $s.LastMsg = $prog }
            }
        }

        if ($alive -eq 0) { break }

        $now = Get-Date
        if (($now - $lastReport).TotalSeconds -ge 10) {
            $lastReport = $now
            $elapsed = [int]($now - $started).TotalSeconds
            $ramGb = [math]::Round($ramBytes / 1GB, 2)
            Write-Host ("[{0,4}s] active={1}/{2} | RAM={3:N2} GB" -f $elapsed, $alive, $Shards, $ramGb)
            foreach ($s in $states) {
                $st = if ($s.Done) { "DONE($($s.Code))" } else { "RUN " }
                $msg = $s.LastMsg
                if ($msg.Length -gt 110) { $msg = $msg.Substring($msg.Length - 110) }
                Write-Host ("    s{0} [{1}] {2}" -f $s.Index, $st, $msg)
            }
        }

        Start-Sleep -Milliseconds 500
    }
} finally {
    foreach ($s in $states) {
        if (-not $s.Done -and $s.Proc -and -not $s.Proc.HasExited) {
            try { $s.Proc.Kill() } catch {}
        }
    }
}

$totalSecs = [math]::Round(((Get-Date) - $started).TotalSeconds, 1)
Write-Host ""
Write-Host ("============================================================================")
Write-Host ("[Arc A580 SHARDS] All {0} shards completed in {1}s (exit={2})" -f $Shards, $totalSecs, $overallCode)
foreach ($s in $states) {
    Write-Host ("  s{0}: exit={1}, attempts={2}, log={3}" -f $s.Index, $s.Code, $s.Attempt, $s.OutLog)
}
Write-Host ("============================================================================")
exit $overallCode
