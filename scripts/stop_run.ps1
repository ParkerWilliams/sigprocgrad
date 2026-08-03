# Stops the full_run pipeline. Run from anywhere:
#   powershell -NoProfile -File scripts\stop_run.ps1
#
# Two things this gets right, both learned the hard way on 2026-08-02:
#
#  1. Kill the DRIVER SHELL FIRST. Kill a worker while the driver lives and the
#     driver concludes "training failed" and marches on to the next job. That is a
#     skip-ahead, not a stop.
#  2. VERIFY, then report. The previous bash version wrote "STOPPED" to the status
#     file unconditionally while both trainers were still on the GPU. A stop script
#     that lies is worse than no stop script.
#
# Note that killing the bash wrapper does NOT take its python child with it on
# Windows, and neither does the harness' TaskStop -- the child must be killed by PID.

$ErrorActionPreference = 'SilentlyContinue'
$repo = Split-Path -Parent $PSScriptRoot

function Get-RunProcs {
    param([switch]$DriversOnly)
    Get-CimInstance Win32_Process | Where-Object {
        $_.Name -ne 'powershell.exe' -and (
            $_.CommandLine -like '*full_run.sh*' -or
            (-not $DriversOnly -and (
                $_.CommandLine -like '*carrier.train_ae*' -or
                $_.CommandLine -like '*carrier.gates_*')))
    }
}

$drivers = Get-RunProcs -DriversOnly
if ($drivers) {
    Write-Output "killing driver shell(s): $(($drivers.ProcessId) -join ', ')"
    $drivers | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
    Start-Sleep -Seconds 2
}

$workers = Get-RunProcs
if ($workers) {
    Write-Output "killing worker(s): $(($workers.ProcessId) -join ', ')"
    $workers | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
    Start-Sleep -Seconds 5
}

$left = Get-RunProcs
if ($left) {
    Write-Output "FAILED TO STOP -- still running:"
    $left | Select-Object ProcessId, Name, CommandLine | Format-List
    nvidia-smi | Select-Object -Skip 9 -First 1
    exit 1
}

Remove-Item (Join-Path $repo 'runs\run.pid') -Force -ErrorAction SilentlyContinue
$stamp = Get-Date -Format 'MM-dd HH:mm:ss'
Add-Content -Path (Join-Path $repo 'runs\run_status.txt') -Value "[$stamp] STOPPED (verified: no processes remain)" -Encoding utf8
Write-Output "stopped cleanly - nothing left"
nvidia-smi | Select-Object -Skip 9 -First 1
