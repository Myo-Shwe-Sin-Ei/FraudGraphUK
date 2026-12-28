# Progress of the detached OWL2Vec* run started by launch_full.ps1.
#     .\transfer\status_full.ps1                 # out/full of THIS build
#     .\transfer\status_full.ps1 -Tail 40        # more log lines
#     .\transfer\status_full.ps1 -Stop           # kill the run (the walk phase resumes on relaunch)
param(
    [string]$Out = 'out\full',
    [int]$Tail = 15,
    [switch]$Stop
)
$repo = Split-Path -Parent $PSScriptRoot     # this build: the folder above transfer\
$outDir = Join-Path $repo $Out
$cache = Join-Path $outDir 'cache'

$procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'OWL2Vec_Standalone' }
if ($Stop) {
    if (-not $procs) { Write-Host 'no OWL2Vec_Standalone process to stop'; exit 0 }
    foreach ($p in $procs) { Write-Host "stopping pid $($p.ProcessId)"; Stop-Process -Id $p.ProcessId -Force }
    $pidFile = Join-Path $outDir 'run.pid'
    if (Test-Path $pidFile) { Stop-Process -Id ([int](Get-Content $pidFile)) -Force -ErrorAction SilentlyContinue }
    exit 0
}

Write-Host ''
if ($procs) {
    foreach ($p in $procs) {
        $ws = [math]::Round((Get-Process -Id $p.ProcessId).WorkingSet64 / 1GB, 2)
        $phase = if ($p.CommandLine -match '--projection_only') { 'phase 1 (projection)' } elseif ($p.CommandLine -match '--from_cache') { 'phase 2 (walks/training)' } else { 'single-phase' }
        Write-Host ("RUNNING  pid {0}  {1}  RSS {2} GB  started {3}" -f $p.ProcessId, $phase, $ws, $p.CreationDate)
    }
} else { Write-Host 'NOT RUNNING (no OWL2Vec_Standalone python process)' -ForegroundColor Yellow }

$state = Join-Path $outDir 'run.state'
if (Test-Path $state) { Write-Host ("state    {0}" -f (Get-Content $state -Raw).Trim()) }

$prog = Join-Path $cache 'walks_uri.txt.progress.json'
if (Test-Path $prog) {
    $j = Get-Content $prog -Raw | ConvertFrom-Json
    $frac = $j.roots_done / [double]$j.roots_total
    $eta = if ($frac -gt 0) { $j.elapsed_s / $frac - $j.elapsed_s } else { 0 }
    Write-Host ("walks    {0:N0} / {1:N0} roots ({2:P2})  {3:N0} walks  elapsed {4:N1} h  ETA {5:N1} h ({6:N2} d)  checkpoint {7}" -f `
        $j.roots_done, $j.roots_total, $frac, $j.n_walks, ($j.elapsed_s / 3600), ($eta / 3600), ($eta / 86400), $j.written_at)
    $wf = Join-Path $cache 'walks_uri.txt'
    if (Test-Path $wf) { Write-Host ("         walks_uri.txt {0:N2} GB" -f ((Get-Item $wf).Length / 1GB)) }
}
foreach ($f in 'corpus.txt') { $p = Join-Path $cache $f; if (Test-Path $p) { Write-Host ("corpus   {0} {1:N2} GB" -f $f, ((Get-Item $p).Length / 1GB)) } }
$model = Join-Path $outDir 'embedding'
if (Test-Path $model) { Write-Host ("MODEL    {0}  {1:N1} MB  {2}" -f $model, ((Get-Item $model).Length / 1MB), (Get-Item $model).LastWriteTime) -ForegroundColor Green }

$cur = Join-Path $outDir 'run.log.current'
if (Test-Path $cur) {
    $log = (Get-Content $cur -Raw).Trim()
    if (Test-Path $log) {
        # The training phase reports per epoch (OWL2Vec_Standalone.py's EpochLogger, 8 Sep 2026).
        # Surfaced here the way the walk checkpoint is, so one command answers "where is it up to"
        # for both phases rather than only the long one.
        $ep = Select-String -Path $log -Pattern 'EPOCH \d+/\d+ done' | Select-Object -Last 1
        if ($ep) { Write-Host ("training {0}" -f ($ep.Line -replace '^\[[^\]]*\]\s*', '').Trim()) -ForegroundColor Cyan }
        Write-Host "`n--- last $Tail lines of $log"; Get-Content $log -Tail $Tail
    }
}
$free = [int]((Get-PSDrive C).Free / 1GB)
$os = Get-CimInstance Win32_OperatingSystem
Write-Host ("`nmachine  free RAM {0:N1} GB of {1:N1}  |  free disk {2} GB" -f ($os.FreePhysicalMemory / 1MB), ($os.TotalVisibleMemorySize / 1MB), $free)
