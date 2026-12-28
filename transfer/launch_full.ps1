# Launch the frozen OWL2Vec* configuration detached, with every precondition checked
# first. Usage, from a normal PowerShell window (not admin):
#
#     .\transfer\launch_full.ps1                      # FraudGraph3 graph, both phases
#     .\transfer\launch_full.ps1 -SkipProjection      # cache already complete from a previous phase 1
#     .\transfer\launch_full.ps1 -WhatIf              # run the guards only
#
# Re-launching after a crash or a reboot is safe: the walk phase resumes from its last
# checkpoint and a finished walk file is reused. Watch it with .\transfer\status_full.ps1.
param(
    [string]$Config = 'full.cfg',
    [switch]$SkipProjection,
    [switch]$AllowNeo4j,
    [switch]$WhatIf
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot     # this build: the folder above transfer\
# the fraudgraph environment's interpreter; set FG3_PYTHON on any other machine
$py = if ($env:FG3_PYTHON) { $env:FG3_PYTHON } else { 'C:\Users\myosh\anaconda3\envs\fraudgraph\python.exe' }
$cfgPath = Join-Path (Join-Path $repo 'transfer') $Config
$fail = @()
$warn = @()

# --- 1. inputs -------------------------------------------------------------------------
if (-not (Test-Path $cfgPath)) { $fail += "config not found: $cfgPath" }
else {
    $cfgText = Get-Content $cfgPath -Raw -Encoding UTF8
    foreach ($k in 'ontology_file', 'embedding_dir', 'cache_dir') {
        if ($cfgText -match "(?m)^\s*$k\s*=\s*(.+?)\s*$") { Set-Variable -Name "cfg_$k" -Value $Matches[1].Trim() }
        else { $fail += "config lacks $k" }
    }
    if ($cfgText -notmatch '(?m)^\s*stream_walks\s*=\s*yes') { $fail += 'config does not set stream_walks = yes (the unpatched path needs 27 GB)' }
    if ($cfgText -notmatch '(?m)^\s*walk_cap\s*=\s*\d+') { $fail += 'config does not set a numeric walk_cap' }
    if ($cfgText -match '(?m)^\s*walk_depth\s*=\s*(\d+)') { if ([int]$Matches[1] % 2 -ne 0) { $fail += "walk_depth $($Matches[1]) is odd (odd depths collapse)" } }
    if ($cfgText -notmatch '(?m)^\s*root_types\s*=') { $fail += 'config does not set root_types (every entity type except persons)' }
    # The .cfg files are the frozen record of the run and keep the author's absolute paths. On a copy
    # of this folder they point back at the original, and a path into the first build points outside
    # it too, so refuse any absolute path in the config that is not under this folder, rather than
    # walk into another one.
    foreach ($m in [regex]::Matches($cfgText, '(?m)^\s*(\w+)\s*=\s*([A-Za-z]:[\\/][^\r\n]*?)\s*$')) {
        $k = $m.Groups[1].Value; $v = $m.Groups[2].Value
        if (-not [IO.Path]::GetFullPath($v).StartsWith($repo.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) {
            $fail += "config $k is outside this folder ($v); edit the paths in $Config to point under $repo"
        }
    }
}
if ($cfg_ontology_file -and -not (Test-Path $cfg_ontology_file)) { $fail += "ontology_file missing: $cfg_ontology_file" }
if ($cfg_cache_dir) {
    $cacheFiles = 'projection.ttl', 'entities.txt', 'axioms.txt', 'annotations_pre.txt' | ForEach-Object { Join-Path $cfg_cache_dir $_ }
    $cacheComplete = ($cacheFiles | Where-Object { -not (Test-Path $_) }).Count -eq 0
    if ($SkipProjection -and -not $cacheComplete) { $fail += "-SkipProjection but the cache is incomplete in $cfg_cache_dir" }
    if (-not $SkipProjection -and $cacheComplete) { $warn += 'cache already complete; phase 1 (~22 min) will recompute it. Use -SkipProjection to reuse.' }
    $walks = Join-Path $cfg_cache_dir 'walks_uri.txt.progress.json'
    if (Test-Path $walks) { $warn += "a walk checkpoint exists ($walks); the run will RESUME it if the configuration fingerprint matches. A relaunch on a REBUILT graph needs a fresh out/ -- delete it first." }
}

# --- 2. environment --------------------------------------------------------------------
if (-not (Test-Path $py)) { $fail += "python not found: $py" }
foreach ($f in 'OWL2Vec-Star\OWL2Vec_Standalone.py', 'OWL2Vec-Star\owl2vec_star\lib\Streaming.py', 'transfer\run_phases.ps1') {
    if (-not (Test-Path (Join-Path $repo $f))) { $fail += "missing $f (apply patches\apply_owl2vec_patches.py)" }
}
$punkt = Join-Path $env:APPDATA 'nltk_data\tokenizers\punkt_tab'
if (-not (Test-Path $punkt)) { $fail += "nltk punkt_tab not installed ($punkt); run: python -c `"import nltk; nltk.download('punkt_tab')`"" }

$running = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'OWL2Vec_Standalone' }
if ($running) { $fail += "an OWL2Vec_Standalone run is already active (pid $($running.ProcessId -join ', '))" }

$java = Get-Process -Name java -ErrorAction SilentlyContinue
if ($java -and -not $AllowNeo4j) { $fail += "java is running ($([int](($java | Measure-Object WorkingSet64 -Sum).Sum / 1MB)) MB, probably Neo4j). Stop the database in Neo4j Desktop, or pass -AllowNeo4j." }

$free = [int]((Get-PSDrive C).Free / 1GB)
if ($free -lt 80) { $fail += "only $free GB free on C: (the corpus and its shuffle buckets need ~60 GB at peak)" }

$ram = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
$pf = Get-CimInstance Win32_PageFileUsage | Measure-Object AllocatedBaseSize -Sum
if ($pf.Sum -lt 16384) { $warn += "pagefile is $([int]$pf.Sum) MB; prepare_machine.ps1 sets 32 GB (needs a reboot)" }

$standby = (powercfg /query SCHEME_CURRENT SUB_SLEEP STANDBYIDLE | Select-String 'Current AC Power Setting Index').ToString().Split(':')[-1].Trim()
if ($standby -ne '0x00000000') { $fail += "sleep on AC is enabled ($standby); run prepare_machine.ps1 or: powercfg /change standby-timeout-ac 0" }
$hib = (powercfg /query SCHEME_CURRENT SUB_SLEEP HIBERNATEIDLE | Select-String 'Current AC Power Setting Index').ToString().Split(':')[-1].Trim()
if ($hib -ne '0x00000000') { $fail += "hibernate on AC is enabled ($hib); powercfg /change hibernate-timeout-ac 0" }

$battery = Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue
if ($battery -and $battery.BatteryStatus -eq 1) { $fail += 'running on battery; plug in' }

# --- 3. report -------------------------------------------------------------------------
Write-Host ''
Write-Host "OWL2Vec* launch guards  (config $Config, RAM $ram GB, free $free GB)"
foreach ($w in $warn) { Write-Host "  WARN  $w" -ForegroundColor Yellow }
foreach ($f in $fail) { Write-Host "  FAIL  $f" -ForegroundColor Red }
if ($fail.Count -gt 0) { Write-Host "`nNot launched: $($fail.Count) blocking condition(s)." -ForegroundColor Red; exit 1 }
Write-Host '  all guards passed' -ForegroundColor Green
Write-Host ''
Write-Host 'Before you launch, confirm by hand (a script cannot):'
Write-Host '  - Settings > Windows Update > Pause updates: 5 weeks, so no restart lands mid-run'
Write-Host '  - lid closed / laptop: closing the lid must be set to Do nothing (Power Options)'
if ($WhatIf) { Write-Host "`n-WhatIf: not launching."; exit 0 }

# --- 4. launch -------------------------------------------------------------------------
$outDir = $cfg_embedding_dir.TrimEnd('/', '\')
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$log = Join-Path $outDir "run_$stamp.log"
$state = Join-Path $outDir 'run.state'
$worker = Join-Path $repo 'transfer\run_phases.ps1'
$args = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$worker`"",
          '-Config', "`"$cfgPath`"", '-LogPath', "`"$log`"", '-StatePath', "`"$state`"")
if ($SkipProjection) { $args += '-SkipProjection' }
$p = Start-Process -FilePath 'powershell.exe' -ArgumentList $args -WindowStyle Hidden -PassThru
Set-Content -Path (Join-Path $outDir 'run.pid') -Value $p.Id
Set-Content -Path (Join-Path $outDir 'run.log.current') -Value $log
Write-Host "Launched worker pid $($p.Id) (hidden). Log: $log"
Write-Host 'Status: .\transfer\status_full.ps1   Stop: .\transfer\status_full.ps1 -Stop (the walk phase resumes on relaunch)'
