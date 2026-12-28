# The detached worker behind launch_full.ps1. Do not run this directly; the launcher runs the
# guards and starts this hidden so the run survives the terminal closing.
#
# Phase 1: projection + entities + axioms + annotations into cache_dir (owlready2 resident).
# Phase 2: walks (checkpointed) + literal document + on-disk shuffle + gensim from file
#          (rdf2vec graph resident, projection not). Both phases append to one log.
param(
    [Parameter(Mandatory = $true)][string]$Config,
    [Parameter(Mandatory = $true)][string]$LogPath,
    [Parameter(Mandatory = $true)][string]$StatePath,
    [switch]$SkipProjection
)
$ErrorActionPreference = 'Continue'
$env:PYTHONHASHSEED = '42'        # walk pruning iterates Python sets of string-hashed vertices
$env:PYTHONUNBUFFERED = '1'       # progress lines land in the log as they happen
# the fraudgraph environment's interpreter; set FG3_PYTHON on any other machine
$py = if ($env:FG3_PYTHON) { $env:FG3_PYTHON } else { 'C:\Users\myosh\anaconda3\envs\fraudgraph\python.exe' }
$o2v = Join-Path (Split-Path -Parent $PSScriptRoot) 'OWL2Vec-Star'   # this build's own clone, patched by patches\apply_owl2vec_patches.py

function Stamp { param($m) Add-Content -Path $LogPath -Encoding UTF8 -Value ("[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m) }
function State { param($s) Set-Content -Path $StatePath -Encoding UTF8 -Value ("{0}`t{1}`t{2}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $PID, $s) }

Set-Location $o2v
Stamp "worker pid $PID  config $Config  PYTHONHASHSEED=$env:PYTHONHASHSEED  skipProjection=$SkipProjection"

if (-not $SkipProjection) {
    State 'phase1 projection running'
    Stamp '=== PHASE 1: projection ==='
    # cmd.exe does the redirection so stderr is appended verbatim (PowerShell 5.1 would wrap it)
    & cmd.exe /c "`"$py`" OWL2Vec_Standalone.py --config_file `"$Config`" --projection_only >> `"$LogPath`" 2>&1"
    $rc = $LASTEXITCODE
    if ($rc -ne 0) { Stamp "phase 1 FAILED rc=$rc"; State "FAILED phase1 rc=$rc"; exit $rc }
    Stamp 'phase 1 complete'
}

State 'phase2 walks+training running'
Stamp '=== PHASE 2: walks, corpus, training ==='
& cmd.exe /c "`"$py`" OWL2Vec_Standalone.py --config_file `"$Config`" --from_cache >> `"$LogPath`" 2>&1"
$rc = $LASTEXITCODE
if ($rc -ne 0) { Stamp "phase 2 FAILED rc=$rc (re-launch resumes from the last checkpoint)"; State "FAILED phase2 rc=$rc"; exit $rc }
Stamp 'phase 2 complete: model saved'
State 'DONE'
exit 0
