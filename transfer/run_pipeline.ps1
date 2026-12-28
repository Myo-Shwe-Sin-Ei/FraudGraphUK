# Chain the long jobs of plan steps 5-9 into one launch.
# Each stage is logged with its time, the chain stops on the first failure, and every stage
# can be re-run alone. Usage, from a normal PowerShell window, env not needed (absolute interpreter):
#
#     .\transfer\run_pipeline.ps1                        # leak -> graph -> abox -> neo4j -> verify -> rules
#     .\transfer\run_pipeline.ps1 -Sample                # the same on the 300-company rehearsal graph
#     .\transfer\run_pipeline.ps1 -Stages graph,abox     # only these stages, in this order
#     .\transfer\run_pipeline.ps1 -From neo4j -Wipe      # resume from a stage; -Wipe lets the loader clear Neo4j
#     .\transfer\run_pipeline.ps1 -Stages walk           # hand off to transfer\launch_full.ps1 (guards there)
#
# Stages, in order:
#     inject    the injector (only with -Reinject; the set on disk is the one the leak check passed)
#     leak      leak_check.py -- must pass before anything is built (R27)
#     graph     build_graph.py -> data/scope/graph_model.pkl + heldout_edges.parquet
#     abox      build_abox.py  -> ontology/fraudgraphuk_populated.owl + out/transe/triples.tsv
#     neo4j     load_neo4j.py  (needs Neo4j Desktop running; -Wipe to clear an existing database)
#     verify    verify_equivalence.py (both representations, property coverage, step-7 invariants)
#     rules     scripts/run_rules.py (step 8)
#     walk      transfer\launch_full.ps1 (step 9; refuses while Neo4j's java is running -- stop it first)
#
# PowerShell 5.1 rules this file keeps (8 Sep audit): absolute interpreter path, never bare `conda`
# or `python`; every native call's $LASTEXITCODE tested; no here-strings to python -c.
param(
    [string[]]$Stages,
    [string]$From,
    [switch]$Sample,
    [switch]$Wipe,
    [switch]$Reinject,
    [string]$LogPath
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot     # this build: the folder above transfer\
# the fraudgraph environment's interpreter; set FG3_PYTHON on any other machine
$py = if ($env:FG3_PYTHON) { $env:FG3_PYTHON } else { 'C:\Users\myosh\anaconda3\envs\fraudgraph\python.exe' }
if (-not (Test-Path $py)) { throw "python not found: $py" }
Set-Location $repo
if (-not $LogPath) {
    New-Item -ItemType Directory -Force (Join-Path $repo 'out') | Out-Null
    $LogPath = Join-Path $repo ('out\pipeline_{0}.log' -f (Get-Date -Format 'yyyyMMdd_HHmmss'))
}
$order = @('inject', 'leak', 'graph', 'abox', 'neo4j', 'verify', 'rules', 'walk')
if (-not $Stages) { $Stages = @('leak', 'graph', 'abox', 'neo4j', 'verify', 'rules') }
# `-File script.ps1 -Stages a,b` hands the list over as ONE string; split it so both forms work.
$Stages = @($Stages | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
if ($From) {
    $i = [array]::IndexOf($order, $From)
    if ($i -lt 0) { throw "unknown stage '$From'; stages are $($order -join ', ')" }
    $Stages = $order[$i..($order.Count - 1)] | Where-Object { $_ -ne 'inject' -and $_ -ne 'walk' }
}
foreach ($s in $Stages) { if ($order -notcontains $s) { throw "unknown stage '$s'; stages are $($order -join ', ')" } }

# The rehearsal graph: 300 sampled companies around one hub host and one busy officer, no ICIJ.
$model = if ($Sample) { 'out\sample\graph_model_sample.pkl' } else { 'data\scope\graph_model.pkl' }
$abox = if ($Sample) { 'out\sample\fraudgraphuk_populated_sample.owl' } else { 'ontology\fraudgraphuk_populated.owl' }
$triples = if ($Sample) { '' } else { 'out\transe\triples.tsv' }
# The rehearsal loads into its OWN database, never the full graph's (env.py honours NEO4J_DATABASE).
if ($Sample) { $env:NEO4J_DATABASE = 'fraudgraph3sample' }

function Stamp { param($m) $line = '[{0}] {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m; Write-Host $line; Add-Content -Path $LogPath -Encoding UTF8 -Value $line }

function Run-Stage {
    param([string]$Name, [string[]]$Cmd)
    # $Cmd[0] is the executable, the rest its arguments; output is appended to the log verbatim by
    # cmd.exe so stderr is not wrapped in ErrorRecords (PS 5.1), and the exit code is what decides.
    Stamp ('=== {0}: {1} ===' -f $Name, ($Cmd -join ' '))
    $t0 = Get-Date
    $quoted = $Cmd | ForEach-Object { if ($_ -match '\s' -or $_ -eq '') { '"' + $_ + '"' } else { $_ } }
    & cmd.exe /c ("{0} >> `"{1}`" 2>&1" -f ($quoted -join ' '), $LogPath)
    $rc = $LASTEXITCODE
    $mins = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
    if ($rc -ne 0) {
        Stamp ('*** {0} FAILED rc={1} after {2} min. Chain stopped; see {3}' -f $Name, $rc, $mins, $LogPath)
        Get-Content $LogPath -Tail 25 | Write-Host
        exit $rc
    }
    Stamp ('{0} done in {1} min' -f $Name, $mins)
}

Stamp ("pipeline start  stages={0}  sample={1}  wipe={2}  log={3}" -f ($Stages -join ','), $Sample, $Wipe, $LogPath)
foreach ($stage in $Stages) {
    switch ($stage) {
        'inject' {
            if ($Reinject) { Run-Stage 'inject' @($py, 'scripts\inject_plants.py', '--force') }
            else { Stamp 'inject: skipped (pass -Reinject to regenerate the synthetic set)' }
        }
        'leak' { Run-Stage 'leak' @($py, 'scripts\leak_check.py') }
        'graph' {
            if ($Sample) { Run-Stage 'graph(sample)' @($py, 'scripts\build_graph.py', '--sample-around', '300', '--out', $model) }
            else { Run-Stage 'graph' @($py, 'scripts\build_graph.py', '--out', $model) }
        }
        'abox' { Run-Stage 'abox' @($py, 'scripts\build_abox.py', '--model', $model, '--out', $abox, '--triples', $triples) }
        'neo4j' {
            $args_ = @($py, 'scripts\load_neo4j.py', '--model', $model)
            if ($Wipe) { $args_ += '--wipe' }
            Run-Stage 'neo4j' $args_
        }
        'verify' {
            $args_ = @($py, 'scripts\verify_equivalence.py', '--abox', $abox)
            if ($Sample) { $args_ += '--no-step7' }
            Run-Stage 'verify' $args_
        }
        'rules' {
            if (-not (Test-Path (Join-Path $repo 'scripts\run_rules.py'))) {
                Stamp '*** rules: scripts\run_rules.py is missing. Chain stopped here.'
                exit 2
            }
            Run-Stage 'rules' @($py, 'scripts\run_rules.py')
        }
        'walk' {
            Stamp 'walk: handing off to transfer\launch_full.ps1 (its guards refuse a running Neo4j)'
            & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $repo 'transfer\launch_full.ps1')
            if ($LASTEXITCODE -ne 0) { Stamp ('*** launch_full.ps1 rc={0}' -f $LASTEXITCODE); exit $LASTEXITCODE }
        }
    }
}
Stamp 'pipeline complete'
exit 0
