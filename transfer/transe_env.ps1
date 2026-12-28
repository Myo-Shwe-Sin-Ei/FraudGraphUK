# Build the TransE arm's conda environment. Step 4; run once, needs no project data.
#
# A SEPARATE environment on purpose. `fraudgraph` carries gensim, rdflib, owlready2 and the patched
# OWL2Vec-Star clone, and the walk arm is the one that costs 32 hours; putting a torch stack beside
# it to save a few hundred megabytes would be a poor trade. Nothing in this environment reads the
# project's data except the triples file the builders write at step 7.
#
# Versions are pinned for a reason, not by habit: PyKEEN 1.10.2 declares python_requires >= 3.8
# (read from setup.cfg at tag v1.10.2) and torch >= 2.0, and torch 2.4.1 is the LAST release with
# Python 3.8 wheels. Moving either one off these values means moving the whole project's Python
# version, which is not on the table ten days from the draft.
#
# Run it from ANY shell -- cmd, PowerShell, an Anaconda Prompt, a scheduled task:
#
#     powershell -ExecutionPolicy Bypass -File transfer\transe_env.ps1
#
# CONDA IS ADDRESSED BY ABSOLUTE PATH, exactly as the interpreter is in every other script in this
# folder. Fixed 8 Sep 2026: this script used to call bare `conda`, and neither the user nor the
# machine PATH on this laptop carries anaconda -- so run exactly as documented above, it died on its
# first conda line with CommandNotFoundException, which IS terminating under 'Stop'. Only an
# Anaconda Prompt would have worked, and "start it from the right window" is ambient state of the
# kind that has already cost this project twice this week.

$ErrorActionPreference = "Stop"
$EnvName = "fgu2-transe"
# set FG3_CONDA on any other machine
$conda = if ($env:FG3_CONDA) { $env:FG3_CONDA } else { 'C:\Users\myosh\anaconda3\condabin\conda.bat' }

if (-not (Test-Path $conda)) { throw "conda not found at $conda -- set FG3_CONDA to conda.bat" }

Write-Host "=== TransE environment: $EnvName ===" -ForegroundColor Cyan
Write-Host "conda: $conda"

$existing = & $conda env list | Select-String "^\s*$EnvName\s"
if ($existing) {
    Write-Host "`n$EnvName already exists; not rebuilding it." -ForegroundColor Yellow
    Write-Host "For a clean build:  `"$conda`" env remove -n $EnvName"
    Write-Host "Verifying the existing environment instead."
} else {
    Write-Host "`n[1/3] creating the environment (Python 3.8)"
    & $conda create -n $EnvName python=3.8 -y
    if ($LASTEXITCODE -ne 0) { throw "conda create failed (exit $LASTEXITCODE)" }

    Write-Host "`n[2/3] torch 2.4.1 with CUDA 12.1 wheels"
    & $conda run -n $EnvName python -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw "pip self-upgrade failed (exit $LASTEXITCODE)" }
    & $conda run -n $EnvName python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
    if ($LASTEXITCODE -ne 0) {
        throw ("torch install failed (exit $LASTEXITCODE). If the cu121 index carries no cp38 wheel " +
               "for 2.4.1, install from the default index instead and RECORD that the arm trains on " +
               "CPU -- that is a reportable fact, not a silent fallback.")
    }

    Write-Host "`n[3/3] PyKEEN 1.10.2"
    & $conda run -n $EnvName python -m pip install pykeen==1.10.2
    if ($LASTEXITCODE -ne 0) { throw "pykeen install failed (exit $LASTEXITCODE)" }
}

# --- verification -------------------------------------------------------------------------------
# THE PROBE GOES IN A FILE, never a `-c` here-string. PowerShell does not hand a here-string to a
# native command as ONE argument: it splits it, python receives only the first line's tokens with
# the quotes stripped, and the block dies with a SyntaxError. Verified on 8 Sep 2026 from cmd.exe
# and from powershell.exe -- the failure is the same from both, so choosing a shell never
# fixed it. And because a native command's non-zero exit is NOT trapped by 'Stop' in PowerShell
# 5.1, this script used to carry on and print its EXPECTED versions immediately after the
# measurement had failed, which reads exactly like a pass. The exit code is now checked explicitly
# and a failure is fatal.
Write-Host "`n=== verification ===" -ForegroundColor Cyan
$probe = Join-Path $env:TEMP "fgu2_transe_probe_$PID.py"
@'
import sys, torch, pykeen
from pykeen.models import TransE
print("python      ", sys.version.split()[0])
print("torch       ", torch.__version__)
print("pykeen      ", pykeen.get_version())
print("cuda avail  ", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device      ", torch.cuda.get_device_name(0))
    print("vram GB     ", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
print("TransE      ", "importable as", TransE.__name__)
'@ | Set-Content -Path $probe -Encoding UTF8

& $conda run --no-capture-output -n $EnvName python $probe
$rc = $LASTEXITCODE
Remove-Item $probe -Force -ErrorAction SilentlyContinue

if ($rc -ne 0) {
    Write-Host "`nVERIFICATION FAILED (exit $rc)." -ForegroundColor Red
    Write-Host "The environment exists but is not usable as it stands, and nothing printed above" -ForegroundColor Red
    Write-Host "this line should be read as a pass. Fix it before step 9." -ForegroundColor Red
    exit 1
}

Write-Host "`nVerification passed -- the four lines above are MEASURED, not expected." -ForegroundColor Green
Write-Host "Record the 'cuda avail' line: the report states which device trained the arm, and" -ForegroundColor Green
Write-Host "CPU is a valid answer that costs hours rather than minutes." -ForegroundColor Green
Write-Host ""
Write-Host "Hyperparameters are frozen in scripts/transe_config.py (ENV_NAME must match $EnvName)."
Write-Host "Training runs at step 9, on the GPU, while the OWL2Vec* walk runs on the CPU."
