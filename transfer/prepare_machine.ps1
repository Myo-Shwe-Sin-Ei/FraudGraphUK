# One-off machine preparation for a week-long unattended run. RUN AS ADMINISTRATOR.
# Idempotent. The pagefile change needs a reboot; everything else takes effect at once.
#
# THIS SCRIPT CONFIGURES THE MACHINE, NOT THE METHOD. It reproduces nothing and no result
# depends on it: it is here because a 52-hour walk cannot survive a sleep timer, a small
# pagefile or an update restart, and because launch_full.ps1's preflight refuses to start
# when those settings are wrong and names this file in the failure. On another machine,
# read it as a list of what has to be true rather than as something to run.
#
#     Start-Process powershell -Verb RunAs -ArgumentList '-NoProfile -ExecutionPolicy Bypass -File <this folder>\transfer\prepare_machine.ps1'
param([int]$PagefileMB = 32768)
$ErrorActionPreference = 'Stop'
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) { Write-Host 'Run this as Administrator.' -ForegroundColor Red; exit 1 }

# --- power: never sleep or hibernate on AC; disk stays on -------------------------------
foreach ($pair in @(@('standby-timeout-ac', 0), @('hibernate-timeout-ac', 0), @('disk-timeout-ac', 0),
                    @('standby-timeout-dc', 0), @('hibernate-timeout-dc', 0))) {
    & powercfg /change $pair[0] $pair[1] | Out-Null
}
# lid close on AC -> do nothing (GUID of the lid-close action in the current scheme)
& powercfg /setacvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 0 | Out-Null
& powercfg /setactive SCHEME_CURRENT | Out-Null
Write-Host 'power    sleep/hibernate off on AC (and DC), disk timeout off, lid close = do nothing'

# --- pagefile: fixed size, so the 11.45 GB graph plus gensim cannot hit a hard OOM -------
$cs = Get-CimInstance Win32_ComputerSystem
if ($cs.AutomaticManagedPagefile) {
    $cs | Set-CimInstance -Property @{AutomaticManagedPagefile = $false }
    Write-Host 'pagefile automatic management switched OFF'
}
$pf = Get-CimInstance Win32_PageFileSetting -ErrorAction SilentlyContinue | Where-Object { $_.Name -like 'C:*' }
if ($pf) {
    if ($pf.InitialSize -ne $PagefileMB -or $pf.MaximumSize -ne $PagefileMB) {
        $pf | Set-CimInstance -Property @{InitialSize = $PagefileMB; MaximumSize = $PagefileMB }
        Write-Host "pagefile C:\pagefile.sys set to $PagefileMB MB fixed (was $($pf.InitialSize)-$($pf.MaximumSize)) -> REBOOT REQUIRED"
    } else { Write-Host "pagefile already $PagefileMB MB fixed" }
} else {
    New-CimInstance -ClassName Win32_PageFileSetting -Property @{Name = 'C:\pagefile.sys'; InitialSize = $PagefileMB; MaximumSize = $PagefileMB } | Out-Null
    Write-Host "pagefile C:\pagefile.sys created at $PagefileMB MB fixed -> REBOOT REQUIRED"
}
$now = Get-CimInstance Win32_PageFileUsage | Measure-Object AllocatedBaseSize -Sum
Write-Host ("pagefile currently allocated: {0} MB (new size applies after reboot)" -f [int]$now.Sum)

Write-Host ''
Write-Host 'Do by hand, then reboot, then run transfer\launch_full.ps1 from a normal window:'
Write-Host '  1. Settings > Windows Update > Pause updates > 5 weeks'
Write-Host '  2. Neo4j Desktop: stop the database (frees ~1.4 GB); launch_full.ps1 refuses while java runs'
Write-Host '  3. Keep the machine plugged in; do not log off (a hidden process survives lock, not logoff)'
