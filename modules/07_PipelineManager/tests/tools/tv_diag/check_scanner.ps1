# ============================================================================
# check_scanner.ps1 - is the scanner enumerated by the OS? (261207; run after connecting power + USB)
#
#   The FIRST run must happen with the scanner DISCONNECTED: it saves the list of present devices as a
#   baseline. Later runs list what appeared since then (COM port, cameras) and give a verdict, so a
#   real-machine session is not started in vain.
#
#   Baseline file: %TEMP%\opencode\tv_diag\pnp_baseline.txt   (delete it to take a new baseline)
# Usage:   powershell -ExecutionPolicy Bypass -File <this file>
# ============================================================================
$ErrorActionPreference = 'Stop'
$dir = Join-Path $env:TEMP 'opencode\tv_diag'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$base = Join-Path $dir 'pnp_baseline.txt'
$now = @(Get-PnpDevice -PresentOnly -ErrorAction SilentlyContinue | Select-Object -ExpandProperty InstanceId | Sort-Object)
$com = @([System.IO.Ports.SerialPort]::GetPortNames() | Sort-Object)

if (-not (Test-Path $base)) {
    $now | Set-Content -Encoding utf8 $base
    "baseline saved: $($now.Count) devices present now -> $base"
    if ($com.Count -ge 1) {
        "WARNING: a COM port is present right now ($($com -join ', ')) - was the scanner really disconnected?"
        "         delete the baseline file and take it again with the scanner unplugged."
    }
    "Run again after connecting the scanner."
    return
}

$old = @(Get-Content $base)
$new = @($now | Where-Object { $old -notcontains $_ })
$gone = @($old | Where-Object { $now -notcontains $_ })
"COM ports now: " + $(if ($com.Count) { $com -join ', ' } else { '(none)' })
"devices appeared since the baseline (scanner disconnected): $($new.Count)"
foreach ($id in $new) {
    $d = Get-PnpDevice -InstanceId $id -ErrorAction SilentlyContinue
    if ($d) { "   {0,-14} {1,-8} {2}" -f $d.Class, $d.Status, $d.FriendlyName }
}
"devices gone since the baseline: $($gone.Count)"
$ok = ($com.Count -ge 1) -and ($new.Count -ge 3)
$verdict = if ($ok) { 'scanner looks connected (COM port present, new devices appeared)' } else { 'scanner NOT fully enumerated -- check power / USB, replug' }
"VERDICT: $verdict"
