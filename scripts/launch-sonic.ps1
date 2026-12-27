<#
.SYNOPSIS
    Launches Sonic Studio (WinUI 3), optionally starting sonic-server and sonic-agentd in the background.
#>
[CmdletBinding()]
param(
    [ValidateSet("Release", "Debug")]
    [string]$Configuration = "Release",
    [switch]$BuildIfMissing,
    [switch]$NoBackends
)

$ErrorActionPreference = "Stop"

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$ExePath = Join-Path $RepoRoot "gui\SonicStudio.WinUI\SonicStudio.WinUI\bin\x64\$Configuration\net10.0-windows10.0.26100.0\win-x64\SonicStudio.WinUI.exe"

if (-not (Test-Path $ExePath)) {
    if ($BuildIfMissing) {
        & (Join-Path $PSScriptRoot "build-gui.ps1") -Configuration $Configuration -SkipTests
    } else {
        throw "SonicStudio.WinUI.exe not found at $ExePath. Run scripts\build-gui.ps1 -Configuration $Configuration first (or pass -BuildIfMissing)."
    }
}

if (-not $NoBackends) {
    $ServerCandidates = @(
        (Join-Path $RepoRoot "build\sonic-server.exe"),
        (Join-Path $RepoRoot "build\Release\sonic-server.exe")
    )
    $ServerExe = $ServerCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    if ($ServerExe -and -not (Get-Process -Name "sonic-server" -ErrorAction SilentlyContinue)) {
        Write-Host "==> Starting sonic-server on 127.0.0.1:11435..." -ForegroundColor Cyan
        Start-Process -FilePath $ServerExe -ArgumentList "--host 127.0.0.1 --port 11435" -WindowStyle Hidden
    }

    $DaemonCandidates = @(
        (Join-Path $RepoRoot "target\release\sonic-agentd.exe"),
        (Join-Path $RepoRoot "target\debug\sonic-agentd.exe")
    )
    $DaemonExe = $DaemonCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    if ($DaemonExe -and -not (Get-Process -Name "sonic-agentd" -ErrorAction SilentlyContinue)) {
        Write-Host "==> Starting sonic-agentd on 127.0.0.1:11436..." -ForegroundColor Cyan
        Start-Process -FilePath $DaemonExe -WindowStyle Hidden
    }
}

Write-Host "==> Launching Sonic Studio ($Configuration)..." -ForegroundColor Green
Start-Process -FilePath $ExePath -WorkingDirectory (Split-Path $ExePath -Parent)
