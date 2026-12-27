<#
.SYNOPSIS
    Launches Sonic Desktop (native GPU-rendered Rune app), optionally starting sonic-server and sonic-agentd in the background.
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
$ProfileDir = if ($Configuration -eq "Debug") { "debug" } else { "release" }
$DesktopExe = Join-Path $RepoRoot "target\$ProfileDir\sonic-desktop.exe"

if (-not (Test-Path $DesktopExe)) {
    $FallbackProfile = if ($ProfileDir -eq "release") { "debug" } else { "release" }
    $FallbackExe = Join-Path $RepoRoot "target\$FallbackProfile\sonic-desktop.exe"
    if (-not $BuildIfMissing -and (Test-Path $FallbackExe)) {
        $DesktopExe = $FallbackExe
    } elseif ($BuildIfMissing) {
        $cargoArgs = @("build", "-p", "sonic-desktop")
        if ($Configuration -eq "Release") { $cargoArgs += "--release" }
        Write-Host "==> Building sonic-desktop ($Configuration)..." -ForegroundColor Cyan
        & cargo @cargoArgs
        if ($LASTEXITCODE -ne 0) {
            throw "cargo build -p sonic-desktop failed with exit code $LASTEXITCODE"
        }
    } else {
        throw "sonic-desktop.exe not found at $DesktopExe. Run `cargo build --release -p sonic-desktop` first (or pass -BuildIfMissing)."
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

Write-Host "==> Launching Sonic Desktop ($DesktopExe)..." -ForegroundColor Green
Start-Process -FilePath $DesktopExe -WorkingDirectory $RepoRoot
