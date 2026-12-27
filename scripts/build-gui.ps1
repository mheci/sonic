<#
.SYNOPSIS
    Builds and tests the native Windows 11 WinUI 3 Sonic Studio solution.
#>
[CmdletBinding()]
param(
    [ValidateSet("Debug", "Release")]
    [string]$Configuration = "Release",
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$SolutionDir = Join-Path $RepoRoot "gui\SonicStudio.WinUI"
$SolutionFile = Join-Path $SolutionDir "SonicStudio.sln"
$TestsProj = Join-Path $SolutionDir "SonicStudio.Tests\SonicStudio.Tests.csproj"

if (-not (Test-Path $SolutionFile)) {
    throw "SonicStudio.sln not found at $SolutionFile"
}

Write-Host "==> Building SonicStudio.WinUI ($Configuration | x64)..." -ForegroundColor Cyan
dotnet build $SolutionFile -c $Configuration -p:Platform=x64 --nologo
if ($LASTEXITCODE -ne 0) {
    throw "dotnet build failed with exit code $LASTEXITCODE"
}

if (-not $SkipTests) {
    Write-Host "==> Running SonicStudio.Tests ($Configuration)..." -ForegroundColor Cyan
    dotnet test $TestsProj -c $Configuration --no-build --nologo
    if ($LASTEXITCODE -ne 0) {
        throw "dotnet test failed with exit code $LASTEXITCODE"
    }
}

$ExePath = Join-Path $SolutionDir "SonicStudio.WinUI\bin\x64\$Configuration\net10.0-windows10.0.26100.0\win-x64\SonicStudio.WinUI.exe"
if (-not (Test-Path $ExePath)) {
    throw "Expected WinUI executable not found at $ExePath"
}

Write-Host "==> Build complete: $ExePath" -ForegroundColor Green
