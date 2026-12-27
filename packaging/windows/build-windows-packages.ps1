<#
.SYNOPSIS
    Stages Sonic Windows binaries and builds MSIX, WiX v4 MSI, AppInstaller, Portable ZIP, and SHA-256 checksums.
.DESCRIPTION
    Packages SonicStudio.WinUI (WinUI 3), sonic.exe (CLI), sonic-agentd.exe (local daemon), and brand logo assets
    into both a Windows MSIX package (makeappx.exe) and a per-user WiX v4 MSI installer (wix build).
    Optionally code-signs outputs via a PFX certificate (file or base64 SIGNING_CERT_PFX) or Azure Trusted Signing.
#>
[CmdletBinding()]
param(
    [string]$Version = "0.1.0",
    [ValidateSet("Debug", "Release")]
    [string]$Configuration = "Release",
    [string]$OutDir = "dist\windows",
    [string]$WinUiBuildDir = "",
    [string]$RustTargetDir = "",
    [switch]$SkipMsix,
    [switch]$SkipMsi,
    [switch]$SkipPortableZip,
    [string]$SignCertPfx = "",
    [string]$SignCertPassword = "",
    [string]$TimestampUrl = "http://timestamp.digicert.com"
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$WindowsPkgDir = $PSScriptRoot

if ([string]::IsNullOrWhiteSpace($WinUiBuildDir)) {
    $WinUiBuildDir = Join-Path $RepoRoot "gui\SonicStudio.WinUI\SonicStudio.WinUI\bin\x64\$Configuration\net10.0-windows10.0.26100.0\win-x64"
}
if ([string]::IsNullOrWhiteSpace($RustTargetDir)) {
    $profileDir = if ($Configuration -eq "Debug") { "debug" } else { "release" }
    $RustTargetDir = Join-Path $RepoRoot "target\$profileDir"
}

$ResolvedOutDir = if ([System.IO.Path]::IsPathRooted($OutDir)) { $OutDir } else { Join-Path $RepoRoot $OutDir }
New-Item -ItemType Directory -Force -Path $ResolvedOutDir | Out-Null

# Validate semantic version (strip prerelease suffix for MSIX/MSI 4-part numeric versions)
if ($Version -notmatch '^(\d+\.\d+\.\d+)(?:[-+].*)?$') {
    throw "Invalid semantic version '$Version'. Expected MAJOR.MINOR.PATCH (for example 0.1.0)."
}
$NumericVersion3 = $Matches[1]
$NumericVersion4 = "$NumericVersion3.0"

function Find-WindowsSdkTool {
    param([Parameter(Mandatory = $true)][string]$ToolName)

    $fromPath = Get-Command $ToolName -ErrorAction SilentlyContinue
    if ($null -ne $fromPath) {
        return $fromPath.Source
    }

    $kitsRoot = "${env:ProgramFiles(x86)}\Windows Kits\10\bin"
    if (Test-Path $kitsRoot) {
        $candidates = Get-ChildItem -Path $kitsRoot -Directory |
            Where-Object { $_.Name -match '^\d+\.\d+\.\d+\.\d+$' } |
            Sort-Object { [version]$_.Name } -Descending
        foreach ($dir in $candidates) {
            $exe = Join-Path $dir.FullName "x64\$ToolName"
            if (Test-Path $exe) {
                return $exe
            }
        }
    }

    throw "Required Windows SDK tool '$ToolName' not found on PATH or under '$kitsRoot'."
}

function New-SolidOrScaledPng {
    param(
        [Parameter(Mandatory = $true)][string]$DestinationPath,
        [Parameter(Mandatory = $true)][int]$Width,
        [Parameter(Mandatory = $true)][int]$Height,
        [string]$SourceLogoPath = ""
    )

    try {
        Add-Type -AssemblyName System.Drawing -ErrorAction Stop
        $bmp = New-Object System.Drawing.Bitmap($Width, $Height)
        $gfx = [System.Drawing.Graphics]::FromImage($bmp)
        $gfx.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::HighQuality
        $gfx.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
        $gfx.Clear([System.Drawing.Color]::FromArgb(255, 11, 15, 23))

        if (-not [string]::IsNullOrWhiteSpace($SourceLogoPath) -and (Test-Path $SourceLogoPath)) {
            $src = [System.Drawing.Image]::FromFile($SourceLogoPath)
            try {
                $pad = [int]([math]::Min($Width, $Height) * 0.12)
                $availW = [math]::Max(1, $Width - (2 * $pad))
                $availH = [math]::Max(1, $Height - (2 * $pad))
                $scale = [math]::Min($availW / $src.Width, $availH / $src.Height)
                $drawW = [int]([math]::Round($src.Width * $scale))
                $drawH = [int]([math]::Round($src.Height * $scale))
                $drawX = [int](($Width - $drawW) / 2)
                $drawY = [int](($Height - $drawH) / 2)
                $gfx.DrawImage($src, $drawX, $drawY, $drawW, $drawH)
            } finally {
                $src.Dispose()
            }
        }

        $bmp.Save($DestinationPath, [System.Drawing.Imaging.ImageFormat]::Png)
        $gfx.Dispose()
        $bmp.Dispose()
        return
    } catch {
        if (-not [string]::IsNullOrWhiteSpace($SourceLogoPath) -and (Test-Path $SourceLogoPath)) {
            Copy-Item -Path $SourceLogoPath -Destination $DestinationPath -Force
            return
        }
        throw "Unable to generate or copy PNG asset for '$DestinationPath': $_"
    }
}

function Invoke-CodeSigning {
    param(
        [Parameter(Mandatory = $true)][string[]]$TargetFiles
    )

    $pfxInput = if (-not [string]::IsNullOrWhiteSpace($SignCertPfx)) { $SignCertPfx } else { $env:SIGNING_CERT_PFX }
    $pfxPass = if (-not [string]::IsNullOrWhiteSpace($SignCertPassword)) { $SignCertPassword } else { $env:SIGNING_CERT_PASSWORD }
    $azureEndpoint = $env:AZURE_TRUSTED_SIGNING_ENDPOINT
    $azureAccount = $env:AZURE_TRUSTED_SIGNING_ACCOUNT
    $azureProfile = $env:AZURE_TRUSTED_SIGNING_PROFILE

    if (-not [string]::IsNullOrWhiteSpace($pfxInput)) {
        $signtool = Find-WindowsSdkTool -ToolName "signtool.exe"
        $tempPfxPath = $null
        try {
            if (Test-Path $pfxInput) {
                $certFile = (Resolve-Path $pfxInput).Path
            } else {
                $tempPfxPath = Join-Path ([System.IO.Path]::GetTempPath()) ("sonic-sign-" + [guid]::NewGuid().ToString("N") + ".pfx")
                [System.IO.File]::WriteAllBytes($tempPfxPath, [Convert]::FromBase64String($pfxInput.Trim()))
                $certFile = $tempPfxPath
            }

            foreach ($file in $TargetFiles) {
                Write-Host "==> Signing $(Split-Path -Leaf $file) with PFX certificate..." -ForegroundColor Cyan
                $argsList = @("sign", "/fd", "SHA256", "/tr", $TimestampUrl, "/td", "SHA256", "/f", $certFile)
                if (-not [string]::IsNullOrWhiteSpace($pfxPass)) {
                    $argsList += @("/p", $pfxPass)
                }
                $argsList += $file
                & $signtool @argsList
                if ($LASTEXITCODE -ne 0) {
                    throw "signtool.exe failed signing '$file' with exit code $LASTEXITCODE"
                }
            }
        } finally {
            if ($null -ne $tempPfxPath -and (Test-Path $tempPfxPath)) {
                Remove-Item -Path $tempPfxPath -Force -ErrorAction SilentlyContinue
            }
        }
        return
    }

    if (-not [string]::IsNullOrWhiteSpace($azureEndpoint) -and
        -not [string]::IsNullOrWhiteSpace($azureAccount) -and
        -not [string]::IsNullOrWhiteSpace($azureProfile)) {
        $signtool = Find-WindowsSdkTool -ToolName "signtool.exe"
        $dlibPath = $env:AZURE_TRUSTED_SIGNING_DLIB
        if ([string]::IsNullOrWhiteSpace($dlibPath)) {
            $dlibCandidate = Get-ChildItem -Path "$env:USERPROFILE\.nuget\packages\microsoft.trusted.signing.client" -Recurse -Filter "Azure.CodeSigning.Dlib.dll" -ErrorAction SilentlyContinue |
                Where-Object { $_.FullName -match 'x64' } |
                Select-Object -First 1
            if ($null -ne $dlibCandidate) {
                $dlibPath = $dlibCandidate.FullName
            }
        }
        if ([string]::IsNullOrWhiteSpace($dlibPath) -or -not (Test-Path $dlibPath)) {
            throw "Azure Trusted Signing secrets are configured, but Azure.CodeSigning.Dlib.dll was not found. Set AZURE_TRUSTED_SIGNING_DLIB or install Microsoft.Trusted.Signing.Client."
        }

        $metadataFile = Join-Path ([System.IO.Path]::GetTempPath()) ("sonic-trusted-signing-" + [guid]::NewGuid().ToString("N") + ".json")
        try {
            @{
                Endpoint               = $azureEndpoint
                CodeSigningAccountName = $azureAccount
                CertificateProfileName = $azureProfile
            } | ConvertTo-Json | Set-Content -Encoding UTF8 -Path $metadataFile

            foreach ($file in $TargetFiles) {
                Write-Host "==> Signing $(Split-Path -Leaf $file) with Azure Trusted Signing..." -ForegroundColor Cyan
                & $signtool sign /v /fd SHA256 /tr "http://timestamp.acs.microsoft.com" /td SHA256 /dlib $dlibPath /dmdf $metadataFile $file
                if ($LASTEXITCODE -ne 0) {
                    throw "signtool.exe (Azure Trusted Signing) failed on '$file' with exit code $LASTEXITCODE"
                }
            }
        } finally {
            if (Test-Path $metadataFile) {
                Remove-Item -Path $metadataFile -Force -ErrorAction SilentlyContinue
            }
        }
        return
    }

    Write-Host "==> No code-signing credentials configured; keeping unsigned build artifacts." -ForegroundColor Yellow
}

# Verify required build outputs exist before staging
$WinUiExe = Join-Path $WinUiBuildDir "SonicStudio.WinUI.exe"
$SonicCliExe = Join-Path $RustTargetDir "sonic.exe"
$SonicAgentdExe = Join-Path $RustTargetDir "sonic-agentd.exe"

foreach ($required in @($WinUiExe, $SonicCliExe, $SonicAgentdExe)) {
    if (-not (Test-Path $required)) {
        throw "Required build artifact not found: $required"
    }
}

$StageRoot = Join-Path $ResolvedOutDir "_stage"
if (Test-Path $StageRoot) {
    Remove-Item -Path $StageRoot -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $StageRoot | Out-Null

Write-Host "==> Staging SonicStudio.WinUI, sonic.exe, and sonic-agentd.exe into $StageRoot..." -ForegroundColor Cyan
Copy-Item -Path (Join-Path $WinUiBuildDir "*") -Destination $StageRoot -Recurse -Force
Copy-Item -Path $SonicCliExe -Destination (Join-Path $StageRoot "sonic.exe") -Force
Copy-Item -Path $SonicAgentdExe -Destination (Join-Path $StageRoot "sonic-agentd.exe") -Force

$LicenseFile = Join-Path $RepoRoot "LICENSE"
if (Test-Path $LicenseFile) {
    Copy-Item -Path $LicenseFile -Destination (Join-Path $StageRoot "LICENSE") -Force
}

# Stage brand logos and MSIX visual assets from assets/logo/
$LogoDir = Join-Path $RepoRoot "assets\logo"
$StageAssetsDir = Join-Path $StageRoot "Assets"
New-Item -ItemType Directory -Force -Path $StageAssetsDir | Out-Null

$SourceLogo512 = Join-Path $LogoDir "sonic-512.png"
$SourceLogo256 = Join-Path $LogoDir "sonic-256.png"
$SourceLogo64 = Join-Path $LogoDir "sonic-64.png"
$SourceLogo48 = Join-Path $LogoDir "sonic-48.png"
$SourceIco = Join-Path $LogoDir "sonic.ico"

if (Test-Path $SourceIco) {
    Copy-Item -Path $SourceIco -Destination (Join-Path $StageRoot "sonic.ico") -Force
} else {
    throw "Required Windows icon not found at $SourceIco"
}

$primaryPng = if (Test-Path $SourceLogo512) { $SourceLogo512 } elseif (Test-Path $SourceLogo256) { $SourceLogo256 } else { "" }
New-SolidOrScaledPng -DestinationPath (Join-Path $StageAssetsDir "StoreLogo.png") -Width 50 -Height 50 -SourceLogoPath $(if (Test-Path $SourceLogo64) { $SourceLogo64 } else { $primaryPng })
New-SolidOrScaledPng -DestinationPath (Join-Path $StageAssetsDir "Square44x44Logo.png") -Width 44 -Height 44 -SourceLogoPath $(if (Test-Path $SourceLogo48) { $SourceLogo48 } else { $primaryPng })
New-SolidOrScaledPng -DestinationPath (Join-Path $StageAssetsDir "Square150x150Logo.png") -Width 150 -Height 150 -SourceLogoPath $(if (Test-Path $SourceLogo256) { $SourceLogo256 } else { $primaryPng })
New-SolidOrScaledPng -DestinationPath (Join-Path $StageAssetsDir "Wide310x150Logo.png") -Width 310 -Height 150 -SourceLogoPath $primaryPng
New-SolidOrScaledPng -DestinationPath (Join-Path $StageAssetsDir "SplashScreen.png") -Width 620 -Height 300 -SourceLogoPath $primaryPng

# Stamp AppxManifest.xml with exact package version (required filename by makeappx.exe)
$ManifestTemplate = Join-Path $WindowsPkgDir "Package.appxmanifest"
$StagedManifest = Join-Path $StageRoot "AppxManifest.xml"
[xml]$manifestXml = Get-Content -Raw -Path $ManifestTemplate
$manifestXml.Package.Identity.Version = $NumericVersion4
$manifestXml.Save($StagedManifest)

$ProducedSignables = New-Object System.Collections.Generic.List[string]
$ProducedArtifacts = New-Object System.Collections.Generic.List[string]

# 1. Build MSIX via makeappx.exe
if (-not $SkipMsix) {
    $makeappx = Find-WindowsSdkTool -ToolName "makeappx.exe"
    $MsixPath = Join-Path $ResolvedOutDir "Sonic-$Version-x64.msix"
    Write-Host "==> Building MSIX package: $MsixPath..." -ForegroundColor Cyan
    & $makeappx pack /o /d $StageRoot /p $MsixPath
    if ($LASTEXITCODE -ne 0) {
        throw "makeappx.exe failed with exit code $LASTEXITCODE"
    }
    $ProducedSignables.Add($MsixPath)
    $ProducedArtifacts.Add($MsixPath)

    # Stamp AppInstaller manifest for GitHub Releases auto-update
    $AppInstallerTemplate = Join-Path $WindowsPkgDir "AppInstaller.appinstaller"
    $OutAppInstaller = Join-Path $ResolvedOutDir "Sonic.appinstaller"
    [xml]$appInstXml = Get-Content -Raw -Path $AppInstallerTemplate
    $appInstXml.AppInstaller.Version = $NumericVersion4
    $appInstXml.AppInstaller.MainPackage.Version = $NumericVersion4
    $appInstXml.AppInstaller.MainPackage.Uri = "https://github.com/mheci/sonic/releases/latest/download/Sonic-$Version-x64.msix"
    $appInstXml.Save($OutAppInstaller)
    $ProducedArtifacts.Add($OutAppInstaller)
}

# 2. Build WiX v4 MSI via wix build
if (-not $SkipMsi) {
    $wixCmd = Get-Command wix -ErrorAction SilentlyContinue
    if ($null -eq $wixCmd) {
        throw "WiX v4 CLI ('wix') not found on PATH. Install with: dotnet tool install --global wix --version 4.*"
    }
    $WxsPath = Join-Path $WindowsPkgDir "Sonic.wxs"
    $MsiPath = Join-Path $ResolvedOutDir "Sonic-$Version-x64.msi"
    Write-Host "==> Building WiX v4 MSI installer: $MsiPath..." -ForegroundColor Cyan
    & $wixCmd.Source build $WxsPath `
        -arch x64 `
        -d "ProductVersion=$NumericVersion3" `
        -d "StageDir=$StageRoot" `
        -o $MsiPath
    if ($LASTEXITCODE -ne 0) {
        throw "wix build failed with exit code $LASTEXITCODE"
    }
    $ProducedSignables.Add($MsiPath)
    $ProducedArtifacts.Add($MsiPath)
}

# 3. Optional code signing before computing checksums
if ($ProducedSignables.Count -gt 0) {
    Invoke-CodeSigning -TargetFiles $ProducedSignables.ToArray()
}

# 4. Build Portable ZIP archive
if (-not $SkipPortableZip) {
    $ZipPath = Join-Path $ResolvedOutDir "Sonic-$Version-windows-x64-portable.zip"
    if (Test-Path $ZipPath) {
        Remove-Item -Path $ZipPath -Force
    }
    Write-Host "==> Creating portable ZIP archive: $ZipPath..." -ForegroundColor Cyan
    $PortableStage = Join-Path $ResolvedOutDir "_portable_stage"
    if (Test-Path $PortableStage) {
        Remove-Item -Path $PortableStage -Recurse -Force
    }
    Copy-Item -Path $StageRoot -Destination $PortableStage -Recurse -Force
    Remove-Item -Path (Join-Path $PortableStage "Package.appxmanifest") -Force -ErrorAction SilentlyContinue
    Remove-Item -Path (Join-Path $PortableStage "Assets") -Recurse -Force -ErrorAction SilentlyContinue
    Compress-Archive -Path (Join-Path $PortableStage "*") -DestinationPath $ZipPath -CompressionLevel Optimal
    Remove-Item -Path $PortableStage -Recurse -Force
    $ProducedArtifacts.Add($ZipPath)
}

# Clean temporary staging directory before checksum generation
Remove-Item -Path $StageRoot -Recurse -Force

# 5. Generate SHA256SUMS-windows.txt
$ChecksumPath = Join-Path $ResolvedOutDir "SHA256SUMS-windows.txt"
$ChecksumLines = New-Object System.Collections.Generic.List[string]
foreach ($artifact in ($ProducedArtifacts | Sort-Object)) {
    $hash = (Get-FileHash -Path $artifact -Algorithm SHA256).Hash.ToLowerInvariant()
    $leaf = Split-Path -Leaf $artifact
    $ChecksumLines.Add("$hash  $leaf")
}
$ChecksumLines | Set-Content -Encoding UTF8 -Path $ChecksumPath

Write-Host "==> Windows packaging complete. Checksums written to ${ChecksumPath}:" -ForegroundColor Green
Get-Content -Path $ChecksumPath
