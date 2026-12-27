$ErrorActionPreference = 'Stop'

$packageName = 'sonic'
$version = $env:ChocolateyPackageVersion
if ([string]::IsNullOrWhiteSpace($version)) {
    $version = '0.1.0'
}

$installerUrl = "https://github.com/mheci/sonic/releases/download/v$version/Sonic-$version-x64.msi"
$checksumSha256 = '0000000000000000000000000000000000000000000000000000000000000000'

$packageArgs = @{
    packageName    = $packageName
    fileType       = 'msi'
    url64bit       = $installerUrl
    softwareName   = 'Sonic*'
    checksum64     = $checksumSha256
    checksumType64 = 'sha256'
    silentArgs     = "/qn /norestart /l*v `"$($env:TEMP)\$($packageName).$($version).MsiInstall.log`""
    validExitCodes = @(0, 3010, 1641)
}

Install-ChocolateyPackage @packageArgs
