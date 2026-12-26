[CmdletBinding()]
param(
    [string]$Tag = "latest",
    [string]$CudaVersion = "13.5",
    [string]$OutDir = "",
    [switch]$Force,
    [switch]$KeepArchives
)

$ErrorActionPreference = "Stop"

function Resolve-SharedRepoRoot {
    $gitCmd = Get-Command git -ErrorAction SilentlyContinue
    if ($null -ne $gitCmd) {
        $commonDir = & git -C $PSScriptRoot rev-parse --path-format=absolute --git-common-dir 2>$null
        if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($commonDir)) {
            return (Split-Path -Parent $commonDir.Trim())
        }
    }
    return (Split-Path -Parent $PSScriptRoot)
}

if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $repoRoot = Resolve-SharedRepoRoot
    $OutDir = Join-Path $repoRoot "bench_tools\llama-cpp-cuda"
}

$requiredBins = @(
    "llama-bench.exe",
    "llama-cli.exe",
    "llama-mtmd-cli.exe",
    "llama-server.exe"
)

$allPresent = $true
foreach ($bin in $requiredBins) {
    if (-not (Test-Path (Join-Path $OutDir $bin))) {
        $allPresent = $false
        break
    }
}
$cudartPresent = @(Get-ChildItem -Path $OutDir -Filter "cudart64_*.dll" -ErrorAction SilentlyContinue).Count -gt 0

$versionFile = Join-Path $OutDir "VERSION.json"
if (-not $Force -and $allPresent -and $cudartPresent -and (Test-Path $versionFile)) {
    $installed = Get-Content -Raw -Path $versionFile | ConvertFrom-Json
    if ($Tag -eq "latest" -or $installed.tag -eq $Tag) {
        Write-Host "llama-cpp-cuda ($($installed.tag), CUDA $($installed.cuda_version)) already installed at $OutDir"
        exit 0
    }
}

$headers = @{
    "User-Agent" = "sonic-bench-downloader"
    "Accept"     = "application/vnd.github+json"
}

$escapedCuda = [regex]::Escape($CudaVersion)
$llamaPattern = "^llama-.*-bin-win-cuda-$escapedCuda-x64\.zip$"
$cudartPattern = "^cudart-llama-.*win-cuda-$escapedCuda-x64\.zip$"

$selectedRelease = $null
$llamaAsset = $null
$cudartAsset = $null

if ($Tag -eq "latest") {
    Write-Host "Querying GitHub Releases API for latest ggml-org/llama.cpp Windows CUDA $CudaVersion x64 build..."
    $releases = Invoke-RestMethod -Uri "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15" -Headers $headers
    foreach ($rel in $releases) {
        $lAsset = $rel.assets | Where-Object { $_.name -match $llamaPattern } | Select-Object -First 1
        $cAsset = $rel.assets | Where-Object { $_.name -match $cudartPattern } | Select-Object -First 1
        if ($null -ne $lAsset -and $null -ne $cAsset) {
            $selectedRelease = $rel
            $llamaAsset = $lAsset
            $cudartAsset = $cAsset
            break
        }
    }
} else {
    Write-Host "Querying GitHub Releases API for ggml-org/llama.cpp tag '$Tag'..."
    $rel = Invoke-RestMethod -Uri "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/$Tag" -Headers $headers
    $selectedRelease = $rel
    $llamaAsset = $rel.assets | Where-Object { $_.name -match $llamaPattern } | Select-Object -First 1
    $cudartAsset = $rel.assets | Where-Object { $_.name -match $cudartPattern } | Select-Object -First 1
}

if ($null -eq $selectedRelease -or $null -eq $llamaAsset -or $null -eq $cudartAsset) {
    throw "Could not find matching Windows CUDA $CudaVersion x64 assets (llama + cudart) for tag '$Tag'."
}

Write-Host "Selected release: $($selectedRelease.tag_name) ($($selectedRelease.published_at))"
Write-Host "  Main binary : $($llamaAsset.name) ($([math]::Round($llamaAsset.size / 1MB, 1)) MiB)"
Write-Host "  CUDA runtime: $($cudartAsset.name) ($([math]::Round($cudartAsset.size / 1MB, 1)) MiB)"

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$downloadDir = Join-Path $OutDir "_downloads"
New-Item -ItemType Directory -Force -Path $downloadDir | Out-Null

function Invoke-AssetDownloadAndExtract {
    param(
        [Parameter(Mandatory = $true)] $Asset,
        [Parameter(Mandatory = $true)] [string]$DownloadRoot,
        [Parameter(Mandatory = $true)] [string]$ExtractRoot
    )

    $zipPath = Join-Path $DownloadRoot $Asset.name
    $needDownload = $true
    if (Test-Path $zipPath) {
        $existingLen = (Get-Item $zipPath).Length
        if ($existingLen -eq [int64]$Asset.size) {
            Write-Host "Reusing cached archive $($Asset.name) ($existingLen bytes)"
            $needDownload = $false
        } else {
            Remove-Item -Force $zipPath
        }
    }

    if ($needDownload) {
        Write-Host "Downloading $($Asset.browser_download_url) ..."
        $aria2Cmd = Get-Command aria2c.exe -ErrorAction SilentlyContinue
        if ($null -eq $aria2Cmd) {
            $aria2Cmd = Get-Command aria2c -ErrorAction SilentlyContinue
        }
        if ($null -ne $aria2Cmd) {
            & $aria2Cmd.Source -x 16 -s 16 -k 1M --file-allocation=none --allow-overwrite=true --auto-file-renaming=false --retry-wait=2 --max-tries=5 -d $DownloadRoot -o $Asset.name $Asset.browser_download_url
            if ($LASTEXITCODE -ne 0) {
                Write-Warning "aria2c failed with exit code $LASTEXITCODE; falling back to curl.exe..."
                & curl.exe -fL --retry 3 --retry-delay 2 -o $zipPath $Asset.browser_download_url
                if ($LASTEXITCODE -ne 0) {
                    throw "curl.exe failed downloading $($Asset.name) with exit code $LASTEXITCODE"
                }
            }
        } else {
            & curl.exe -fL --retry 3 --retry-delay 2 -o $zipPath $Asset.browser_download_url
            if ($LASTEXITCODE -ne 0) {
                throw "curl.exe failed downloading $($Asset.name) with exit code $LASTEXITCODE"
            }
        }
        $actualLen = (Get-Item $zipPath).Length
        if ($actualLen -ne [int64]$Asset.size) {
            throw "Downloaded size mismatch for $($Asset.name): expected $($Asset.size), got $actualLen"
        }
    }

    Write-Host "Extracting $($Asset.name) -> $ExtractRoot ..."
    $tarCmd = Get-Command tar.exe -ErrorAction SilentlyContinue
    if ($null -ne $tarCmd) {
        & tar.exe -xf $zipPath -C $ExtractRoot
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "tar.exe exited with $LASTEXITCODE, falling back to Expand-Archive..."
            Expand-Archive -Path $zipPath -DestinationPath $ExtractRoot -Force
        }
    } else {
        Expand-Archive -Path $zipPath -DestinationPath $ExtractRoot -Force
    }
}

if ($Force -or -not ($allPresent -and $cudartPresent)) {
    Invoke-AssetDownloadAndExtract -Asset $cudartAsset -DownloadRoot $downloadDir -ExtractRoot $OutDir
    Invoke-AssetDownloadAndExtract -Asset $llamaAsset -DownloadRoot $downloadDir -ExtractRoot $OutDir

    # Flatten if archives extracted into a nested subdirectory (e.g. build/bin)
    if (-not (Test-Path (Join-Path $OutDir "llama-bench.exe"))) {
        $foundBench = Get-ChildItem -Path $OutDir -Recurse -Filter "llama-bench.exe" |
            Where-Object { $_.FullName -notlike "$downloadDir*" } |
            Select-Object -First 1
        if ($null -ne $foundBench) {
            $nestedDir = $foundBench.DirectoryName
            Write-Host "Flattening nested binaries from $nestedDir -> $OutDir ..."
            Get-ChildItem -Path $nestedDir -Force | ForEach-Object {
                Copy-Item -Path $_.FullName -Destination $OutDir -Recurse -Force
            }
        }
    }
} else {
    Write-Host "Binaries and CUDA runtime DLLs already present in $OutDir; verifying startup and updating VERSION.json..."
}

if (-not $KeepArchives -and (Test-Path $downloadDir)) {
    Remove-Item -Recurse -Force $downloadDir
}

foreach ($bin in $requiredBins) {
    $binPath = Join-Path $OutDir $bin
    if (-not (Test-Path $binPath)) {
        throw "Verification failed: expected binary missing at $binPath"
    }
}

$cudartDlls = @(Get-ChildItem -Path $OutDir -Filter "cudart64_*.dll" -ErrorAction SilentlyContinue)
if ($cudartDlls.Count -eq 0) {
    throw "Verification failed: cudart64_*.dll not found in $OutDir"
}

Write-Host "Verifying llama-bench.exe startup..."
$benchExe = Join-Path $OutDir "llama-bench.exe"
$verOut = & cmd.exe /c "`"$benchExe`" --version 2>&1"
if ($LASTEXITCODE -ne 0) {
    throw "llama-bench.exe --version failed with exit code $LASTEXITCODE : $verOut"
}
$verOut | ForEach-Object { Write-Host "  $_" }

$meta = [ordered]@{
    tag              = $selectedRelease.tag_name
    published_at     = $selectedRelease.published_at
    cuda_version     = $CudaVersion
    llama_asset      = $llamaAsset.name
    llama_url        = $llamaAsset.browser_download_url
    llama_size       = $llamaAsset.size
    cudart_asset     = $cudartAsset.name
    cudart_url       = $cudartAsset.browser_download_url
    cudart_size      = $cudartAsset.size
    installed_at_utc = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
}
$meta | ConvertTo-Json -Depth 4 | Set-Content -Encoding UTF8 -Path $versionFile

Write-Host "Successfully installed llama-cpp-cuda $($selectedRelease.tag_name) to $OutDir"
