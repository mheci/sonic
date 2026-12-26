param(
    [string]$BuildDir = "build",
    [string]$Config = "Release",
    [string]$CudaArch = "89"
)

$ErrorActionPreference = "Stop"

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vsPath = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
if (-not (Test-Path "$vsPath\VC\Auxiliary\Build\vcvars64.bat")) {
    $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
}

$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
$cmake  = Join-Path $vsPath "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
$ninja  = Join-Path $vsPath "Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"

if (-not (Test-Path $vcvars)) { throw "vcvars64.bat not found at $vcvars" }
if (-not (Test-Path $cmake))  { $cmake = (Get-Command cmake).Source }
if (-not (Test-Path $ninja))  { $ninja = (Get-Command ninja).Source }

$root = Split-Path -Parent $PSScriptRoot
$bdir = Join-Path $root $BuildDir

$cmd = "call `"$vcvars`" >nul && `"$cmake`" -S `"$root`" -B `"$bdir`" -G Ninja -DCMAKE_MAKE_PROGRAM=`"$ninja`" -DCMAKE_BUILD_TYPE=$Config -DCMAKE_CUDA_ARCHITECTURES=$CudaArch && `"$cmake`" --build `"$bdir`" --parallel"
cmd /c $cmd
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
