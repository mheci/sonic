[CmdletBinding()]
param(
    [ValidateSet("llama", "sonic", "both")]
    [string]$Target = "both",

    [string]$ModelDir = "C:\Users\mah\GUFFs\Huihui-gemma-4-E4B-it-qat",
    [string]$MainModel = "",
    [string]$MmprojModel = "",
    [string]$MtpModel = "",

    [string]$LlamaBinDir = "",
    [string]$SonicBinDir = "",

    [string]$OutJson = "",
    [string]$OutMarkdown = "",

    [int]$Repetitions = 3,
    [switch]$Quick,
    [switch]$ReuseLlamaBaseline
)

$ErrorActionPreference = "Stop"

if ($Quick) {
    $Repetitions = 1
}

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

$sharedRoot = Resolve-SharedRepoRoot
$worktreeRoot = Split-Path -Parent $PSScriptRoot
$fixturesDir = Join-Path $PSScriptRoot "fixtures"
$promptsPath = Join-Path $fixturesDir "prompts.json"

if (-not (Test-Path $promptsPath)) {
    throw "Fixtures file missing at $promptsPath"
}
$promptsDoc = Get-Content -Raw -Path $promptsPath | ConvertFrom-Json

# Resolve model files
if (-not (Test-Path $ModelDir)) {
    throw "ModelDir not found: $ModelDir"
}
if ([string]::IsNullOrWhiteSpace($MainModel)) {
    $candidate = Get-ChildItem -Path $ModelDir -Filter "*.gguf" |
        Where-Object { $_.Name -notmatch "^(mmproj|mtp)" } |
        Sort-Object Length -Descending |
        Select-Object -First 1
    if ($null -eq $candidate) {
        throw "Could not auto-detect main GGUF model in $ModelDir"
    }
    $MainModel = $candidate.FullName
}
if ([string]::IsNullOrWhiteSpace($MmprojModel)) {
    $mm = Get-ChildItem -Path $ModelDir -Filter "mmproj*.gguf" | Select-Object -First 1
    if ($null -ne $mm) { $MmprojModel = $mm.FullName }
}
if ([string]::IsNullOrWhiteSpace($MtpModel)) {
    $mt = Get-ChildItem -Path $ModelDir -Filter "mtp*.gguf" | Select-Object -First 1
    if ($null -ne $mt) { $MtpModel = $mt.FullName }
}

if ([string]::IsNullOrWhiteSpace($LlamaBinDir)) {
    $LlamaBinDir = Join-Path $sharedRoot "bench_tools\llama-cpp-cuda"
}

$benchOutDir = Join-Path $sharedRoot "bench_tools"
New-Item -ItemType Directory -Force -Path $benchOutDir | Out-Null

if ([string]::IsNullOrWhiteSpace($OutJson)) {
    $OutJson = Join-Path $benchOutDir "benchmark_comparison.json"
}
if ([string]::IsNullOrWhiteSpace($OutMarkdown)) {
    $OutMarkdown = Join-Path $benchOutDir "benchmark_comparison.md"
}

function Get-GpuSnapshot {
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($null -eq $smi) {
        return [ordered]@{ used_mib = 0.0; total_mib = 0.0; free_mib = 0.0; temp_c = 0.0; util_pct = 0.0; name = "Unknown" }
    }
    $line = & nvidia-smi --query-gpu=name,memory.used,memory.total,memory.free,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>$null | Select-Object -First 1
    if ([string]::IsNullOrWhiteSpace($line)) {
        return [ordered]@{ used_mib = 0.0; total_mib = 0.0; free_mib = 0.0; temp_c = 0.0; util_pct = 0.0; name = "Unknown" }
    }
    $parts = $line -split ","
    return [ordered]@{
        name      = $parts[0].Trim()
        used_mib  = [double]$parts[1].Trim()
        total_mib = [double]$parts[2].Trim()
        free_mib  = [double]$parts[3].Trim()
        temp_c    = [double]$parts[4].Trim()
        util_pct  = [double]$parts[5].Trim()
    }
}

function Format-CommandArg {
    param([string]$Arg)
    if ($Arg -match '[\s"]') {
        $escaped = $Arg -replace '"', '\"'
        return "`"$escaped`""
    }
    return $Arg
}

function Invoke-MonitoredProcess {
    param(
        [Parameter(Mandatory = $true)] [string]$FilePath,
        [Parameter(Mandatory = $true)] [string[]]$ArgumentList,
        [int]$TimeoutSeconds = 600
    )

    $idleGpu = Get-GpuSnapshot
    $peakVram = [double]$idleGpu.used_mib
    $peakTemp = [double]$idleGpu.temp_c
    $peakUtil = 0.0
    $peakRamMib = 0.0

    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $FilePath
    $psi.Arguments = ($ArgumentList | ForEach-Object { Format-CommandArg $_ }) -join " "
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $psi.StandardOutputEncoding = [System.Text.Encoding]::UTF8
    $psi.StandardErrorEncoding = [System.Text.Encoding]::UTF8

    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi

    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    [void]$proc.Start()
    $outTask = $proc.StandardOutput.ReadToEndAsync()
    $errTask = $proc.StandardError.ReadToEndAsync()

    while (-not $proc.WaitForExit(150)) {
        if ($sw.Elapsed.TotalSeconds -gt $TimeoutSeconds) {
            try { $proc.Kill() } catch {}
            throw "Process timed out after ${TimeoutSeconds}s: $FilePath $($psi.Arguments)"
        }
        $gpu = Get-GpuSnapshot
        if ($gpu.used_mib -gt $peakVram) { $peakVram = $gpu.used_mib }
        if ($gpu.temp_c -gt $peakTemp) { $peakTemp = $gpu.temp_c }
        if ($gpu.util_pct -gt $peakUtil) { $peakUtil = $gpu.util_pct }
        try {
            $proc.Refresh()
            $wsMib = $proc.WorkingSet64 / 1MB
            if ($wsMib -gt $peakRamMib) { $peakRamMib = $wsMib }
        } catch {}
    }
    $sw.Stop()

    $gpuEnd = Get-GpuSnapshot
    if ($gpuEnd.used_mib -gt $peakVram) { $peakVram = $gpuEnd.used_mib }

    $stdout = $outTask.GetAwaiter().GetResult()
    $stderr = $errTask.GetAwaiter().GetResult()

    return [ordered]@{
        command           = "$FilePath $($psi.Arguments)"
        exit_code         = $proc.ExitCode
        wall_seconds      = [math]::Round($sw.Elapsed.TotalSeconds, 3)
        idle_vram_mib     = [math]::Round($idleGpu.used_mib, 1)
        peak_vram_mib     = [math]::Round($peakVram, 1)
        delta_vram_mib    = [math]::Round([math]::Max(0.0, $peakVram - $idleGpu.used_mib), 1)
        peak_proc_ram_mib = [math]::Round($peakRamMib, 1)
        peak_gpu_temp_c   = [math]::Round($peakTemp, 1)
        peak_gpu_util_pct = [math]::Round($peakUtil, 1)
        stdout            = $stdout
        stderr            = $stderr
    }
}

function Invoke-LlamaBenchCase {
    param(
        [string]$BenchExe,
        [string]$Label,
        [string[]]$ExtraArgs,
        [int]$Reps
    )
    Write-Host "  [llama-bench] $Label ..."
    $argsList = @("-m", $MainModel, "-r", "$Reps", "-o", "json") + $ExtraArgs
    $res = Invoke-MonitoredProcess -FilePath $BenchExe -ArgumentList $argsList -TimeoutSeconds 600
    if ($res.exit_code -ne 0) {
        throw "llama-bench failed ($Label, exit $($res.exit_code)): $($res.stderr)"
    }
    $parsed = $res.stdout | ConvertFrom-Json
    $rows = @()
    foreach ($item in $parsed) {
        $rows += [ordered]@{
            n_prompt  = $item.n_prompt
            n_gen     = $item.n_gen
            n_depth   = $item.n_depth
            type_k    = $item.type_k
            type_v    = $item.type_v
            avg_ts    = [math]::Round([double]$item.avg_ts, 2)
            stddev_ts = [math]::Round([double]$item.stddev_ts, 2)
        }
    }
    return [ordered]@{
        label             = $Label
        command           = $res.command
        wall_seconds      = $res.wall_seconds
        idle_vram_mib     = $res.idle_vram_mib
        peak_vram_mib     = $res.peak_vram_mib
        delta_vram_mib    = $res.delta_vram_mib
        peak_proc_ram_mib = $res.peak_proc_ram_mib
        results           = $rows
    }
}

function Invoke-LlamaSuite {
    $benchExe = Join-Path $LlamaBinDir "llama-bench.exe"
    if (-not (Test-Path $benchExe)) {
        $dlScript = Join-Path $PSScriptRoot "download-llama-cpp.ps1"
        Write-Host "llama-cpp-cuda not found at $LlamaBinDir; running $dlScript ..."
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $dlScript -OutDir $LlamaBinDir
        if ($LASTEXITCODE -ne 0) { throw "download-llama-cpp.ps1 failed" }
    }

    $cliExe = Join-Path $LlamaBinDir "llama-cli.exe"
    $mtmdExe = Join-Path $LlamaBinDir "llama-mtmd-cli.exe"
    $serverExe = Join-Path $LlamaBinDir "llama-server.exe"

    Write-Host "=== Running llama-cpp-cuda Benchmark Suite ==="
    $suites = [ordered]@{}
    $suites.core_default = Invoke-LlamaBenchCase -BenchExe $benchExe -Label "Core Default (-ngl -1, f16 KV, mmap)" -ExtraArgs @("-p", "512,2048", "-n", "128,256", "-ctk", "f16", "-ctv", "f16", "-lm", "mmap") -Reps $Repetitions
    $suites.core_ple_cpu = Invoke-LlamaBenchCase -BenchExe $benchExe -Label "Core PLE-on-CPU (-ot per_layer_token_embd.weight=CPU)" -ExtraArgs @("-p", "512,2048", "-n", "128,256", "-ctk", "f16", "-ctv", "f16", "-lm", "mmap", "-ot", "per_layer_token_embd\.weight=CPU") -Reps $Repetitions

    if (-not $Quick) {
        $suites.context_scaling = Invoke-LlamaBenchCase -BenchExe $benchExe -Label "Context Scaling d=0,512,2048,4096" -ExtraArgs @("-p", "512", "-n", "128", "-d", "0,512,2048,4096", "-ctk", "f16", "-ctv", "f16", "-ot", "per_layer_token_embd\.weight=CPU") -Reps $Repetitions
        $suites.kv_q8_0 = Invoke-LlamaBenchCase -BenchExe $benchExe -Label "KV Quantization q8_0 (d=0,4096)" -ExtraArgs @("-p", "512", "-n", "128", "-d", "0,4096", "-ctk", "q8_0", "-ctv", "q8_0", "-ot", "per_layer_token_embd\.weight=CPU") -Reps $Repetitions
        $suites.load_mmap = Invoke-LlamaBenchCase -BenchExe $benchExe -Label "Load Mode mmap" -ExtraArgs @("-p", "512", "-n", "128", "-lm", "mmap", "-ot", "per_layer_token_embd\.weight=CPU") -Reps 2
        $suites.load_no_mmap = Invoke-LlamaBenchCase -BenchExe $benchExe -Label "Load Mode none (--no-mmap)" -ExtraArgs @("-p", "512", "-n", "128", "-lm", "none", "-ot", "per_layer_token_embd\.weight=CPU") -Reps 2
    }

    # Vision & Audio Multimodal
    $visionSummary = $null
    $audioSummary = $null
    if (-not [string]::IsNullOrWhiteSpace($MmprojModel) -and (Test-Path $MmprojModel)) {
        $visImg = Join-Path $fixturesDir $promptsDoc.multimodal.vision.fixture
        $visPrompt = $promptsDoc.multimodal.vision.prompt
        Write-Host "  [llama-multimodal] Vision ($visImg) ..."
        $mtmdVis = Invoke-MonitoredProcess -FilePath $mtmdExe -ArgumentList @("-m", $MainModel, "--mmproj", $MmprojModel, "--image", $visImg, "--jinja", "--perf", "-p", $visPrompt, "-n", "32", "--temp", "0", "-s", "42", "-c", "2048") -TimeoutSeconds 180
        $visEncMs = 0
        $combinedVis = "$($mtmdVis.stdout)`n$($mtmdVis.stderr)"
        if ($combinedVis -match "mtmd batch encoding done in\s+(\d+)\s*ms") {
            $visEncMs = [int]$Matches[1]
        }
        $cliVis = Invoke-MonitoredProcess -FilePath $cliExe -ArgumentList @("-m", $MainModel, "--mmproj", $MmprojModel, "--image", $visImg, "-st", "--reasoning", "off", "-p", $visPrompt, "-n", "128", "--temp", "0", "-s", "42", "-c", "2048") -TimeoutSeconds 180
        $visTg = 0.0
        $combinedCliVis = "$($cliVis.stdout)`n$($cliVis.stderr)"
        if ($combinedCliVis -match "\[\s*Prompt:\s*([\d.]+)\s*t/s\s*\|\s*Generation:\s*([\d.]+)\s*t/s\s*\]") {
            $visTg = [double]$Matches[2]
        }
        $visionSummary = [ordered]@{
            encode_ms        = $visEncMs
            decode_tok_per_s = $visTg
            peak_vram_mib    = [math]::Max($mtmdVis.peak_vram_mib, $cliVis.peak_vram_mib)
        }

        $audWav = Join-Path $fixturesDir $promptsDoc.multimodal.audio.fixture
        $audPrompt = $promptsDoc.multimodal.audio.prompt
        Write-Host "  [llama-multimodal] Audio ($audWav) ..."
        $mtmdAud = Invoke-MonitoredProcess -FilePath $mtmdExe -ArgumentList @("-m", $MainModel, "--mmproj", $MmprojModel, "--audio", $audWav, "--jinja", "--perf", "-p", $audPrompt, "-n", "32", "--temp", "0", "-s", "42", "-c", "2048") -TimeoutSeconds 180
        $audEncMs = 0
        $combinedAud = "$($mtmdAud.stdout)`n$($mtmdAud.stderr)"
        if ($combinedAud -match "mtmd batch encoding done in\s+(\d+)\s*ms") {
            $audEncMs = [int]$Matches[1]
        }
        $cliAud = Invoke-MonitoredProcess -FilePath $cliExe -ArgumentList @("-m", $MainModel, "--mmproj", $MmprojModel, "--audio", $audWav, "-st", "--reasoning", "off", "-p", $audPrompt, "-n", "128", "--temp", "0", "-s", "42", "-c", "2048") -TimeoutSeconds 180
        $audTg = 0.0
        $combinedCliAud = "$($cliAud.stdout)`n$($cliAud.stderr)"
        if ($combinedCliAud -match "\[\s*Prompt:\s*([\d.]+)\s*t/s\s*\|\s*Generation:\s*([\d.]+)\s*t/s\s*\]") {
            $audTg = [double]$Matches[2]
        }
        $audioSummary = [ordered]@{
            encode_ms        = $audEncMs
            decode_tok_per_s = $audTg
            peak_vram_mib    = [math]::Max($mtmdAud.peak_vram_mib, $cliAud.peak_vram_mib)
        }
    }

    # MTP Speculative Assistant via llama-server JSON timings
    $mtpSummary = $null
    if (-not [string]::IsNullOrWhiteSpace($MtpModel) -and (Test-Path $MtpModel)) {
        Write-Host "  [llama-mtp] Speculative assistant (draft-mtp, n-max=4) ..."
        $port = 18445
        $psi = New-Object System.Diagnostics.ProcessStartInfo
        $psi.FileName = $serverExe
        $srvArgs = @("-m", $MainModel, "-md", $MtpModel, "--spec-type", "draft-mtp", "--spec-draft-n-max", "4", "--host", "127.0.0.1", "--port", "$port", "-c", "4096", "-np", "1")
        $psi.Arguments = ($srvArgs | ForEach-Object { Format-CommandArg $_ }) -join " "
        $psi.UseShellExecute = $false
        $psi.RedirectStandardOutput = $true
        $psi.RedirectStandardError = $true
        $psi.CreateNoWindow = $true
        $srv = [System.Diagnostics.Process]::Start($psi)
        try {
            $ready = $false
            for ($i = 0; $i -lt 120; $i++) {
                if ($srv.HasExited) { throw "llama-server exited early" }
                try {
                    $h = Invoke-RestMethod -Uri "http://127.0.0.1:$port/health" -TimeoutSec 2
                    $ready = $true
                    break
                } catch {}
                Start-Sleep -Milliseconds 500
            }
            if (-not $ready) { throw "Timed out waiting for llama-server MTP health" }

            $codingPrompt = ($promptsDoc.prompts | Where-Object { $_.id -eq "coding" } | Select-Object -First 1)
            $body = @{
                messages             = @(@{ role = "user"; content = $codingPrompt.prompt })
                max_tokens           = $codingPrompt.max_tokens
                temperature          = 0.0
                seed                 = 42
                chat_template_kwargs = @{ enable_thinking = $false }
                stream               = $false
            } | ConvertTo-Json -Depth 5
            $resp = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$port/v1/chat/completions" -ContentType "application/json" -Body $body -TimeoutSec 180
            $gpuSnap = Get-GpuSnapshot
            $t = $resp.timings
            $accRate = 0.0
            if ($t.draft_n -gt 0) { $accRate = [double]$t.draft_n_accepted / [double]$t.draft_n }
            $mtpSummary = [ordered]@{
                decode_tok_per_s = [math]::Round([double]$t.predicted_per_second, 2)
                draft_n          = $t.draft_n
                draft_accepted   = $t.draft_n_accepted
                acceptance_rate  = [math]::Round($accRate, 4)
                peak_vram_mib    = [math]::Round($gpuSnap.used_mib, 1)
            }
        } finally {
            if (-not $srv.HasExited) {
                try { $srv.Kill() } catch {}
            }
        }
    }

    $coreDefRows = $suites.core_default.results
    $coreFitRows = $suites.core_ple_cpu.results
    $pp512Def = ($coreDefRows | Where-Object { $_.n_prompt -eq 512 } | Select-Object -First 1).avg_ts
    $pp2048Def = ($coreDefRows | Where-Object { $_.n_prompt -eq 2048 } | Select-Object -First 1).avg_ts
    $tg128Def = ($coreDefRows | Where-Object { $_.n_gen -eq 128 } | Select-Object -First 1).avg_ts
    $tg256Def = ($coreDefRows | Where-Object { $_.n_gen -eq 256 } | Select-Object -First 1).avg_ts

    $pp512Fit = ($coreFitRows | Where-Object { $_.n_prompt -eq 512 } | Select-Object -First 1).avg_ts
    $pp2048Fit = ($coreFitRows | Where-Object { $_.n_prompt -eq 2048 } | Select-Object -First 1).avg_ts
    $tg128Fit = ($coreFitRows | Where-Object { $_.n_gen -eq 128 } | Select-Object -First 1).avg_ts
    $tg256Fit = ($coreFitRows | Where-Object { $_.n_gen -eq 256 } | Select-Object -First 1).avg_ts

    return [ordered]@{
        engine       = "llama-cpp-cuda"
        summary      = [ordered]@{
            pp512_default_tok_per_s  = $pp512Def
            pp2048_default_tok_per_s = $pp2048Def
            tg128_default_tok_per_s  = $tg128Def
            tg256_default_tok_per_s  = $tg256Def
            pp512_ple_cpu_tok_per_s  = $pp512Fit
            pp2048_ple_cpu_tok_per_s = $pp2048Fit
            tg128_ple_cpu_tok_per_s  = $tg128Fit
            tg256_ple_cpu_tok_per_s  = $tg256Fit
            tg_mtp_tok_per_s         = if ($null -ne $mtpSummary) { $mtpSummary.decode_tok_per_s } else { 0.0 }
            mtp_acceptance_rate      = if ($null -ne $mtpSummary) { $mtpSummary.acceptance_rate } else { 0.0 }
            vision_encode_ms         = if ($null -ne $visionSummary) { $visionSummary.encode_ms } else { 0 }
            vision_decode_tok_per_s  = if ($null -ne $visionSummary) { $visionSummary.decode_tok_per_s } else { 0.0 }
            audio_encode_ms          = if ($null -ne $audioSummary) { $audioSummary.encode_ms } else { 0 }
            audio_decode_tok_per_s   = if ($null -ne $audioSummary) { $audioSummary.decode_tok_per_s } else { 0.0 }
            peak_vram_default_mib    = $suites.core_default.peak_vram_mib
            peak_vram_ple_cpu_mib    = $suites.core_ple_cpu.peak_vram_mib
        }
        llama_bench  = $suites
        multimodal   = [ordered]@{ vision = $visionSummary; audio = $audioSummary }
        mtp          = $mtpSummary
    }
}

function Resolve-SonicBinaryDir {
    if (-not [string]::IsNullOrWhiteSpace($SonicBinDir) -and (Test-Path (Join-Path $SonicBinDir "sonic-bench.exe"))) {
        return $SonicBinDir
    }
    $candidates = @(
        (Join-Path $worktreeRoot "build"),
        (Join-Path $worktreeRoot "build\Release"),
        (Join-Path $sharedRoot "build"),
        (Join-Path $sharedRoot "build\Release"),
        (Join-Path $sharedRoot ".worktrees\cuda-engine\build"),
        (Join-Path $sharedRoot ".worktrees\cuda-engine\build\Release")
    )
    foreach ($dir in $candidates) {
        if (Test-Path (Join-Path $dir "sonic-bench.exe")) {
            return $dir
        }
    }
    return ""
}

function Invoke-SonicSuite {
    $resolvedDir = Resolve-SonicBinaryDir
    if ([string]::IsNullOrWhiteSpace($resolvedDir)) {
        throw "sonic-bench.exe not found. Build the CUDA engine first via scripts\build-engine.ps1 or pass -SonicBinDir."
    }
    $sonicBench = Join-Path $resolvedDir "sonic-bench.exe"
    $sonicCli = Join-Path $resolvedDir "sonic-cli.exe"

    Write-Host "=== Running Sonic CUDA Engine Benchmark Suite ($sonicBench) ==="
    $helpRes = Invoke-MonitoredProcess -FilePath $sonicBench -ArgumentList @("--help") -TimeoutSeconds 30
    $helpText = "$($helpRes.stdout)`n$($helpRes.stderr)"

    $benchArgs = @()
    if ($helpText -match "--model\b") {
        $benchArgs += @("--model", $MainModel)
    } elseif ($helpText -match "\s-m\b") {
        $benchArgs += @("-m", $MainModel)
    } else {
        $benchArgs += @($MainModel)
    }

    if (-not [string]::IsNullOrWhiteSpace($MmprojModel) -and (Test-Path $MmprojModel) -and ($helpText -match "--mmproj\b")) {
        $benchArgs += @("--mmproj", $MmprojModel)
        $visImg = Join-Path $fixturesDir $promptsDoc.multimodal.vision.fixture
        $audWav = Join-Path $fixturesDir $promptsDoc.multimodal.audio.fixture
        if ($helpText -match "--image\b") { $benchArgs += @("--image", $visImg) }
        if ($helpText -match "--audio\b") { $benchArgs += @("--audio", $audWav) }
    }
    if (-not [string]::IsNullOrWhiteSpace($MtpModel) -and (Test-Path $MtpModel) -and ($helpText -match "--mtp\b")) {
        $benchArgs += @("--mtp", $MtpModel)
    }
    $jsonOutTmp = Join-Path $benchOutDir "sonic_bench_raw.json"
    if ($helpText -match "--json-out\b") {
        $benchArgs += @("--json-out", $jsonOutTmp)
    } elseif ($helpText -match "--json\b") {
        $benchArgs += @("--json")
    } elseif ($helpText -match "--output\b") {
        $benchArgs += @("--output", "json")
    }

    $res = Invoke-MonitoredProcess -FilePath $sonicBench -ArgumentList $benchArgs -TimeoutSeconds 600
    if ($res.exit_code -ne 0) {
        throw "sonic-bench.exe failed (exit $($res.exit_code)): $($res.stderr)`n$($res.stdout)"
    }

    $sonicParsed = $null
    if (Test-Path $jsonOutTmp) {
        try { $sonicParsed = Get-Content -Raw -Path $jsonOutTmp | ConvertFrom-Json } catch {}
    }
    if ($null -eq $sonicParsed) {
        $trimmed = $res.stdout.Trim()
        $firstBrace = $trimmed.IndexOf("{")
        $lastBrace = $trimmed.LastIndexOf("}")
        if ($firstBrace -ge 0 -and $lastBrace -gt $firstBrace) {
            $jsonCandidate = $trimmed.Substring($firstBrace, $lastBrace - $firstBrace + 1)
            try { $sonicParsed = $jsonCandidate | ConvertFrom-Json } catch {}
        }
    }

    # Extract key metrics from JSON or stdout patterns
    $pp512 = 0.0; $pp2048 = 0.0; $tg128 = 0.0; $tg256 = 0.0; $tgMtp = 0.0; $mtpAcc = 0.0; $visMs = 0.0; $audMs = 0.0
    if ($null -ne $sonicParsed) {
        if ($null -ne $sonicParsed.pp512_tok_per_s) { $pp512 = [double]$sonicParsed.pp512_tok_per_s }
        elseif ($null -ne $sonicParsed.pp512) { $pp512 = [double]$sonicParsed.pp512 }
        if ($null -ne $sonicParsed.pp2048_tok_per_s) { $pp2048 = [double]$sonicParsed.pp2048_tok_per_s }
        elseif ($null -ne $sonicParsed.pp2048) { $pp2048 = [double]$sonicParsed.pp2048 }
        if ($null -ne $sonicParsed.tg128_tok_per_s) { $tg128 = [double]$sonicParsed.tg128_tok_per_s }
        elseif ($null -ne $sonicParsed.tg128) { $tg128 = [double]$sonicParsed.tg128 }
        if ($null -ne $sonicParsed.tg256_tok_per_s) { $tg256 = [double]$sonicParsed.tg256_tok_per_s }
        elseif ($null -ne $sonicParsed.tg256) { $tg256 = [double]$sonicParsed.tg256 }
        if ($null -ne $sonicParsed.mtp_tok_per_s) { $tgMtp = [double]$sonicParsed.mtp_tok_per_s }
        elseif ($null -ne $sonicParsed.tg128_mtp) { $tgMtp = [double]$sonicParsed.tg128_mtp }
        if ($null -ne $sonicParsed.mtp_acceptance_rate) { $mtpAcc = [double]$sonicParsed.mtp_acceptance_rate }
        if ($null -ne $sonicParsed.vision_encode_ms) { $visMs = [double]$sonicParsed.vision_encode_ms }
        if ($null -ne $sonicParsed.audio_encode_ms) { $audMs = [double]$sonicParsed.audio_encode_ms }
    }
    $combinedOut = "$($res.stdout)`n$($res.stderr)"
    if ($pp512 -eq 0.0 -and $combinedOut -match "pp512[^\d]*([\d.]+)\s*(tok/s|t/s)") { $pp512 = [double]$Matches[1] }
    if ($pp2048 -eq 0.0 -and $combinedOut -match "pp2048[^\d]*([\d.]+)\s*(tok/s|t/s)") { $pp2048 = [double]$Matches[1] }
    if ($tg128 -eq 0.0 -and $combinedOut -match "tg128[^\d]*([\d.]+)\s*(tok/s|t/s)") { $tg128 = [double]$Matches[1] }
    if ($tgMtp -eq 0.0 -and $combinedOut -match "(?i)mtp[^\d]*([\d.]+)\s*(tok/s|t/s)") { $tgMtp = [double]$Matches[1] }

    # Optional greedy prompt verification with sonic-cli if present
    $cliOutputs = @()
    if (Test-Path $sonicCli) {
        $cliHelp = Invoke-MonitoredProcess -FilePath $sonicCli -ArgumentList @("--help") -TimeoutSeconds 15
        $cliHelpTxt = "$($cliHelp.stdout)`n$($cliHelp.stderr)"
        foreach ($p in $promptsDoc.prompts) {
            $cArgs = @()
            if ($cliHelpTxt -match "--model\b") { $cArgs += @("--model", $MainModel) } else { $cArgs += @("-m", $MainModel) }
            if ($cliHelpTxt -match "--prompt\b") { $cArgs += @("--prompt", $p.prompt) } else { $cArgs += @("-p", $p.prompt) }
            if ($cliHelpTxt -match "--max-tokens\b") { $cArgs += @("--max-tokens", "$($p.max_tokens)") } elseif ($cliHelpTxt -match "\s-n\b") { $cArgs += @("-n", "$($p.max_tokens)") }
            if ($cliHelpTxt -match "--temp\b") { $cArgs += @("--temp", "0") }
            $cRes = Invoke-MonitoredProcess -FilePath $sonicCli -ArgumentList $cArgs -TimeoutSeconds 180
            $cliOutputs += [ordered]@{
                id        = $p.id
                exit_code = $cRes.exit_code
                output    = $cRes.stdout.Trim()
            }
        }
    }

    return [ordered]@{
        engine            = "sonic-cuda"
        binary            = $sonicBench
        command           = $res.command
        peak_vram_mib     = $res.peak_vram_mib
        delta_vram_mib    = $res.delta_vram_mib
        peak_proc_ram_mib = $res.peak_proc_ram_mib
        summary           = [ordered]@{
            pp512_tok_per_s     = [math]::Round($pp512, 2)
            pp2048_tok_per_s    = [math]::Round($pp2048, 2)
            tg128_tok_per_s     = [math]::Round($tg128, 2)
            tg256_tok_per_s     = [math]::Round($tg256, 2)
            tg_mtp_tok_per_s    = [math]::Round($tgMtp, 2)
            mtp_acceptance_rate = [math]::Round($mtpAcc, 4)
            vision_encode_ms    = [math]::Round($visMs, 2)
            audio_encode_ms     = [math]::Round($audMs, 2)
            peak_vram_mib       = $res.peak_vram_mib
        }
        parsed_json       = $sonicParsed
        raw_stdout        = $res.stdout
        greedy_cli        = $cliOutputs
    }
}

function Load-CachedLlamaSummary {
    $cachedPath = Join-Path $benchOutDir "baseline_llama_results.json"
    if (-not (Test-Path $cachedPath)) { return $null }
    $raw = Get-Content -Raw -Path $cachedPath | ConvertFrom-Json
    $defRows = $raw.llama_bench.core_default_ngl_all.results
    $fitRows = $raw.llama_bench.core_ple_cpu_fit.results
    $codingMtp = ($raw.mtp_speculative.per_prompt | Where-Object { $_.id -eq "coding" } | Select-Object -First 1)
    return [ordered]@{
        engine   = "llama-cpp-cuda (cached baseline)"
        summary  = [ordered]@{
            pp512_default_tok_per_s  = ($defRows | Where-Object { $_.n_prompt -eq 512 } | Select-Object -First 1).avg_ts
            pp2048_default_tok_per_s = ($defRows | Where-Object { $_.n_prompt -eq 2048 } | Select-Object -First 1).avg_ts
            tg128_default_tok_per_s  = ($defRows | Where-Object { $_.n_gen -eq 128 } | Select-Object -First 1).avg_ts
            tg256_default_tok_per_s  = ($defRows | Where-Object { $_.n_gen -eq 256 } | Select-Object -First 1).avg_ts
            pp512_ple_cpu_tok_per_s  = ($fitRows | Where-Object { $_.n_prompt -eq 512 } | Select-Object -First 1).avg_ts
            pp2048_ple_cpu_tok_per_s = ($fitRows | Where-Object { $_.n_prompt -eq 2048 } | Select-Object -First 1).avg_ts
            tg128_ple_cpu_tok_per_s  = ($fitRows | Where-Object { $_.n_gen -eq 128 } | Select-Object -First 1).avg_ts
            tg256_ple_cpu_tok_per_s  = ($fitRows | Where-Object { $_.n_gen -eq 256 } | Select-Object -First 1).avg_ts
            tg_mtp_tok_per_s         = if ($null -ne $codingMtp) { $codingMtp.mtp_n4_decode_tok_per_s } else { 0.0 }
            mtp_acceptance_rate      = $raw.mtp_speculative.overall_acceptance_rate
            vision_encode_ms         = $raw.multimodal.vision.encode_ms
            vision_decode_tok_per_s  = $raw.multimodal.vision.decode_tok_per_s
            audio_encode_ms          = $raw.multimodal.audio.encode_ms
            audio_decode_tok_per_s   = $raw.multimodal.audio.decode_tok_per_s
            peak_vram_default_mib    = $raw.llama_bench.core_default_ngl_all.peak_vram_mib
            peak_vram_ple_cpu_mib    = $raw.llama_bench.core_ple_cpu_fit.peak_vram_mib
        }
    }
}

$llamaRes = $null
$sonicRes = $null

if ($Target -eq "llama" -or $Target -eq "both") {
    if ($ReuseLlamaBaseline) {
        $llamaRes = Load-CachedLlamaSummary
    }
    if ($null -eq $llamaRes) {
        $llamaRes = Invoke-LlamaSuite
    }
} elseif ($Target -eq "sonic" -and $ReuseLlamaBaseline) {
    $llamaRes = Load-CachedLlamaSummary
}

if ($Target -eq "sonic" -or $Target -eq "both") {
    $sonicRes = Invoke-SonicSuite
}

function Format-Speedup {
    param([double]$SonicVal, [double]$LlamaVal, [switch]$LowerIsBetter)
    if ($SonicVal -le 0 -or $LlamaVal -le 0) { return "N/A" }
    $ratio = if ($LowerIsBetter) { $LlamaVal / $SonicVal } else { $SonicVal / $LlamaVal }
    return ("{0:N2}x" -f $ratio)
}

$gpuInfo = Get-GpuSnapshot
$timestampUtc = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")

$reportObj = [ordered]@{
    generated_at_utc = $timestampUtc
    target           = $Target
    model_dir        = $ModelDir
    main_model       = (Split-Path -Leaf $MainModel)
    gpu              = $gpuInfo.name
    llama            = $llamaRes
    sonic            = $sonicRes
}

$reportObj | ConvertTo-Json -Depth 10 | Set-Content -Encoding UTF8 -Path $OutJson

$mdLines = New-Object System.Collections.Generic.List[string]
$mdLines.Add("# Sonic vs llama-cpp-cuda Benchmark Comparison")
$mdLines.Add("")
$mdLines.Add("- **Generated (UTC)**: $timestampUtc")
$mdLines.Add("- **GPU**: $($gpuInfo.name) ($($gpuInfo.total_mib) MiB)")
$mdLines.Add("- **Model**: ``$(Split-Path -Leaf $MainModel)``")
$mdLines.Add("")
$mdLines.Add("| Metric | llama-cpp-cuda (default) | llama-cpp-cuda (PLE-CPU) | Sonic CUDA | Speedup vs PLE-CPU |")
$mdLines.Add("|---|---:|---:|---:|---:|")

$lDefPp512  = if ($null -ne $llamaRes) { $llamaRes.summary.pp512_default_tok_per_s } else { 0 }
$lFitPp512  = if ($null -ne $llamaRes) { $llamaRes.summary.pp512_ple_cpu_tok_per_s } else { 0 }
$sPp512     = if ($null -ne $sonicRes) { $sonicRes.summary.pp512_tok_per_s } else { 0 }

$lDefPp2048 = if ($null -ne $llamaRes) { $llamaRes.summary.pp2048_default_tok_per_s } else { 0 }
$lFitPp2048 = if ($null -ne $llamaRes) { $llamaRes.summary.pp2048_ple_cpu_tok_per_s } else { 0 }
$sPp2048    = if ($null -ne $sonicRes) { $sonicRes.summary.pp2048_tok_per_s } else { 0 }

$lDefTg128  = if ($null -ne $llamaRes) { $llamaRes.summary.tg128_default_tok_per_s } else { 0 }
$lFitTg128  = if ($null -ne $llamaRes) { $llamaRes.summary.tg128_ple_cpu_tok_per_s } else { 0 }
$sTg128     = if ($null -ne $sonicRes) { $sonicRes.summary.tg128_tok_per_s } else { 0 }

$lDefTg256  = if ($null -ne $llamaRes) { $llamaRes.summary.tg256_default_tok_per_s } else { 0 }
$lFitTg256  = if ($null -ne $llamaRes) { $llamaRes.summary.tg256_ple_cpu_tok_per_s } else { 0 }
$sTg256     = if ($null -ne $sonicRes) { $sonicRes.summary.tg256_tok_per_s } else { 0 }

$lMtp       = if ($null -ne $llamaRes) { $llamaRes.summary.tg_mtp_tok_per_s } else { 0 }
$sMtp       = if ($null -ne $sonicRes) { $sonicRes.summary.tg_mtp_tok_per_s } else { 0 }

$lVisMs     = if ($null -ne $llamaRes) { $llamaRes.summary.vision_encode_ms } else { 0 }
$sVisMs     = if ($null -ne $sonicRes) { $sonicRes.summary.vision_encode_ms } else { 0 }

$lAudMs     = if ($null -ne $llamaRes) { $llamaRes.summary.audio_encode_ms } else { 0 }
$sAudMs     = if ($null -ne $sonicRes) { $sonicRes.summary.audio_encode_ms } else { 0 }

$lDefVram   = if ($null -ne $llamaRes) { $llamaRes.summary.peak_vram_default_mib } else { 0 }
$lFitVram   = if ($null -ne $llamaRes) { $llamaRes.summary.peak_vram_ple_cpu_mib } else { 0 }
$sVram      = if ($null -ne $sonicRes) { $sonicRes.summary.peak_vram_mib } else { 0 }

$mdLines.Add("| Prefill ``pp512`` (tok/s) | $lDefPp512 | $lFitPp512 | $sPp512 | $(Format-Speedup $sPp512 $lFitPp512) |")
$mdLines.Add("| Prefill ``pp2048`` (tok/s) | $lDefPp2048 | $lFitPp2048 | $sPp2048 | $(Format-Speedup $sPp2048 $lFitPp2048) |")
$mdLines.Add("| Decode ``tg128`` (tok/s) | $lDefTg128 | $lFitTg128 | $sTg128 | $(Format-Speedup $sTg128 $lFitTg128) |")
$mdLines.Add("| Decode ``tg256`` (tok/s) | $lDefTg256 | $lFitTg256 | $sTg256 | $(Format-Speedup $sTg256 $lFitTg256) |")
$mdLines.Add("| Decode + MTP (tok/s) | $lMtp | $lMtp | $sMtp | $(Format-Speedup $sMtp $lMtp) |")
$mdLines.Add("| Vision Encode (ms) | $lVisMs | $lVisMs | $sVisMs | $(Format-Speedup $sVisMs $lVisMs -LowerIsBetter) |")
$mdLines.Add("| Audio Encode (ms) | $lAudMs | $lAudMs | $sAudMs | $(Format-Speedup $sAudMs $lAudMs -LowerIsBetter) |")
$mdLines.Add("| Peak System VRAM (MiB) | $lDefVram | $lFitVram | $sVram | - |")

$mdText = $mdLines -join "`r`n"
$mdText | Set-Content -Encoding UTF8 -Path $OutMarkdown

Write-Host ""
Write-Host $mdText
Write-Host ""
Write-Host "Saved JSON results to: $OutJson"
Write-Host "Saved Markdown report: $OutMarkdown"
