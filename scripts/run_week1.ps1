<#
.SYNOPSIS
Run Week 1 infrastructure checks using the project virtual environment.
.DESCRIPTION
Run after installing the project with its dev extra. Uses native CPU/CUDA,
downloads only with -Download, and preserves JSON/CSV/PNG evidence in runs/.
No full training, research checkpoint, or test-set model evaluation is performed.
Inspect data_checks/train_preview.png and validation_preview.png afterward.
Record the review with: python -m eiaoar.report RUN_DIRECTORY --previews-reviewed
.PARAMETER Download
Allow acquisition of missing official CIFAR-10 data.
.PARAMETER SkipCuda
Run CPU checks only. The Week 1 result remains incomplete, exit code 2.
.PARAMETER Config
YAML experiment preset. Defaults to configs/week1.yaml in this repository.
.PARAMETER OutputDir
Optional new evidence directory. Existing directories are rejected.
.EXAMPLE
.\scripts\run_week1.ps1 -Download
#>
[CmdletBinding()]
param(
    [switch]$Download,
    [switch]$SkipCuda,
    [string]$Config,
    [string]$OutputDir
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$projectPython = Join-Path $repoRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) {
    throw 'Project virtual environment missing. Create .venv with Python 3.12 and install .[dev].'
}
if (-not $Config) { $Config = Join-Path $repoRoot 'configs\week1.yaml' }
$Config = (Resolve-Path -LiteralPath $Config).Path

# Validation precedes evidence directory creation, downloading, or GPU access.
& $projectPython -m eiaoar validate-config --config $Config
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (-not $OutputDir) {
    $stamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ')
    $suffix = [guid]::NewGuid().ToString('N').Substring(0, 8)
    $OutputDir = Join-Path $repoRoot "runs\week1-$stamp-$suffix"
}
if (Test-Path -LiteralPath $OutputDir) { throw "Use a new output directory: $OutputDir" }
$null = New-Item -ItemType Directory -Path $OutputDir
$OutputDir = (Resolve-Path -LiteralPath $OutputDir).Path
$stages = [System.Collections.Generic.List[object]]::new()

function Invoke-Stage {
    param([string]$Name, [string[]]$Arguments)
    Write-Host "Running $Name"
    $timer = [System.Diagnostics.Stopwatch]::StartNew()
    $stageStatus = 'failed'
    $exitCode = -1
    try {
        & $projectPython @Arguments
        $exitCode = $LASTEXITCODE
        if ($exitCode -ne 0) { throw "$Name exited with code $exitCode" }
        $stageStatus = 'passed'
    }
    finally {
        $timer.Stop()
        $stages.Add([ordered]@{name=$Name; status=$stageStatus; exit_code=$exitCode; seconds=$timer.Elapsed.TotalSeconds})
        ConvertTo-Json -InputObject @($stages.ToArray()) -Depth 8 | Set-Content -LiteralPath (Join-Path $OutputDir 'stages.json') -Encoding utf8
    }
}

function Invoke-Diagnostic {
    param([string]$Name, [string]$Command, [string[]]$Extra = @())
    $arguments = @('-m', 'eiaoar', $Command, '--config', $Config, '--output-dir', (Join-Path $OutputDir $Name)) + $Extra
    Invoke-Stage -Name $Name -Arguments $arguments
}

$failed = $false
Push-Location $repoRoot
try {
    Invoke-Diagnostic -Name config -Command validate-config
    Invoke-Stage -Name unit_tests -Arguments @('-m', 'pytest', '-q', 'tests', '-m', 'not integration and not cuda', '--experiment-config', $Config, "--junitxml=$OutputDir\unit_tests.xml")
    Invoke-Diagnostic -Name environment -Command environment
    Invoke-Diagnostic -Name synthetic_cpu -Command smoke -Extra @('--device', 'cpu', '--source', 'synthetic')
    if (-not $SkipCuda) {
        Invoke-Diagnostic -Name synthetic_cuda -Command smoke -Extra @('--device', 'cuda', '--source', 'synthetic')
    }
    $downloadArguments = @()
    if ($Download) { $downloadArguments += '--download' }
    Invoke-Diagnostic -Name prepare_data -Command prepare-data -Extra $downloadArguments
    Invoke-Diagnostic -Name data_checks -Command check-data -Extra @('--preview')
    Invoke-Stage -Name integration_tests -Arguments @('-m', 'pytest', '-q', 'tests', '-m', 'integration', '--experiment-config', $Config, "--junitxml=$OutputDir\integration_tests.xml")
    Invoke-Diagnostic -Name real_cpu -Command smoke -Extra @('--device', 'cpu', '--source', 'train')
    if (-not $SkipCuda) {
        Invoke-Diagnostic -Name real_cuda -Command smoke -Extra @('--device', 'cuda', '--source', 'train')
        Invoke-Stage -Name cuda_tests -Arguments @('-m', 'pytest', '-q', 'tests', '-m', 'cuda', '--experiment-config', $Config, "--junitxml=$OutputDir\cuda_tests.xml")
    }
    $repeatArguments = @()
    if (-not $SkipCuda) { $repeatArguments += '--include-cuda' }
    Invoke-Diagnostic -Name reproducibility -Command check-reproducibility -Extra $repeatArguments
    Invoke-Diagnostic -Name benchmark_cpu -Command benchmark -Extra @('--device', 'cpu', '--batch-sizes', '32', '--workers', '0')
    if (-not $SkipCuda) {
        Invoke-Diagnostic -Name benchmark_cuda -Command benchmark -Extra @('--device', 'cuda', '--batch-sizes', '32', '64', '128', '--workers', '0', '2')
    }
}
catch {
    $failed = $true
    $_ | Out-String | Set-Content -LiteralPath (Join-Path $OutputDir 'runner_error.txt') -Encoding utf8
    Write-Warning $_
}
finally {
    & $projectPython -m eiaoar.report $OutputDir
    $reportExit = $LASTEXITCODE
    Pop-Location
}
Write-Host "Week 1 evidence: $OutputDir"
if ($failed -or $reportExit -eq 1) { exit 1 }
if ($SkipCuda) { exit 2 }
# A successful automated run still needs visual review of its previews.
exit 0
