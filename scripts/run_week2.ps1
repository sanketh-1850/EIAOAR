<#
.SYNOPSIS
Verify Week 2 attacks and train a clean development baseline.
.DESCRIPTION
Uses the existing .venv and verified local CIFAR-10. No implicit downloads or
official-test model evaluation. Defaults: 20 epochs, batch 128, two workers.
After inspecting the six attack previews, record review using:
.venv\Scripts\python.exe -m eiaoar.week2_report RUN_DIRECTORY --previews-reviewed
Exit 0 means complete; 1 means failed; 2 means partial or review pending.
.PARAMETER ChecksOnly
Run tests and disposable diagnostics without the baseline.
.PARAMETER SkipCuda
Run CPU diagnostics only; do not launch full CPU training.
.PARAMETER Config
Optional preset; defaults to configs/week2.yaml.
.PARAMETER OutputDir
Optional new evidence directory; existing paths are rejected.
.EXAMPLE
.\scripts\run_week2.ps1
#>
[CmdletBinding()]
param([switch]$ChecksOnly, [switch]$SkipCuda, [string]$Config, [string]$OutputDir)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$projectPython = Join-Path $repoRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) { throw 'Project .venv is missing; install the pinned environment first.' }
if (-not $Config) { $Config = Join-Path $repoRoot 'configs\week2.yaml' }
$Config = (Resolve-Path -LiteralPath $Config).Path
& $projectPython -m eiaoar validate-config --config $Config
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if (-not $OutputDir) {
    $stamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ')
    $suffix = [guid]::NewGuid().ToString('N').Substring(0, 8)
    $OutputDir = Join-Path $repoRoot "runs\week2-$stamp-$suffix"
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
    $code = -1
    try {
        & $projectPython @Arguments
        $code = $LASTEXITCODE
        if ($code -ne 0) { throw "$Name exited with code $code" }
        $stageStatus = 'passed'
    }
    finally {
        $timer.Stop()
        $stages.Add([ordered]@{name=$Name; status=$stageStatus; exit_code=$code; seconds=$timer.Elapsed.TotalSeconds})
        ConvertTo-Json -InputObject @($stages.ToArray()) -Depth 8 | Set-Content -LiteralPath (Join-Path $OutputDir 'stages.json') -Encoding utf8
    }
}
function Invoke-Diagnostic {
    param([string]$Name, [string]$Command, [string[]]$Extra = @())
    Invoke-Stage -Name $Name -Arguments (@('-m', 'eiaoar', $Command, '--config', $Config, '--output-dir', (Join-Path $OutputDir $Name)) + $Extra)
}
$failed = $false
Push-Location $repoRoot
try {
    Invoke-Diagnostic -Name config -Command validate-config
    Invoke-Stage -Name dependencies -Arguments @('-m', 'pip', 'check')
    Invoke-Diagnostic -Name environment -Command environment
    Invoke-Stage -Name unit_tests -Arguments @('-m', 'pytest', '-q', 'tests', '-m', 'not integration and not cuda', "--junitxml=$OutputDir\unit_tests.xml")
    Invoke-Diagnostic -Name prepare_data -Command prepare-data
    Invoke-Stage -Name integration_tests -Arguments @('-m', 'pytest', '-q', 'tests', '-m', 'integration and not cuda', '--experiment-config', $Config, "--junitxml=$OutputDir\integration_tests.xml")
    Invoke-Diagnostic -Name attack_cpu -Command attack-check -Extra @('--device', 'cpu', '--source', 'synthetic', '--batch-size', '4')
    Invoke-Diagnostic -Name smoke_cpu -Command train-smoke -Extra @('--device', 'cpu', '--source', 'synthetic', '--batch-size', '4')
    if (-not $SkipCuda) {
        Invoke-Stage -Name cuda_tests -Arguments @('-m', 'pytest', '-q', 'tests', '-m', 'cuda', '--experiment-config', $Config, "--junitxml=$OutputDir\cuda_tests.xml")
        Invoke-Diagnostic -Name attack_cuda -Command attack-check -Extra @('--device', 'cuda', '--source', 'train', '--preview')
        Invoke-Diagnostic -Name smoke_cuda -Command train-smoke -Extra @('--device', 'cuda', '--source', 'train')
    }
    if (-not $ChecksOnly -and -not $SkipCuda) {
        Invoke-Diagnostic -Name clean_baseline -Command train -Extra @('--device', 'cuda')
        $best = Join-Path $OutputDir 'clean_baseline\checkpoint_best.pt'
        $last = Join-Path $OutputDir 'clean_baseline\checkpoint_last.pt'
        Invoke-Diagnostic -Name validate_best -Command validate-clean -Extra @('--device', 'cuda', '--checkpoint', $best)
        Invoke-Diagnostic -Name validate_last -Command validate-clean -Extra @('--device', 'cuda', '--checkpoint', $last)
        Invoke-Diagnostic -Name trained_attack_check -Command attack-check -Extra @('--device', 'cuda', '--source', 'train', '--checkpoint', $best, '--preview')
    }
}
catch {
    $failed = $true
    $_ | Out-String | Set-Content -LiteralPath (Join-Path $OutputDir 'runner_error.txt') -Encoding utf8
    Write-Warning $_
}
finally {
    & $projectPython -m eiaoar.week2_report $OutputDir
    $reportCode = $LASTEXITCODE
    Pop-Location
}
Write-Host "Week 2 evidence: $OutputDir"
if ($failed) { exit 1 }
exit $reportCode
