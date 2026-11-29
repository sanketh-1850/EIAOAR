<#
.SYNOPSIS
Verify the Week 3 PGD-50 evaluator, monitoring and resume, then profile and run the LR pilots.
.DESCRIPTION
Uses the existing .venv and verified local CIFAR-10. Validation data only: no official-test
model evaluation. Twelve five-epoch pilots (four methods x LR 0.01/0.05/0.1) run sequentially.
After inspecting both attack-sanity previews, record review using:
.venv\Scripts\python.exe -m eiaoar.week3_report RUN_DIRECTORY --previews-reviewed
Exit 0 means complete; 1 means failed; 2 means partial or review pending.
.PARAMETER ChecksOnly
Bounded verification without full-data profiles or pilots (reported as partial).
.PARAMETER SkipCuda
CPU checks only; never launches the pilot campaign on CPU (reported as partial).
.PARAMETER BaselineCheckpoint
Week 2 clean checkpoint to audit; defaults to the newest runs\week2-*\clean_baseline\checkpoint_best.pt.
.PARAMETER ResumePilots
Existing pilot-suite directory to resume instead of starting a new suite.
.PARAMETER OutputDir
Optional new evidence directory; existing paths are rejected.
.EXAMPLE
& 'D:\Projects\EIAOAR\scripts\run_week3.ps1'
#>
[CmdletBinding()]
param([switch]$ChecksOnly, [switch]$SkipCuda, [string]$BaselineCheckpoint, [string]$ResumePilots, [string]$OutputDir)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$projectPython = Join-Path $repoRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) { throw 'Project .venv is missing; install the pinned environment first.' }
$configDir = Join-Path $repoRoot 'configs\week3'
$cleanConfig = Join-Path $configDir 'clean.yaml'
foreach ($method in 'clean', 'fgsm', 'rfgsm', 'pgd7') {
    & $projectPython -m eiaoar validate-config --config (Join-Path $configDir "$method.yaml") | Out-Null
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
if (-not $BaselineCheckpoint) {
    $found = Get-ChildItem -Path (Join-Path $repoRoot 'runs') -Filter 'checkpoint_best.pt' -Recurse -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -like '*week2-*\clean_baseline\*' } | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($found) { $BaselineCheckpoint = $found.FullName }
}
if (-not $OutputDir) {
    $stamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ')
    $suffix = [guid]::NewGuid().ToString('N').Substring(0, 8)
    $OutputDir = Join-Path $repoRoot "runs\week3-$stamp-$suffix"
}
if (Test-Path -LiteralPath $OutputDir) { throw "Use a new output directory: $OutputDir" }
$null = New-Item -ItemType Directory -Path $OutputDir
$OutputDir = (Resolve-Path -LiteralPath $OutputDir).Path
$stages = [System.Collections.Generic.List[object]]::new()
function Save-Stages { ConvertTo-Json -InputObject @($stages.ToArray()) -Depth 8 | Set-Content -LiteralPath (Join-Path $OutputDir 'stages.json') -Encoding utf8 }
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
        Save-Stages
    }
}
function Skip-Stage { param([string]$Name, [string]$Reason) $stages.Add([ordered]@{name=$Name; status='incomplete'; reason=$Reason}); Save-Stages }
function Invoke-TestStage {
    param([string]$Name, [string]$Marker, [string[]]$Extra = @())
    $scratch = Join-Path $OutputDir "tmp_$Name"
    Invoke-Stage -Name $Name -Arguments (@('-m', 'pytest', '-q', 'tests', '-m', $Marker, '--basetemp', $scratch, "--junitxml=$OutputDir\$Name.xml") + $Extra)
}
function Invoke-Eiaoar {
    param([string]$Name, [string]$Command, [string[]]$Extra = @())
    Invoke-Stage -Name $Name -Arguments (@('-m', 'eiaoar', $Command, '--output-dir', (Join-Path $OutputDir $Name)) + $Extra)
}
$device = if ($SkipCuda) { 'cpu' } else { 'cuda' }
$failed = $false
Push-Location $repoRoot
try {
    Invoke-Eiaoar -Name config -Command validate-config -Extra @('--config', $cleanConfig)
    Invoke-Stage -Name dependencies -Arguments @('-m', 'pip', 'check')
    Invoke-Eiaoar -Name environment -Command environment -Extra @('--config', $cleanConfig)
    Invoke-TestStage -Name unit_tests -Marker 'not integration and not cuda'
    Invoke-Eiaoar -Name prepare_data -Command prepare-data -Extra @('--config', $cleanConfig)
    Invoke-Eiaoar -Name prepare_monitor -Command prepare-monitor -Extra @('--config', $cleanConfig)
    $testConfig = @('--experiment-config', (Join-Path $repoRoot 'configs\week2.yaml'))
    Invoke-TestStage -Name integration_tests -Marker 'integration and not cuda' -Extra $testConfig
    if ($SkipCuda) { Skip-Stage -Name accelerator_tests -Reason 'SkipCuda' }
    else { Invoke-TestStage -Name accelerator_tests -Marker 'cuda' -Extra $testConfig }
    if ($BaselineCheckpoint) {
        Invoke-Eiaoar -Name evaluate_baseline_r1 -Command evaluate-pgd -Extra @('--config', $cleanConfig, '--checkpoint', $BaselineCheckpoint, '--device', $device, '--subset', 'monitor', '--restarts', '1', '--repeat-check')
        Invoke-Eiaoar -Name evaluate_baseline_r3 -Command evaluate-pgd -Extra @('--config', $cleanConfig, '--checkpoint', $BaselineCheckpoint, '--device', $device, '--subset', 'monitor', '--restarts', '3')
        Invoke-Eiaoar -Name sanity_baseline -Command attack-sanity -Extra @('--config', $cleanConfig, '--checkpoint', $BaselineCheckpoint, '--device', $device)
    }
    else { foreach ($n in 'evaluate_baseline_r1', 'evaluate_baseline_r3', 'sanity_baseline') { Skip-Stage -Name $n -Reason 'No Week 2 baseline checkpoint found' } }
    Invoke-Eiaoar -Name resume_check_cpu -Command resume-check -Extra @('--config', $cleanConfig, '--device', 'cpu')
    if ($SkipCuda) { Skip-Stage -Name resume_check_accelerator -Reason 'SkipCuda' }
    else { Invoke-Eiaoar -Name resume_check_accelerator -Command resume-check -Extra @('--config', $cleanConfig, '--device', 'cuda') }
    if (-not $ChecksOnly -and -not $SkipCuda) {
        Invoke-Eiaoar -Name profile -Command profile-methods -Extra @('--config-dir', $configDir, '--device', 'cuda')
        if ($ResumePilots) {
            Invoke-Stage -Name pilots -Arguments @('-m', 'eiaoar', 'pilot-lrs', '--config-dir', $configDir, '--device', 'cuda', '--pilot-epochs', '5', '--resume-suite', '--output-dir', $ResumePilots)
            Copy-Item -LiteralPath (Join-Path $ResumePilots 'pilot_lrs.json') -Destination (New-Item -ItemType Directory -Force -Path (Join-Path $OutputDir 'pilots'))
        }
        else { Invoke-Eiaoar -Name pilots -Command pilot-lrs -Extra @('--config-dir', $configDir, '--device', 'cuda', '--pilot-epochs', '5') }
        $pilotRoot = if ($ResumePilots) { $ResumePilots } else { Join-Path $OutputDir 'pilots' }
        $selection = Get-Content -LiteralPath (Join-Path $pilotRoot 'pilot_lrs.json') -Raw | ConvertFrom-Json
        $lr = $selection.selections.pgd7.learning_rate
        $pilotCheckpoint = Join-Path $pilotRoot ("candidates\pgd7_lr{0}\checkpoint_last.pt" -f $lr)
        Invoke-Eiaoar -Name sanity_pilot -Command attack-sanity -Extra @('--config', $cleanConfig, '--checkpoint', $pilotCheckpoint, '--device', 'cuda')
        Invoke-Eiaoar -Name evaluate_pilot_r3 -Command evaluate-pgd -Extra @('--config', $cleanConfig, '--checkpoint', $pilotCheckpoint, '--device', 'cuda', '--subset', 'validation', '--restarts', '3')
    }
    else { foreach ($n in 'profile', 'pilots', 'sanity_pilot') { Skip-Stage -Name $n -Reason 'ChecksOnly or SkipCuda: partial run' } }
}
catch {
    $failed = $true
    $_ | Out-String | Set-Content -LiteralPath (Join-Path $OutputDir 'runner_error.txt') -Encoding utf8
    Write-Warning $_
}
finally {
    & $projectPython -m eiaoar.week3_report $OutputDir
    $reportCode = $LASTEXITCODE
    Pop-Location
}
Write-Host "Week 3 evidence: $OutputDir"
if ($failed) { exit 1 }
exit $reportCode
