<#
.SYNOPSIS
Check, train and freeze, or evaluate the Week 5 CIFAR-10 experiment matrix.
.PARAMETER Phase
Check validates the environment. Train stops after freezing the checkpoints. Evaluate scores the frozen set.
.PARAMETER Week4RunDir
Passed Week 4 run directory, required for Check and Train.
.PARAMETER OutputDir
New evidence directory for Check or Train, or the existing Week 5 directory for Evaluate or Resume.
.PARAMETER Resume
Continue from verified training checkpoints or committed final-test batches.
.PARAMETER RevisionReason
For a corrected evaluator, record the correction and score all 12 frozen checkpoints in a separate revision.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][ValidateSet('Check', 'Train', 'Evaluate')][string]$Phase,
    [string]$Week4RunDir,
    [string]$OutputDir,
    [switch]$Resume,
    [string]$RevisionReason
)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$projectPython = Join-Path $repoRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython -PathType Leaf)) { throw 'Install the pinned project environment first' }
$parameters = @('-m', 'eiaoar.week5', '--phase', $Phase.ToLowerInvariant())
if ($Week4RunDir) { $parameters += @('--week4-run-dir', (Resolve-Path -LiteralPath $Week4RunDir).Path) }
if ($OutputDir) {
    $parameters += @('--output-dir', $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDir))
}
if ($Resume) { $parameters += '--resume' }
if ($RevisionReason) { $parameters += @('--revision-reason', $RevisionReason) }
& $projectPython @parameters
exit $LASTEXITCODE
