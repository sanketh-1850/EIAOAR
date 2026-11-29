<#
.SYNOPSIS
Run or resume the four Week 4 validation-only experiments on CUDA.
.PARAMETER Week3RunDir
Directory containing the passed Week 3 summary and the four selected presets.
.PARAMETER OutputDir
Directory for the new campaign, or the existing campaign when resuming.
.PARAMETER ChecksOnly
Run the preflight checks in a separate evidence directory without full training.
.PARAMETER Resume
Continue the existing campaign after verifying its frozen settings.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Week3RunDir,
    [string]$OutputDir,
    [switch]$ChecksOnly,
    [switch]$Resume
)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$projectPython = Join-Path $repoRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython -PathType Leaf)) { throw 'Install the pinned project environment first' }
$parameters = @('-m', 'eiaoar.week4', '--week3-run-dir', (Resolve-Path -LiteralPath $Week3RunDir).Path)
if ($OutputDir) {
    $parameters += @('--output-dir', $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDir))
}
if ($ChecksOnly) { $parameters += '--checks-only' }
if ($Resume) { $parameters += '--resume' }
& $projectPython @parameters
exit $LASTEXITCODE
