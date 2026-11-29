<#
.SYNOPSIS
Audit the frozen CIFAR-10 study and verify a portable reproducibility archive.
.PARAMETER EvidenceDir
Completed Week 5 run, or the evidence subdirectory of an extracted archive with -AuditOnly.
.PARAMETER Week4RunDir
Original validation-only Week 4 run. Required for a full release.
.PARAMETER OutputDir
New directory for the audit and release evidence.
.PARAMETER AuditOnly
Recompute evidence without using the dataset or accelerator. Requires archived Week 4 and scoring-source traces.
.PARAMETER Python
Optional path to a Python interpreter with the pinned project environment.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$EvidenceDir,
    [string]$Week4RunDir,
    [string]$OutputDir,
    [switch]$AuditOnly,
    [string]$Python
)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
if (-not $Python) { $Python = Join-Path $repoRoot '.venv\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw 'Install the pinned Python environment or supply -Python.' }
if (-not $OutputDir) {
    $stamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ')
    $suffix = [guid]::NewGuid().ToString('N').Substring(0, 8)
    $OutputDir = Join-Path $repoRoot "runs\week6-$stamp-$suffix"
}
$parameters = @('-m', 'eiaoar.week6', '--evidence-dir', (Resolve-Path -LiteralPath $EvidenceDir).Path,
    '--output-dir', $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDir))
if ($Week4RunDir) { $parameters += @('--week4-run-dir', (Resolve-Path -LiteralPath $Week4RunDir).Path) }
if ($AuditOnly) { $parameters += '--audit-only' }
& $Python @parameters
exit $LASTEXITCODE
