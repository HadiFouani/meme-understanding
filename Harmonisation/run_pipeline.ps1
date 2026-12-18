param([switch]$FullPixelAudit)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$taskPython = (Get-Command python -ErrorAction Stop).Source
if (-not (Test-Path -LiteralPath $taskPython)) { throw 'Existing repaired Python environment not found; use a working Python with the documented dependencies.' }
function Invoke-TaskPython {
    param([string]$Script, [string[]]$ExtraArgs = @())
    & $taskPython -X utf8 -u (Join-Path $PSScriptRoot $Script) @ExtraArgs
    if ($LASTEXITCODE -ne 0) { throw "Stage failed: $Script" }
}
Push-Location $repoRoot
try {
    if ($FullPixelAudit) { Invoke-TaskPython 'harmonize.py' }
    else { Invoke-TaskPython 'harmonize.py' @('--normalize-only') }
    Invoke-TaskPython 'finalize_evidence.py'
    Invoke-TaskPython 'enrich_review_topics.py'
    Invoke-TaskPython 'final_reports.py'
    Invoke-TaskPython 'validate_exports.py'
} finally { Pop-Location }
