param([switch]$RunTests)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$modelPython = (Get-Command python -ErrorAction Stop).Source
if (-not (Test-Path -LiteralPath $modelPython)) {
    throw 'Existing Python runtime unavailable. Use a compatible CUDA environment and model/requirements.txt.'
}
Push-Location $repoRoot
try {
    & $modelPython -X utf8 -u (Join-Path $PSScriptRoot 'cli.py') check
    if ($LASTEXITCODE -ne 0) { throw 'Environment check failed' }
    if ($RunTests) {
        & $modelPython -X utf8 -u -m unittest model.test_preparation -v
        if ($LASTEXITCODE -ne 0) { throw 'Preparation tests failed' }
    }
} finally { Pop-Location }
# Deliberately no installation, weight download, training or optimizer step.
