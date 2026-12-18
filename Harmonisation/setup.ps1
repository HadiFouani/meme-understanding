param(
    [string]$Python = '',
    [switch]$PullModel,
    [ValidateSet('qwen3-vl:4b', 'qwen3-vl:2b')]
    [string]$Model = 'qwen3-vl:4b'
)
$ErrorActionPreference = 'Stop'
if (-not $Python) {
    $Python = (Get-Command python -ErrorAction Stop).Source
}
& $Python -c 'import sys, encodings; print(sys.version)'
if ($LASTEXITCODE -ne 0) { throw 'Python cannot start. Pass -Python with a working Python 3.10+ executable.' }
$taskVenv = Join-Path $PSScriptRoot '.venv'
$taskPython = Join-Path $taskVenv 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $taskPython)) {
    & $Python -m venv $taskVenv
    if ($LASTEXITCODE -ne 0) { throw 'Failed to create the separate Harmonisation environment.' }
}
& $taskPython -m pip install -r (Join-Path $PSScriptRoot 'requirements.txt')
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
if ($PullModel) {
    $ollamaCommand = Get-Command ollama -ErrorAction SilentlyContinue
    if (-not $ollamaCommand) { throw 'Install Ollama for Windows first: https://ollama.com/download/windows' }
    & $ollamaCommand.Source pull $Model
    if ($LASTEXITCODE -ne 0) { throw 'Model pull failed. Start Ollama and retry.' }
}
Write-Output "Python ready: $taskPython"
Write-Output 'Run annotate_local.py --check after installing and starting Ollama.'
