[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$spec = Get-Content -LiteralPath (Join-Path $PSScriptRoot "pinakes-deployment.json") -Raw -Encoding UTF8 | ConvertFrom-Json
. (Join-Path $PSScriptRoot "python-bootstrap.ps1")
$runtime = Get-PinakesRuntimePython -Root $root -Spec $spec
if ($null -eq $runtime) {
    Write-Error "Pinakes is not installed yet. Run install-pinakes.bat first."
    exit 1
}
$pythonExe = $runtime.Path

$env:PINAKES_HOME = $root
$env:PINAKES_CONFIG = Join-Path $root ".pinakes\app-config.json"
$env:PINAKES_MODEL_CACHE = Join-Path $root ".pinakes\models\huggingface"
$env:HF_HOME = $env:PINAKES_MODEL_CACHE
$env:PINAKES_OFFLINE = "1"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:ANONYMIZED_TELEMETRY = "False"
$env:NO_PROXY = "localhost,127.0.0.1,::1"

& $pythonExe -m pinakes.deployment --root $root launch
exit $LASTEXITCODE
