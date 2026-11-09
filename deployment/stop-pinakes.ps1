[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$spec = Get-Content -LiteralPath (Join-Path $PSScriptRoot "pinakes-deployment.json") -Raw -Encoding UTF8 | ConvertFrom-Json
. (Join-Path $PSScriptRoot "python-bootstrap.ps1")
$runtime = Get-PinakesRuntimePython -Root $root -Spec $spec
if ($null -eq $runtime) {
    Write-Host "Pinakes is not running."
    exit 0
}
$pythonExe = $runtime.Path

$env:PINAKES_HOME = $root
& $pythonExe -m pinakes.deployment --root $root stop
exit $LASTEXITCODE
