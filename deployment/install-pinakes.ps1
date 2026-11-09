[CmdletBinding()]
param(
    [string]$VaultPath,
    [switch]$UseDemo,
    [switch]$SkipLaunch
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$script:Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$script:SpecPath = Join-Path $PSScriptRoot "pinakes-deployment.json"
$script:Spec = Get-Content -LiteralPath $script:SpecPath -Raw -Encoding UTF8 | ConvertFrom-Json
$script:StateRoot = Join-Path $script:Root ".pinakes"
$script:DownloadRoot = Join-Path $script:StateRoot "downloads"
$script:LogRoot = Join-Path $script:StateRoot "logs"
$script:LogPath = Join-Path $script:LogRoot "pinakes-startup.log"
. (Join-Path $PSScriptRoot "python-bootstrap.ps1")

New-Item -ItemType Directory -Path $script:DownloadRoot -Force | Out-Null
New-Item -ItemType Directory -Path $script:LogRoot -Force | Out-Null

function Write-SetupLog {
    param([string]$Message)
    $stamp = Get-Date -Format "yyyy-MM-ddTHH:mm:ssK"
    Add-Content -LiteralPath $script:LogPath -Value "$stamp SETUP $Message" -Encoding UTF8
}

function Stop-Setup {
    param([string]$Message)
    Write-SetupLog "FAILED $Message"
    throw $Message
}

function Get-VerifiedInstaller {
    param(
        [string]$BundlePath,
        [string]$DownloadUrl,
        [string]$Filename,
        [string]$Label,
        [string]$ExpectedPublisher
    )
    if (Test-Path -LiteralPath $BundlePath -PathType Leaf) {
        $selected = (Resolve-Path -LiteralPath $BundlePath).Path
        Write-Host "Using bundled $Label installer."
    }
    else {
        $selected = Join-Path $script:DownloadRoot $Filename
        if (-not (Test-Path -LiteralPath $selected -PathType Leaf)) {
            Write-Host "Downloading $Label..."
            Write-Host "Source: $DownloadUrl"
            $partial = "$selected.partial"
            try {
                Import-Module BitsTransfer -ErrorAction Stop
                Start-BitsTransfer -Source $DownloadUrl -Destination $partial -Description "Pinakes: $Label"
            }
            catch {
                Write-Host "Background transfer unavailable; using the standard Windows downloader."
                Invoke-WebRequest -Uri $DownloadUrl -OutFile $partial -UseBasicParsing
            }
            Move-Item -LiteralPath $partial -Destination $selected -Force
        }
        else {
            Write-Host "Reusing the downloaded $Label installer."
        }
    }
    $signature = Get-AuthenticodeSignature -LiteralPath $selected
    if ($signature.Status -ne "Valid") {
        Stop-Setup "$Label installer signature verification failed: $($signature.Status)"
    }
    if ($signature.SignerCertificate.Subject -notlike "*$ExpectedPublisher*") {
        Stop-Setup "$Label installer publisher was not $ExpectedPublisher."
    }
    return $selected
}

function Test-OllamaApi {
    try {
        $null = Invoke-RestMethod -Method Get -Uri "$($script:Spec.ollama.local_url)/api/tags" -TimeoutSec 2
        return $true
    }
    catch {
        return $false
    }
}

function Test-OllamaProcessRunning {
    $processes = @(
        Get-Process -Name "ollama", "ollama app" -ErrorAction SilentlyContinue
    )
    return $processes.Count -gt 0
}

function Find-OllamaExecutable {
    $command = Get-Command ollama.exe -ErrorAction SilentlyContinue
    if ($null -ne $command) {
        return $command.Source
    }
    $candidate = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
    if (Test-Path -LiteralPath $candidate -PathType Leaf) {
        return $candidate
    }
    return $null
}

function Start-OllamaAndWait {
    param(
        [string]$Executable,
        [int]$Attempts = 120,
        [int]$DelayMilliseconds = 1000
    )
    if (Test-OllamaApi) {
        return
    }
    if (Test-OllamaProcessRunning) {
        Write-Host "Ollama is starting; waiting for its local API..."
    }
    else {
        # Close the race between the process check and spawning a server.
        if (Test-OllamaApi) {
            return
        }
        Write-Host "Starting Ollama..."
        Start-Process -FilePath $Executable -ArgumentList "serve" -WindowStyle Hidden | Out-Null
    }
    foreach ($attempt in 1..$Attempts) {
        Start-Sleep -Milliseconds $DelayMilliseconds
        if (Test-OllamaApi) {
            return
        }
    }
    # One last real probe avoids reporting failure on the poll boundary.
    if (Test-OllamaApi) {
        return
    }
    $waitSeconds = [math]::Ceiling(($Attempts * $DelayMilliseconds) / 1000)
    Stop-Setup "Ollama is installed, but its local API at $($script:Spec.ollama.local_url) remained unavailable for $waitSeconds seconds. Open Ollama once and confirm the local service is running, then rerun this installer."
}

function Test-OllamaModel {
    param([string]$Model)
    try {
        $inventory = Invoke-RestMethod -Method Get -Uri "$($script:Spec.ollama.local_url)/api/tags" -TimeoutSec 5
        return @($inventory.models | ForEach-Object { $_.name }) -contains $Model
    }
    catch {
        return $false
    }
}

function Prepare-DemoVault {
    $demoSource = Join-Path $PSScriptRoot "demo-vault"
    $demoTarget = Join-Path $script:StateRoot "demo-vault"
    New-Item -ItemType Directory -Path $demoTarget -Force | Out-Null
    Get-ChildItem -LiteralPath $demoTarget -File -Recurse -ErrorAction SilentlyContinue |
        ForEach-Object { $_.IsReadOnly = $false } | Out-Null
    Copy-Item -Path (Join-Path $demoSource "*") -Destination $demoTarget -Recurse -Force
    Get-ChildItem -LiteralPath $demoTarget -File -Recurse |
        ForEach-Object { $_.IsReadOnly = $true } | Out-Null
    return $demoTarget
}

Write-Host ""
Write-Host "Pinakes AI local setup"
Write-Host "======================"
Write-Host "This first setup may download Python packages, Ollama, and local AI models."
Write-Host "Normal daily use is offline after setup."
Write-Host ""
Write-SetupLog "Setup started"

$preparedPython = Get-PinakesRuntimePython -Root $script:Root -Spec $script:Spec
$pythonMissing = $null -eq $preparedPython
$huggingFaceTarget = Join-Path $script:StateRoot "models\huggingface"
$huggingFaceMissing = -not (Test-Path -LiteralPath $huggingFaceTarget -PathType Container)
$ollamaInstallMissing = ($null -eq (Find-OllamaExecutable)) -and (-not (Test-OllamaApi))
$defaultModelMissing = -not (Test-OllamaModel -Model $script:Spec.models.local_llm.id)

$rootRequired = [int64]$script:Spec.disk.base_index_reserve_bytes
if ($pythonMissing) {
    $rootRequired += [int64]$script:Spec.disk.private_runtime_estimate_bytes
}
if ($huggingFaceMissing) {
    $rootRequired += [int64]$script:Spec.disk.huggingface_assets_reserve_bytes
}
$ollamaRequired = [int64]0
if ($ollamaInstallMissing) {
    $ollamaRequired += [int64]$script:Spec.disk.ollama_install_estimate_bytes
}
if ($defaultModelMissing) {
    $ollamaRequired += [int64]$script:Spec.disk.local_llm_reserve_bytes
}

$rootDrive = New-Object System.IO.DriveInfo ([System.IO.Path]::GetPathRoot($script:Root))
$ollamaStoragePath = if (-not [string]::IsNullOrWhiteSpace($env:OLLAMA_MODELS)) {
    [System.IO.Path]::GetFullPath($env:OLLAMA_MODELS)
}
else {
    $env:USERPROFILE
}
$ollamaDrive = New-Object System.IO.DriveInfo ([System.IO.Path]::GetPathRoot($ollamaStoragePath))
if ($rootDrive.Name -eq $ollamaDrive.Name) {
    $rootRequired += $ollamaRequired
    if ($pythonMissing -and $huggingFaceMissing -and $ollamaInstallMissing -and $defaultModelMissing) {
        $rootRequired = [math]::Max(
            $rootRequired,
            [int64]$script:Spec.disk.minimum_free_bytes_before_fresh_setup
        )
    }
    $ollamaRequired = 0
}
if ($rootDrive.AvailableFreeSpace -lt $rootRequired) {
    $requiredGb = [math]::Ceiling($rootRequired / 1GB)
    $availableGb = [math]::Round($rootDrive.AvailableFreeSpace / 1GB, 1)
    Stop-Setup "$requiredGb GB free is needed for the remaining Pinakes components; $availableGb GB is available on the Pinakes drive."
}
if ($ollamaRequired -gt 0 -and $ollamaDrive.AvailableFreeSpace -lt $ollamaRequired) {
    $requiredGb = [math]::Ceiling($ollamaRequired / 1GB)
    $availableGb = [math]::Round($ollamaDrive.AvailableFreeSpace / 1GB, 1)
    Stop-Setup "$requiredGb GB free is needed for the remaining Ollama components; $availableGb GB is available on the Ollama model drive."
}
Write-Host "Disk space check passed."

try {
    $pythonSelection = Resolve-PinakesPythonRuntime `
        -Root $script:Root `
        -Spec $script:Spec `
        -DownloadRoot $script:DownloadRoot `
        -LogRoot $script:LogRoot
}
catch {
    Stop-Setup $_.Exception.Message
}
$pythonExe = $pythonSelection.Path
$pythonVersion = $pythonSelection.Version
switch ($pythonSelection.Selection) {
    "private_runtime" {
        Write-Host "Private Pinakes runtime already prepared: $pythonExe"
        Write-SetupLog "Python selection: private runtime path=$pythonExe version=$pythonVersion"
    }
    "compatible_bootstrap_python" {
        Write-Host "Using compatible Python only to bootstrap the isolated Pinakes runtime."
        Write-Host "Bootstrap Python: $($pythonSelection.BootstrapPath)"
        Write-Host "Isolated Pinakes Python: $pythonExe"
        Write-SetupLog "Python selection: compatible bootstrap Python bootstrap=$($pythonSelection.BootstrapPath) isolated=$pythonExe version=$pythonVersion installer_exit=$($pythonSelection.InstallerExitCode)"
    }
    "freshly_installed_private_python" {
        Write-Host "Fresh private Pinakes Python installed: $pythonExe"
        Write-SetupLog "Python selection: freshly installed private Python path=$pythonExe version=$pythonVersion"
    }
    default {
        Stop-Setup "Python runtime selection returned an unexpected result."
    }
}

$constraints = Join-Path $script:Root $script:Spec.runtime.constraints_file
$wheelhouse = Join-Path $script:Root $script:Spec.bundle.wheelhouse
$packageArguments = @(
    "-m", "pip", "install",
    "--disable-pip-version-check",
    "--constraint", $constraints
)
if ((Test-Path -LiteralPath $wheelhouse -PathType Container) -and
    $null -ne (Get-ChildItem -LiteralPath $wheelhouse -Filter "*.whl" -File | Select-Object -First 1)) {
    Write-Host "Installing Pinakes dependencies from the bundled wheelhouse..."
    $packageArguments += @("--no-index", "--find-links", $wheelhouse, "--no-build-isolation")
}
else {
    Write-Host "Installing Pinakes dependencies from PyPI. This can take several minutes..."
}
$packageArguments += "$($script:Root)[web]"
& $pythonExe @packageArguments
if ($LASTEXITCODE -ne 0) {
    Stop-Setup "Pinakes dependency installation failed. Rerun the installer to resume cached downloads."
}
Write-Host "Application runtime ready."
Write-SetupLog "Application runtime ready Python=$pythonVersion"

$env:PINAKES_HOME = $script:Root
$env:PINAKES_CONFIG = Join-Path $script:StateRoot "app-config.json"
$env:PINAKES_MODEL_CACHE = Join-Path $script:StateRoot "models\huggingface"
$env:HF_HOME = $env:PINAKES_MODEL_CACHE
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:ANONYMIZED_TELEMETRY = "False"
$env:NO_PROXY = "localhost,127.0.0.1,::1"
Remove-Item Env:PINAKES_OFFLINE -ErrorAction SilentlyContinue
Remove-Item Env:HF_HUB_OFFLINE -ErrorAction SilentlyContinue
Remove-Item Env:TRANSFORMERS_OFFLINE -ErrorAction SilentlyContinue

$ollamaExe = Find-OllamaExecutable
$ollamaApiReady = Test-OllamaApi
if ($null -eq $ollamaExe -and -not $ollamaApiReady) {
    $bundleOllama = Join-Path $script:Root $script:Spec.bundle.ollama_installer
    $ollamaInstaller = Get-VerifiedInstaller `
        -BundlePath $bundleOllama `
        -DownloadUrl $script:Spec.ollama.download_url `
        -Filename $script:Spec.ollama.installer_filename `
        -Label "Ollama" `
        -ExpectedPublisher "Ollama"
    Write-Host "Installing Ollama for the current Windows user..."
    $ollamaProcess = Start-Process `
        -FilePath $ollamaInstaller `
        -ArgumentList @("/VERYSILENT", "/NORESTART", "/SUPPRESSMSGBOXES") `
        -Wait `
        -PassThru `
        -WindowStyle Hidden
    if ($ollamaProcess.ExitCode -ne 0) {
        Stop-Setup "Ollama installation failed with exit code $($ollamaProcess.ExitCode)."
    }
    $ollamaExe = Find-OllamaExecutable
}
elseif ($ollamaApiReady) {
    Write-Host "Ollama local API already ready."
}
else {
    Write-Host "Ollama installation detected."
}
if (-not (Test-OllamaApi)) {
    if ($null -eq $ollamaExe -and -not (Test-OllamaProcessRunning)) {
        Stop-Setup "Ollama is not available after installation. Restart Windows or open Ollama, then rerun setup."
    }
    Start-OllamaAndWait -Executable $ollamaExe
}
Write-SetupLog "Ollama local API ready"

$llm = $script:Spec.models.local_llm.id
if (Test-Path -LiteralPath $env:PINAKES_CONFIG -PathType Leaf) {
    try {
        $configuredBeforeSetup = Get-Content -LiteralPath $env:PINAKES_CONFIG -Raw -Encoding UTF8 | ConvertFrom-Json
        if (-not [string]::IsNullOrWhiteSpace([string]$configuredBeforeSetup.ollama_model)) {
            $llm = [string]$configuredBeforeSetup.ollama_model
        }
    }
    catch {
        Write-Host "Existing configuration could not be read; canonical deployment defaults will be used."
    }
}
$bundleOllamaModels = Join-Path $script:Root $script:Spec.bundle.ollama_model_artifacts
if ((-not (Test-OllamaModel -Model $llm)) -and
    (Test-Path -LiteralPath $bundleOllamaModels -PathType Container)) {
    $ollamaModelTarget = if (-not [string]::IsNullOrWhiteSpace($env:OLLAMA_MODELS)) {
        $env:OLLAMA_MODELS
    }
    else {
        Join-Path $env:USERPROFILE ".ollama\models"
    }
    Write-Host "Preparing the bundled Ollama model store..."
    New-Item -ItemType Directory -Path $ollamaModelTarget -Force | Out-Null
    Copy-Item -Path (Join-Path $bundleOllamaModels "*") -Destination $ollamaModelTarget -Recurse -Force
}
if (-not (Test-OllamaModel -Model $llm)) {
    if ($null -eq $ollamaExe) {
        Stop-Setup "The Ollama API is running, but the Ollama executable could not be located to install missing model $llm. Open Ollama once, then rerun setup."
    }
    Write-Host ""
    if ($llm -eq $script:Spec.models.local_llm.id) {
        Write-Host "Downloading local language model $llm (about 3.4 GB)..."
    }
    else {
        Write-Host "Downloading configured local language model $llm (size varies by model)..."
    }
    Write-Host "This is required for private, offline answers. Ollama will display progress."
    & $ollamaExe pull $llm
    if ($LASTEXITCODE -ne 0 -or -not (Test-OllamaModel -Model $llm)) {
        Stop-Setup "The local language model download did not complete. Rerun setup to resume."
    }
}
else {
    Write-Host "Required local language model already available."
}
Write-SetupLog "Configured local language model ready"

$bundleHuggingFace = Join-Path $script:Root $script:Spec.bundle.huggingface_cache
$assetArguments = @("-m", "pinakes.deployment", "--root", $script:Root, "prepare-assets")
if (Test-Path -LiteralPath $bundleHuggingFace -PathType Container) {
    Write-Host "Preparing bundled embedding and reranker assets..."
    New-Item -ItemType Directory -Path $env:PINAKES_MODEL_CACHE -Force | Out-Null
    Copy-Item -Path (Join-Path $bundleHuggingFace "*") -Destination $env:PINAKES_MODEL_CACHE -Recurse -Force
    $assetArguments += "--local-only"
}
& $pythonExe @assetArguments
if ($LASTEXITCODE -ne 0) {
    Stop-Setup "Embedding or reranker preparation failed. Rerun setup to reuse cached model files."
}
Write-SetupLog "Embedding and reranker assets ready"

$selectedKind = "laboratory"
$selectedVault = $VaultPath
if ($UseDemo) {
    $selectedKind = "demo"
    $selectedVault = Prepare-DemoVault
}
elseif ([string]::IsNullOrWhiteSpace($selectedVault)) {
    $existingConfig = $null
    if (Test-Path -LiteralPath $env:PINAKES_CONFIG -PathType Leaf) {
        try {
            $existingConfig = Get-Content -LiteralPath $env:PINAKES_CONFIG -Raw -Encoding UTF8 | ConvertFrom-Json
        }
        catch {
            $existingConfig = $null
        }
    }
    if ($null -ne $existingConfig -and
        -not [string]::IsNullOrWhiteSpace([string]$existingConfig.vault_path) -and
        (Test-Path -LiteralPath $existingConfig.vault_path -PathType Container)) {
        $selectedVault = $existingConfig.vault_path
        $hasVaultKind = $existingConfig.PSObject.Properties.Name -contains "vault_kind"
        $selectedKind = if ($hasVaultKind -and $existingConfig.vault_kind -eq "demo") { "demo" } else { "laboratory" }
        Write-Host "Reusing the configured knowledge base."
    }
    else {
        Write-Host ""
        Write-Host "Choose the knowledge base:"
        Write-Host "  1. Existing laboratory Vault (real laboratory knowledge)"
        Write-Host "  2. Bundled Demo Vault (fictional demonstration only)"
        $choice = Read-Host "Enter 1 or 2"
        if ($choice -eq "2") {
            $selectedKind = "demo"
            $selectedVault = Prepare-DemoVault
        }
        else {
            Add-Type -AssemblyName System.Windows.Forms
            $dialog = New-Object System.Windows.Forms.FolderBrowserDialog
            $dialog.Description = "Select the existing laboratory Vault folder"
            $dialog.ShowNewFolderButton = $false
            if ($dialog.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK) {
                Stop-Setup "No laboratory Vault was selected. Rerun setup when the Vault is available."
            }
            $selectedVault = $dialog.SelectedPath
            $selectedKind = "laboratory"
        }
    }
}

if (-not (Test-Path -LiteralPath $selectedVault -PathType Container)) {
    Stop-Setup "The selected Vault directory does not exist."
}

& $pythonExe -m pinakes.deployment --root $script:Root configure --vault $selectedVault --kind $selectedKind
if ($LASTEXITCODE -ne 0) {
    Stop-Setup "The Vault configuration could not be saved."
}
Write-SetupLog "Knowledge configuration saved kind=$selectedKind"

$indexState = Join-Path $script:StateRoot "index-state.json"
$journal = Join-Path $script:StateRoot "update-journal.json"
$needsInitialBuild = -not (Test-Path -LiteralPath $indexState -PathType Leaf)
if (Test-Path -LiteralPath $journal -PathType Leaf) {
    Write-Host "An interrupted setup journal was found. Setup will explicitly rebuild the selected local index."
    $needsInitialBuild = $true
}
if (-not $needsInitialBuild) {
    try {
        $savedState = Get-Content -LiteralPath $indexState -Raw -Encoding UTF8 | ConvertFrom-Json
        $configuredVault = (Resolve-Path -LiteralPath $selectedVault).Path
        if ([System.IO.Path]::GetFullPath([string]$savedState.vault_root) -ne [System.IO.Path]::GetFullPath($configuredVault)) {
            Write-Host "The selected Vault changed. Setup will explicitly build its local index."
            $needsInitialBuild = $true
        }
    }
    catch {
        Write-Host "The existing index state is unreadable. Setup will explicitly rebuild it."
        $needsInitialBuild = $true
    }
}
if ($needsInitialBuild) {
    & $pythonExe -m pinakes.deployment --root $script:Root build-index
    if ($LASTEXITCODE -ne 0) {
        Stop-Setup "Initial indexing did not complete. Rerun setup to recover without deleting the installation."
    }
}
else {
    Write-Host "Existing knowledge index detected; normal incremental maintenance will be used."
}
Write-SetupLog "Knowledge index ready"

& $pythonExe -m pinakes.deployment --root $script:Root offline-check --ask "What is this knowledge base about?"
if ($LASTEXITCODE -ne 0) {
    Stop-Setup "Offline readiness verification failed. Review the startup log and rerun setup."
}
Write-SetupLog "Offline readiness verified"

Write-Host ""
Write-Host "Pinakes setup is complete."
Write-Host "Next time, double-click Pinakes.bat."
Write-SetupLog "Setup completed"

if (-not $SkipLaunch) {
    & (Join-Path $PSScriptRoot "start-pinakes.ps1")
    if ($LASTEXITCODE -ne 0) {
        Stop-Setup "Setup completed, but Pinakes did not launch. Try Pinakes.bat."
    }
}
