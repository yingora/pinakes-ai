Set-StrictMode -Version Latest

function Get-CompatiblePythonIdentity {
    param([Parameter(Mandatory = $true)][string]$Path)

    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        return $null
    }
    try {
        $identityJson = & $Path -c "import json, struct, sys; print(json.dumps({'path': sys.executable, 'version': '.'.join(map(str, sys.version_info[:3])), 'major': sys.version_info[0], 'minor': sys.version_info[1], 'bits': struct.calcsize('P') * 8}))" 2>$null
        if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace([string]$identityJson)) {
            return $null
        }
        $identity = $identityJson | Select-Object -Last 1 | ConvertFrom-Json
        if ([int]$identity.major -ne 3 -or [int]$identity.minor -ne 12 -or [int]$identity.bits -ne 64) {
            return $null
        }
        return [PSCustomObject]@{
            Path = [System.IO.Path]::GetFullPath([string]$identity.path)
            Version = [string]$identity.version
            Bits = [int]$identity.bits
        }
    }
    catch {
        return $null
    }
}

function Get-PinakesRuntimePython {
    param(
        [Parameter(Mandatory = $true)][string]$Root,
        [Parameter(Mandatory = $true)]$Spec
    )

    $privatePath = Join-Path (Join-Path $Root $Spec.runtime.install_relative_path) "python.exe"
    $managedPath = Join-Path (Join-Path $Root $Spec.runtime.managed_environment_relative_path) "Scripts\python.exe"
    foreach ($candidate in @(
        @{ Path = $privatePath; RuntimeKind = "private" },
        @{ Path = $managedPath; RuntimeKind = "managed_environment" }
    )) {
        $identity = Get-CompatiblePythonIdentity -Path $candidate.Path
        if ($null -ne $identity) {
            return [PSCustomObject]@{
                Path = $identity.Path
                Version = $identity.Version
                Bits = $identity.Bits
                RuntimeKind = $candidate.RuntimeKind
            }
        }
    }
    return $null
}

function Get-RegistryPythonCandidates {
    $roots = @(
        "Registry::HKEY_CURRENT_USER\Software\Python",
        "Registry::HKEY_LOCAL_MACHINE\Software\Python",
        "Registry::HKEY_LOCAL_MACHINE\Software\WOW6432Node\Python"
    )
    foreach ($registryRoot in $roots) {
        if (-not (Test-Path -LiteralPath $registryRoot)) {
            continue
        }
        Get-ChildItem -LiteralPath $registryRoot -Recurse -ErrorAction SilentlyContinue |
            Where-Object { $_.PSChildName -eq "InstallPath" } |
            ForEach-Object {
                try {
                    $executable = $_.GetValue("ExecutablePath")
                    if (-not [string]::IsNullOrWhiteSpace([string]$executable)) {
                        [string]$executable
                    }
                    $installPath = $_.GetValue("")
                    if (-not [string]::IsNullOrWhiteSpace([string]$installPath)) {
                        Join-Path ([string]$installPath) "python.exe"
                    }
                }
                catch {
                    # Ignore unreadable or incomplete Python registrations.
                }
            }
    }
}

function Find-CompatibleBootstrapPython {
    $candidates = New-Object System.Collections.Generic.List[string]
    if (-not [string]::IsNullOrWhiteSpace($env:PINAKES_BOOTSTRAP_PYTHON)) {
        $candidates.Add($env:PINAKES_BOOTSTRAP_PYTHON)
    }
    foreach ($candidate in @(Get-RegistryPythonCandidates)) {
        if (-not [string]::IsNullOrWhiteSpace([string]$candidate)) {
            $candidates.Add([string]$candidate)
        }
    }
    if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        $candidates.Add((Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"))
    }

    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($null -ne $launcher) {
        try {
            $launcherCandidate = & $launcher.Source -3.12 -c "import sys; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace([string]$launcherCandidate)) {
                $candidates.Add([string]($launcherCandidate | Select-Object -Last 1))
            }
        }
        catch {
            # Continue to direct executable discovery.
        }
    }
    foreach ($commandName in @("python3.12.exe", "python.exe", "python3.exe")) {
        $command = Get-Command $commandName -ErrorAction SilentlyContinue
        if ($null -ne $command -and -not [string]::IsNullOrWhiteSpace([string]$command.Source)) {
            $candidates.Add([string]$command.Source)
        }
    }

    $seen = @{}
    foreach ($candidate in $candidates) {
        $key = $candidate.Trim().ToLowerInvariant()
        if ($seen.ContainsKey($key)) {
            continue
        }
        $seen[$key] = $true
        $identity = Get-CompatiblePythonIdentity -Path $candidate
        if ($null -ne $identity) {
            return $identity
        }
    }
    return $null
}

function New-PinakesManagedEnvironment {
    param(
        [Parameter(Mandatory = $true)]$BootstrapPython,
        [Parameter(Mandatory = $true)][string]$Root,
        [Parameter(Mandatory = $true)]$Spec
    )

    $environmentRoot = Join-Path $Root $Spec.runtime.managed_environment_relative_path
    $arguments = @("-m", "venv")
    if (Test-Path -LiteralPath $environmentRoot -PathType Container) {
        $arguments += "--clear"
    }
    $arguments += $environmentRoot
    New-Item -ItemType Directory -Path (Split-Path -Parent $environmentRoot) -Force | Out-Null
    & $BootstrapPython.Path @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Compatible Python $($BootstrapPython.Path) could not create the isolated Pinakes environment (exit code $LASTEXITCODE)."
    }
    $managedPath = Join-Path $environmentRoot "Scripts\python.exe"
    $identity = Get-CompatiblePythonIdentity -Path $managedPath
    if ($null -eq $identity) {
        throw "The isolated Pinakes environment was not created successfully at $environmentRoot. Rerun setup to repair it."
    }
    return $identity
}

function Assert-PythonInstallerSignature {
    param([Parameter(Mandatory = $true)][string]$Path)

    $signature = Get-AuthenticodeSignature -LiteralPath $Path
    if ($signature.Status -ne "Valid") {
        throw "Private Python runtime installer signature verification failed: $($signature.Status)"
    }
    if ($signature.SignerCertificate.Subject -notlike "*Python Software Foundation*") {
        throw "Private Python runtime installer publisher was not Python Software Foundation."
    }
}

function Invoke-PythonInstallerDownload {
    param(
        [Parameter(Mandatory = $true)][string]$DownloadUrl,
        [Parameter(Mandatory = $true)][string]$Destination
    )

    $partial = "$Destination.partial"
    try {
        Import-Module BitsTransfer -ErrorAction Stop
        Start-BitsTransfer -Source $DownloadUrl -Destination $partial -Description "Pinakes: private Python runtime"
    }
    catch {
        Invoke-WebRequest -Uri $DownloadUrl -OutFile $partial -UseBasicParsing
    }
    Move-Item -LiteralPath $partial -Destination $Destination -Force
}

function Get-CachedPythonInstaller {
    param(
        [Parameter(Mandatory = $true)][string]$Root,
        [Parameter(Mandatory = $true)]$Spec,
        [Parameter(Mandatory = $true)][string]$DownloadRoot
    )

    $bundlePath = Join-Path $Root $Spec.bundle.python_installer
    $cachedPath = Join-Path $DownloadRoot $Spec.runtime.installer_filename
    if (Test-Path -LiteralPath $bundlePath -PathType Leaf) {
        $selected = (Resolve-Path -LiteralPath $bundlePath).Path
        Write-Host "Using bundled private Python runtime installer."
    }
    else {
        New-Item -ItemType Directory -Path $DownloadRoot -Force | Out-Null
        $selected = $cachedPath
        if (Test-Path -LiteralPath $selected -PathType Leaf) {
            Write-Host "Reusing the downloaded private Python runtime installer."
        }
        else {
            Write-Host "Downloading private Python runtime..."
            Write-Host "Source: $($Spec.runtime.download_url)"
            Invoke-PythonInstallerDownload -DownloadUrl $Spec.runtime.download_url -Destination $selected
        }
    }
    Assert-PythonInstallerSignature -Path $selected
    return $selected
}

function Invoke-PrivatePythonInstaller {
    param(
        [Parameter(Mandatory = $true)][string]$InstallerPath,
        [Parameter(Mandatory = $true)][string]$PythonRoot,
        [Parameter(Mandatory = $true)][string]$InstallerLogPath
    )

    New-Item -ItemType Directory -Path $PythonRoot -Force | Out-Null
    New-Item -ItemType Directory -Path (Split-Path -Parent $InstallerLogPath) -Force | Out-Null
    $arguments = @(
        "/quiet",
        "/log", "`"$InstallerLogPath`"",
        "InstallAllUsers=0",
        "TargetDir=`"$PythonRoot`"",
        "Include_pip=1",
        "Include_launcher=0",
        "Include_test=0",
        "Include_doc=0",
        "Include_tcltk=0",
        "Shortcuts=0",
        "AssociateFiles=0",
        "PrependPath=0"
    )
    $process = Start-Process -FilePath $InstallerPath -ArgumentList $arguments -Wait -PassThru -WindowStyle Hidden
    return [int]$process.ExitCode
}

function Resolve-PinakesPythonRuntime {
    param(
        [Parameter(Mandatory = $true)][string]$Root,
        [Parameter(Mandatory = $true)]$Spec,
        [Parameter(Mandatory = $true)][string]$DownloadRoot,
        [Parameter(Mandatory = $true)][string]$LogRoot
    )

    $existing = Get-PinakesRuntimePython -Root $Root -Spec $Spec
    if ($null -ne $existing) {
        return [PSCustomObject]@{
            Path = $existing.Path
            Version = $existing.Version
            Selection = "private_runtime"
            BootstrapPath = $null
            InstallerExitCode = $null
        }
    }

    $bootstrap = Find-CompatibleBootstrapPython
    if ($null -ne $bootstrap) {
        $managed = New-PinakesManagedEnvironment -BootstrapPython $bootstrap -Root $Root -Spec $Spec
        return [PSCustomObject]@{
            Path = $managed.Path
            Version = $managed.Version
            Selection = "compatible_bootstrap_python"
            BootstrapPath = $bootstrap.Path
            InstallerExitCode = $null
        }
    }

    $installer = Get-CachedPythonInstaller -Root $Root -Spec $Spec -DownloadRoot $DownloadRoot
    $pythonRoot = Join-Path $Root $Spec.runtime.install_relative_path
    $installerLog = Join-Path $LogRoot "python-installer.log"
    Write-Host "Installing the private Pinakes Python runtime (no global PATH changes)..."
    $exitCode = Invoke-PrivatePythonInstaller -InstallerPath $installer -PythonRoot $pythonRoot -InstallerLogPath $installerLog
    $installed = Get-CompatiblePythonIdentity -Path (Join-Path $pythonRoot "python.exe")
    if ($exitCode -eq 0 -and $null -ne $installed) {
        return [PSCustomObject]@{
            Path = $installed.Path
            Version = $installed.Version
            Selection = "freshly_installed_private_python"
            BootstrapPath = $null
            InstallerExitCode = 0
        }
    }

    if ($exitCode -eq 1603) {
        $bootstrap = Find-CompatibleBootstrapPython
        if ($null -ne $bootstrap) {
            $managed = New-PinakesManagedEnvironment -BootstrapPython $bootstrap -Root $Root -Spec $Spec
            return [PSCustomObject]@{
                Path = $managed.Path
                Version = $managed.Version
                Selection = "compatible_bootstrap_python"
                BootstrapPath = $bootstrap.Path
                InstallerExitCode = 1603
            }
        }
        throw "Private Python installation returned Windows Installer code 1603, and no compatible 64-bit Python 3.12.x was found for recovery. The installer remains at $installer and its log remains at $installerLog."
    }
    if ($exitCode -eq 0) {
        throw "Private Python installation reported success, but no compatible runtime was found at $pythonRoot. The installer remains at $installer and its log remains at $installerLog."
    }
    throw "Private Python runtime installation failed with exit code $exitCode. The installer remains at $installer and its log remains at $installerLog."
}
