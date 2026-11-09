from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
BOOTSTRAP = ROOT / "deployment" / "python-bootstrap.ps1"
POWERSHELL = shutil.which("powershell.exe") or shutil.which("powershell")


def run_scenario(tmp_path: Path, body: str) -> dict[str, object]:
    if POWERSHELL is None:
        pytest.skip("Windows PowerShell is required for deployment bootstrap tests")
    bootstrap = str(BOOTSTRAP).replace("'", "''")
    script = tmp_path / "scenario.ps1"
    script.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        f". '{bootstrap}'\n"
        f"{body}\n",
        encoding="utf-8-sig",
    )
    completed = subprocess.run(
        [
            POWERSHELL,
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    output = [line for line in completed.stdout.splitlines() if line.strip()]
    assert output, completed.stderr
    return json.loads(output[-1])


SPEC = """
$spec = [PSCustomObject]@{
    runtime = [PSCustomObject]@{
        install_relative_path = '.pinakes/runtime/python'
        managed_environment_relative_path = '.pinakes/runtime/environment'
        installer_filename = 'python.exe'
        download_url = 'https://invalid.example/python.exe'
    }
    bundle = [PSCustomObject]@{ python_installer = 'bundle/python.exe' }
}
"""


def test_private_runtime_already_ready(tmp_path: Path) -> None:
    result = run_scenario(
        tmp_path,
        SPEC
        + r"""
function Get-PinakesRuntimePython {
    param($Root, $Spec)
    [PSCustomObject]@{ Path = 'C:\Pinakes\python.exe'; Version = '3.12.10'; Bits = 64; RuntimeKind = 'private' }
}
function Find-CompatibleBootstrapPython { throw 'system discovery must not run' }
function Get-CachedPythonInstaller { throw 'installer discovery must not run' }
$result = Resolve-PinakesPythonRuntime -Root 'C:\Pinakes' -Spec $spec -DownloadRoot 'C:\cache' -LogRoot 'C:\logs'
$result | ConvertTo-Json -Compress
""",
    )

    assert result["Selection"] == "private_runtime"
    assert result["Path"] == r"C:\Pinakes\python.exe"


def test_compatible_python_creates_managed_environment(tmp_path: Path) -> None:
    result = run_scenario(
        tmp_path,
        SPEC
        + r"""
function Get-PinakesRuntimePython { param($Root, $Spec); return $null }
function Find-CompatibleBootstrapPython {
    [PSCustomObject]@{ Path = 'C:\Users\user\Python312\python.exe'; Version = '3.12.0'; Bits = 64 }
}
function New-PinakesManagedEnvironment {
    param($BootstrapPython, $Root, $Spec)
    [PSCustomObject]@{ Path = 'C:\Pinakes\.pinakes\runtime\environment\Scripts\python.exe'; Version = '3.12.0'; Bits = 64 }
}
function Get-CachedPythonInstaller { throw 'installer discovery must not run' }
$result = Resolve-PinakesPythonRuntime -Root 'C:\Pinakes' -Spec $spec -DownloadRoot 'C:\cache' -LogRoot 'C:\logs'
$result | ConvertTo-Json -Compress
""",
    )

    assert result["Selection"] == "compatible_bootstrap_python"
    assert result["BootstrapPath"] == r"C:\Users\user\Python312\python.exe"
    assert result["Path"].endswith(r"environment\Scripts\python.exe")
    assert result["InstallerExitCode"] is None


def test_private_installer_success(tmp_path: Path) -> None:
    result = run_scenario(
        tmp_path,
        SPEC
        + r"""
function Get-PinakesRuntimePython { param($Root, $Spec); return $null }
function Find-CompatibleBootstrapPython { return $null }
function Get-CachedPythonInstaller { param($Root, $Spec, $DownloadRoot); return 'C:\cache\python.exe' }
function Invoke-PrivatePythonInstaller { param($InstallerPath, $PythonRoot, $InstallerLogPath); return 0 }
function Get-CompatiblePythonIdentity {
    param($Path)
    [PSCustomObject]@{ Path = $Path; Version = '3.12.10'; Bits = 64 }
}
$result = Resolve-PinakesPythonRuntime -Root 'C:\Pinakes' -Spec $spec -DownloadRoot 'C:\cache' -LogRoot 'C:\logs'
$result | ConvertTo-Json -Compress
""",
    )

    assert result["Selection"] == "freshly_installed_private_python"
    assert result["InstallerExitCode"] == 0
    assert result["Path"].endswith(r"runtime\python\python.exe")


def test_installer_1603_falls_back_to_compatible_python(tmp_path: Path) -> None:
    result = run_scenario(
        tmp_path,
        SPEC
        + r"""
$script:findCalls = 0
function Get-PinakesRuntimePython { param($Root, $Spec); return $null }
function Find-CompatibleBootstrapPython {
    $script:findCalls += 1
    if ($script:findCalls -eq 1) { return $null }
    [PSCustomObject]@{ Path = 'C:\Python312\python.exe'; Version = '3.12.0'; Bits = 64 }
}
function Get-CachedPythonInstaller { param($Root, $Spec, $DownloadRoot); return 'C:\cache\python.exe' }
function Invoke-PrivatePythonInstaller { param($InstallerPath, $PythonRoot, $InstallerLogPath); return 1603 }
function Get-CompatiblePythonIdentity { param($Path); return $null }
function New-PinakesManagedEnvironment {
    param($BootstrapPython, $Root, $Spec)
    [PSCustomObject]@{ Path = 'C:\Pinakes\.pinakes\runtime\environment\Scripts\python.exe'; Version = '3.12.0'; Bits = 64 }
}
$result = Resolve-PinakesPythonRuntime -Root 'C:\Pinakes' -Spec $spec -DownloadRoot 'C:\cache' -LogRoot 'C:\logs'
@{ Result = $result; FindCalls = $script:findCalls } | ConvertTo-Json -Depth 4 -Compress
""",
    )

    selected = result["Result"]
    assert isinstance(selected, dict)
    assert selected["Selection"] == "compatible_bootstrap_python"
    assert selected["InstallerExitCode"] == 1603
    assert result["FindCalls"] == 2


def test_installer_1603_without_compatible_python_is_diagnostic(
    tmp_path: Path,
) -> None:
    result = run_scenario(
        tmp_path,
        SPEC
        + r"""
function Get-PinakesRuntimePython { param($Root, $Spec); return $null }
function Find-CompatibleBootstrapPython { return $null }
function Get-CachedPythonInstaller { param($Root, $Spec, $DownloadRoot); return 'C:\cache\python.exe' }
function Invoke-PrivatePythonInstaller { param($InstallerPath, $PythonRoot, $InstallerLogPath); return 1603 }
function Get-CompatiblePythonIdentity { param($Path); return $null }
try {
    $null = Resolve-PinakesPythonRuntime -Root 'C:\Pinakes' -Spec $spec -DownloadRoot 'C:\cache' -LogRoot 'C:\logs'
    throw 'expected the recovery diagnostic'
}
catch {
    @{ Message = $_.Exception.Message } | ConvertTo-Json -Compress
}
""",
    )

    message = str(result["Message"])
    assert "1603" in message
    assert "no compatible 64-bit Python 3.12.x" in message
    assert r"C:\cache\python.exe" in message
    assert "python-installer.log" in message


def test_interrupted_setup_then_rerun_reuses_managed_runtime(tmp_path: Path) -> None:
    result = run_scenario(
        tmp_path,
        SPEC
        + r"""
$script:managedReady = $false
$script:findCalls = 0
function Get-PinakesRuntimePython {
    param($Root, $Spec)
    if ($script:managedReady) {
        return [PSCustomObject]@{ Path = 'C:\Pinakes\.pinakes\runtime\environment\Scripts\python.exe'; Version = '3.12.0'; Bits = 64; RuntimeKind = 'managed_environment' }
    }
    return $null
}
function Find-CompatibleBootstrapPython {
    $script:findCalls += 1
    [PSCustomObject]@{ Path = 'C:\Python312\python.exe'; Version = '3.12.0'; Bits = 64 }
}
function New-PinakesManagedEnvironment {
    param($BootstrapPython, $Root, $Spec)
    $script:managedReady = $true
    [PSCustomObject]@{ Path = 'C:\Pinakes\.pinakes\runtime\environment\Scripts\python.exe'; Version = '3.12.0'; Bits = 64 }
}
function Get-CachedPythonInstaller { throw 'installer discovery must not run' }
$first = Resolve-PinakesPythonRuntime -Root 'C:\Pinakes' -Spec $spec -DownloadRoot 'C:\cache' -LogRoot 'C:\logs'
$second = Resolve-PinakesPythonRuntime -Root 'C:\Pinakes' -Spec $spec -DownloadRoot 'C:\cache' -LogRoot 'C:\logs'
@{ First = $first.Selection; Second = $second.Selection; FindCalls = $script:findCalls } | ConvertTo-Json -Compress
""",
    )

    assert result == {
        "First": "compatible_bootstrap_python",
        "Second": "private_runtime",
        "FindCalls": 1,
    }


def test_cached_installer_is_not_downloaded_again(tmp_path: Path) -> None:
    download_root = tmp_path / "downloads"
    download_root.mkdir()
    cached = download_root / "python.exe"
    cached.write_bytes(b"cached-installer")
    root = str(tmp_path / "root").replace("'", "''")
    downloads = str(download_root).replace("'", "''")
    result = run_scenario(
        tmp_path,
        SPEC
        + rf"""
$script:downloadCalls = 0
function Assert-PythonInstallerSignature {{ param($Path) }}
function Invoke-PythonInstallerDownload {{
    param($DownloadUrl, $Destination)
    $script:downloadCalls += 1
    throw 'download must not run for a complete cached installer'
}}
$selected = Get-CachedPythonInstaller -Root '{root}' -Spec $spec -DownloadRoot '{downloads}'
@{{ Selected = $selected; DownloadCalls = $script:downloadCalls }} | ConvertTo-Json -Compress
""",
    )

    assert Path(str(result["Selected"])) == cached
    assert result["DownloadCalls"] == 0
