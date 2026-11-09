from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from pinakes import deployment
from pinakes.application import (
    KnowledgeBaseState,
    KnowledgeBaseStatus,
    LocalModelState,
    LocalModelStatus,
)
from pinakes.config import (
    ApplicationConfig,
    load_application_config,
    save_application_config,
)
from pinakes.deployment import DeploymentState


ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "deployment" / "pinakes-deployment.json"
POWERSHELL = shutil.which("powershell.exe") or shutil.which("powershell")


def model_status(state: LocalModelState) -> LocalModelStatus:
    return LocalModelStatus(state, state.value, f"detail:{state.value}")


def run_installer_function_scenario(tmp_path: Path, body: str) -> dict[str, object]:
    if POWERSHELL is None:
        pytest.skip("Windows PowerShell is required for deployment script tests")
    installer = str(ROOT / "deployment" / "install-pinakes.ps1").replace("'", "''")
    driver = tmp_path / "installer-function-scenario.ps1"
    driver.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        "$tokens = $null\n"
        "$errors = $null\n"
        f"$ast = [System.Management.Automation.Language.Parser]::ParseFile('{installer}', [ref]$tokens, [ref]$errors)\n"
        "$functionAst = $ast.Find({ param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Start-OllamaAndWait' }, $true)\n"
        "Invoke-Expression $functionAst.Extent.Text\n"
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
            str(driver),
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


def ready_status() -> deployment.DeploymentStatus:
    return deployment.DeploymentStatus(
        DeploymentState.READY,
        "ready",
        "ready",
        {
            "application": True,
            "ollama": True,
            "local_model": True,
            "embedding": True,
            "reranker": True,
            "knowledge_base": True,
            "offline_policy": True,
        },
    )


class FakeStreamlitProcess:
    def __init__(self, pid: int = 4321) -> None:
        self.pid = pid
        self.returncode: int | None = None
        self.terminated = False

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True


def prepare_launch_test(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
) -> None:
    config = ApplicationConfig(runtime_root=root)
    monkeypatch.setattr(deployment, "_load_deployment_config", lambda path: config)
    monkeypatch.setattr(deployment, "configure_logging", lambda path: None)
    monkeypatch.setattr(deployment, "apply_model_environment", lambda *args, **kwargs: None)
    monkeypatch.setattr(deployment, "start_ollama_if_available", lambda value: True)
    monkeypatch.setattr(deployment, "check_readiness", lambda *args, **kwargs: ready_status())
    monkeypatch.setattr(deployment, "_print_ready_checks", lambda status: None)
    # Fake child PIDs must never probe unrelated processes on the CI host.
    monkeypatch.setattr(deployment, "_process_fingerprint", lambda pid: None)
    monkeypatch.setattr(deployment.time, "sleep", lambda seconds: None)


class FakeApplication:
    knowledge = KnowledgeBaseStatus(
        KnowledgeBaseState.UNCONFIGURED,
        "unconfigured",
        "No Vault path is configured.",
    )

    def __init__(self, config: ApplicationConfig, **_: object) -> None:
        self.config = config

    def ensure_knowledge_base_ready(self, **_: object) -> KnowledgeBaseStatus:
        return self.knowledge


@pytest.fixture
def ready_prerequisites(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    FakeApplication.knowledge = KnowledgeBaseStatus(
        KnowledgeBaseState.UNCONFIGURED,
        "unconfigured",
        "No Vault path is configured.",
    )
    monkeypatch.setattr(
        deployment,
        "check_local_model",
        lambda config: model_status(LocalModelState.READY),
    )
    monkeypatch.setattr(deployment, "embedding_asset_ready", lambda config: True)
    monkeypatch.setattr(deployment, "reranker_asset_ready", lambda config: True)
    monkeypatch.setattr(deployment, "PinakesApplication", FakeApplication)


def test_deployment_spec_matches_canonical_defaults_and_runtime() -> None:
    spec = deployment.load_deployment_spec(ROOT, SPEC_PATH)

    assert spec["application"]["name"] == "Pinakes AI"
    assert spec["runtime"]["python_version"] == "3.12.10"
    assert (
        spec["runtime"]["managed_environment_relative_path"]
        == ".pinakes/runtime/environment"
    )
    assert spec["runtime"]["administrator_required"] is False
    assert spec["models"]["embedding"]["id"] == deployment.DEFAULT_EMBEDDING_MODEL
    assert spec["models"]["reranker"]["id"] == deployment.DEFAULT_RERANKER_MODEL
    assert spec["models"]["local_llm"]["id"] == deployment.DEFAULT_OLLAMA_MODEL
    assert spec["ollama"]["local_url"] == deployment.DEFAULT_OLLAMA_URL
    assert spec["network"]["normal_operation_requires_internet"] is False


def test_deployment_spec_rejects_default_drift(tmp_path: Path) -> None:
    payload = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    payload["models"]["embedding"]["id"] = "different/model"
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="canonical defaults"):
        deployment.load_deployment_spec(ROOT, path)


def test_fresh_machine_without_config_reports_vault_setup(
    tmp_path: Path,
    ready_prerequisites: None,
) -> None:
    status = deployment.check_readiness(tmp_path / ".pinakes" / "app-config.json")

    assert status.state is DeploymentState.VAULT_NOT_CONFIGURED
    assert status.checks == {
        "application": True,
        "ollama": True,
        "local_model": True,
        "embedding": True,
        "reranker": True,
        "knowledge_base": False,
        "offline_policy": True,
    }


def test_ollama_missing_and_installed_but_stopped_are_distinct(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        deployment,
        "check_local_model",
        lambda config: model_status(LocalModelState.OLLAMA_UNAVAILABLE),
    )
    monkeypatch.setattr(deployment, "resolve_ollama_executable", lambda: None)

    missing = deployment.check_readiness(tmp_path / ".pinakes" / "app-config.json")
    assert missing.state is DeploymentState.OLLAMA_MISSING

    monkeypatch.setattr(
        deployment,
        "resolve_ollama_executable",
        lambda: tmp_path / "Ollama" / "ollama.exe",
    )
    stopped = deployment.check_readiness(tmp_path / ".pinakes" / "app-config.json")
    assert stopped.state is DeploymentState.OLLAMA_NOT_RUNNING


def test_missing_llm_embedding_and_reranker_states(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / ".pinakes" / "app-config.json"
    monkeypatch.setattr(
        deployment,
        "check_local_model",
        lambda config: model_status(LocalModelState.MODEL_MISSING),
    )
    assert deployment.check_readiness(config_path).state is DeploymentState.LLM_MISSING

    monkeypatch.setattr(
        deployment,
        "check_local_model",
        lambda config: model_status(LocalModelState.READY),
    )
    monkeypatch.setattr(deployment, "embedding_asset_ready", lambda config: False)
    assert (
        deployment.check_readiness(config_path).state
        is DeploymentState.EMBEDDING_ASSET_MISSING
    )

    monkeypatch.setattr(deployment, "embedding_asset_ready", lambda config: True)
    monkeypatch.setattr(deployment, "reranker_asset_ready", lambda config: False)
    assert (
        deployment.check_readiness(config_path).state
        is DeploymentState.RERANKER_ASSET_MISSING
    )


@pytest.mark.parametrize(
    ("knowledge_state", "deployment_state"),
    [
        (KnowledgeBaseState.VAULT_MISSING, DeploymentState.VAULT_MISSING),
        (
            KnowledgeBaseState.INITIAL_SETUP_REQUIRED,
            DeploymentState.INITIAL_INDEX_REQUIRED,
        ),
        (
            KnowledgeBaseState.MAINTENANCE_REQUIRED,
            DeploymentState.INDEX_MAINTENANCE_REQUIRED,
        ),
        (KnowledgeBaseState.RECOVERY_REQUIRED, DeploymentState.RECOVERY_REQUIRED),
    ],
)
def test_knowledge_states_are_not_collapsed(
    tmp_path: Path,
    ready_prerequisites: None,
    knowledge_state: KnowledgeBaseState,
    deployment_state: DeploymentState,
) -> None:
    FakeApplication.knowledge = KnowledgeBaseStatus(
        knowledge_state,
        "user",
        f"detail:{knowledge_state.value}",
    )

    status = deployment.check_readiness(tmp_path / ".pinakes" / "app-config.json")

    assert status.state is deployment_state
    assert status.detail == f"detail:{knowledge_state.value}"


def test_ready_and_second_launch_report_unchanged_zero_embeddings(
    tmp_path: Path,
    ready_prerequisites: None,
) -> None:
    report = SimpleNamespace(embedded_chunks=0)
    FakeApplication.knowledge = KnowledgeBaseStatus(
        KnowledgeBaseState.READY,
        "ready",
        "Embedded chunks: 0",
        report,  # type: ignore[arg-type]
    )
    path = tmp_path / ".pinakes" / "app-config.json"

    first = deployment.check_readiness(path)
    second = deployment.check_readiness(path)

    assert first.state is DeploymentState.READY
    assert second.state is DeploymentState.READY
    assert first.embedded_chunks == second.embedded_chunks == 0


def test_model_asset_probe_is_strictly_local(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    for name in ("config.json", "model.safetensors", "tokenizer.json", "modules.json"):
        (snapshot / name).write_text("{}", encoding="utf-8")
    seen: list[dict[str, object]] = []

    def fake_snapshot_download(**kwargs: object) -> str:
        seen.append(kwargs)
        return str(snapshot)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    config = ApplicationConfig(runtime_root=tmp_path)

    assert deployment.embedding_asset_ready(config)
    assert deployment.reranker_asset_ready(config)
    assert all(call["local_files_only"] is True for call in seen)
    assert all(call["cache_dir"] == str(config.model_cache_dir) for call in seen)


def test_paths_with_spaces_and_non_ascii_round_trip(tmp_path: Path) -> None:
    root = tmp_path / "Pinakes 安装 folder"
    vault = tmp_path / "实验 Vault"
    vault.mkdir(parents=True)
    config_path = root / ".pinakes" / "app-config.json"

    saved = deployment.save_vault_configuration(
        root,
        config_path,
        vault,
        vault_kind="laboratory",
    )
    loaded = load_application_config(config_path)

    assert loaded == saved
    assert loaded.runtime_root == root.resolve()
    assert loaded.vault_path == vault.resolve()
    assert loaded.model_cache_dir == root.resolve() / ".pinakes" / "models" / "huggingface"


def test_vault_setup_preserves_existing_application_settings(tmp_path: Path) -> None:
    root = tmp_path / "install"
    old_vault = tmp_path / "old"
    new_vault = tmp_path / "new"
    old_vault.mkdir()
    new_vault.mkdir()
    config_path = root / ".pinakes" / "app-config.json"
    save_application_config(
        ApplicationConfig(
            vault_path=old_vault,
            runtime_root=root,
            top_k=7,
            ollama_model="administrator-selected:local",
        ),
        config_path,
    )

    deployment.save_vault_configuration(
        root,
        config_path,
        new_vault,
        vault_kind="laboratory",
    )
    loaded = load_application_config(config_path)

    assert loaded.vault_path == new_vault.resolve()
    assert loaded.top_k == 7
    assert loaded.ollama_model == "administrator-selected:local"


def test_setup_ollama_api_already_healthy_does_not_start_process(
    tmp_path: Path,
) -> None:
    result = run_installer_function_scenario(
        tmp_path,
        r"""
$script:apiCalls = 0
$script:startCalls = 0
function Test-OllamaApi { $script:apiCalls += 1; return $true }
function Test-OllamaProcessRunning { throw 'process discovery must not run' }
function Start-Process { $script:startCalls += 1; throw 'start must not run' }
function Start-Sleep { throw 'sleep must not run' }
Start-OllamaAndWait -Executable 'C:\Ollama\ollama.exe' -Attempts 2 -DelayMilliseconds 1
@{ ApiCalls = $script:apiCalls; StartCalls = $script:startCalls } | ConvertTo-Json -Compress
""",
    )

    assert result == {"ApiCalls": 1, "StartCalls": 0}


def test_setup_reuses_slow_ollama_process_until_api_is_healthy(
    tmp_path: Path,
) -> None:
    result = run_installer_function_scenario(
        tmp_path,
        r"""
$script:apiCalls = 0
$script:startCalls = 0
$script:sleepCalls = 0
function Test-OllamaApi {
    $script:apiCalls += 1
    return $script:apiCalls -ge 3
}
function Test-OllamaProcessRunning { return $true }
function Start-Process { $script:startCalls += 1; throw 'duplicate server must not start' }
function Start-Sleep { param($Milliseconds); $script:sleepCalls += 1 }
Start-OllamaAndWait -Executable 'C:\Ollama\ollama.exe' -Attempts 5 -DelayMilliseconds 1
@{ ApiCalls = $script:apiCalls; StartCalls = $script:startCalls; SleepCalls = $script:sleepCalls } | ConvertTo-Json -Compress
""",
    )

    assert result == {"ApiCalls": 3, "StartCalls": 0, "SleepCalls": 2}


def test_setup_reports_genuine_ollama_readiness_failure_after_final_probe(
    tmp_path: Path,
) -> None:
    result = run_installer_function_scenario(
        tmp_path,
        r"""
$script:Spec = [PSCustomObject]@{ ollama = [PSCustomObject]@{ local_url = 'http://localhost:11434' } }
$script:apiCalls = 0
$script:startCalls = 0
function Test-OllamaApi { $script:apiCalls += 1; return $false }
function Test-OllamaProcessRunning { return $true }
function Start-Process { $script:startCalls += 1; throw 'duplicate server must not start' }
function Start-Sleep { param($Milliseconds) }
function Stop-Setup { param($Message); throw $Message }
try {
    Start-OllamaAndWait -Executable 'C:\Ollama\ollama.exe' -Attempts 2 -DelayMilliseconds 1
    throw 'expected readiness failure'
}
catch {
    @{ ApiCalls = $script:apiCalls; StartCalls = $script:startCalls; Message = $_.Exception.Message } | ConvertTo-Json -Compress
}
""",
    )

    assert result["ApiCalls"] == 4
    assert result["StartCalls"] == 0
    assert "http://localhost:11434" in str(result["Message"])
    assert "remained unavailable" in str(result["Message"])


def test_daily_ollama_reuses_existing_process_during_delayed_startup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    states = iter(
        (
            model_status(LocalModelState.OLLAMA_UNAVAILABLE),
            model_status(LocalModelState.OLLAMA_UNAVAILABLE),
            model_status(LocalModelState.READY),
        )
    )
    monkeypatch.setattr(deployment, "check_local_model", lambda config: next(states))
    monkeypatch.setattr(
        deployment,
        "resolve_ollama_executable",
        lambda: tmp_path / "ollama.exe",
    )
    monkeypatch.setattr(deployment, "_ollama_process_running", lambda: True)
    monkeypatch.setattr(deployment.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(
        deployment.subprocess,
        "Popen",
        lambda *args, **kwargs: pytest.fail("must not start duplicate Ollama"),
    )

    assert deployment.start_ollama_if_available(ApplicationConfig(runtime_root=tmp_path))


def test_qwen_inventory_guard_prevents_repeated_pull() -> None:
    installer = (ROOT / "deployment" / "install-pinakes.ps1").read_text(
        encoding="utf-8"
    )
    guard_position = installer.index("if (-not (Test-OllamaModel -Model $llm)) {")
    pull_position = installer.index("& $ollamaExe pull $llm")
    available_position = installer.index(
        'Write-Host "Required local language model already available."'
    )

    assert guard_position < pull_position < available_position
    assert installer.count("& $ollamaExe pull $llm") == 1
    assert 'Write-Host "Required local language model already available."' in installer
    assert 'elseif ($ollamaApiReady) {' in installer
    assert 'Write-Host "Ollama local API already ready."' in installer
    assert "[int]$Attempts = 120" in installer
    assert "# One last real probe avoids reporting failure on the poll boundary." in installer


@pytest.mark.parametrize("fingerprint", [None, 123456])
def test_streamlit_launches_once_when_port_is_free(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fingerprint: int | None,
) -> None:
    root = tmp_path / "Pinakes"
    prepare_launch_test(monkeypatch, root)
    process = FakeStreamlitProcess()
    monkeypatch.setattr(deployment, "_process_fingerprint", lambda pid: fingerprint)
    commands: list[list[str]] = []
    monkeypatch.setattr(deployment, "_port_in_use", lambda port: False)
    monkeypatch.setattr(deployment, "_port_owner_pid", lambda port: None)
    monkeypatch.setattr(deployment, "_url_ready", lambda url: True)
    monkeypatch.setattr(
        deployment.subprocess,
        "Popen",
        lambda command, **kwargs: commands.append(command) or process,
    )
    monkeypatch.setattr(deployment.webbrowser, "open", lambda url: True)

    result = deployment.launch_pinakes(
        root,
        root / ".pinakes" / "app-config.json",
        port=8501,
    )

    assert result == 0
    assert len(commands) == 1
    assert "--server.address=127.0.0.1" in commands[0]
    assert "--server.port=8501" in commands[0]
    record = json.loads(deployment._pid_path(root).read_text(encoding="utf-8"))
    expected = {
        "schema_version": 1,
        "pid": process.pid,
        "root": str(root.resolve()),
        "port": 8501,
    }
    if fingerprint is not None:
        expected["process_fingerprint"] = fingerprint
    assert record == expected


def test_managed_pinakes_on_port_is_reused_without_duplicate_launch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "Pinakes"
    prepare_launch_test(monkeypatch, root)
    record = deployment._ManagedProcess(1234, root.resolve(), 8501)
    pid_path = deployment._pid_path(root)
    pid_path.parent.mkdir(parents=True)
    pid_path.write_text(f"{record.pid}\n", encoding="ascii")
    command = f'python -m streamlit run "{root / "streamlit_app.py"}" --server.port=8501'
    opened: list[str] = []
    monkeypatch.setattr(deployment, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(deployment, "_port_owner_pid", lambda port: record.pid)
    monkeypatch.setattr(deployment, "_process_command_line", lambda pid: command)
    monkeypatch.setattr(deployment, "_url_ready", lambda url: True)
    monkeypatch.setattr(
        deployment.subprocess,
        "Popen",
        lambda *args, **kwargs: pytest.fail("duplicate Streamlit must not start"),
    )
    monkeypatch.setattr(deployment.webbrowser, "open", lambda url: opened.append(url))

    result = deployment.launch_pinakes(
        root,
        root / ".pinakes" / "app-config.json",
        port=8501,
    )

    assert result == 0
    assert opened == ["http://localhost:8501"]


def test_unrelated_port_owner_is_not_terminated_and_has_clear_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "Pinakes"
    prepare_launch_test(monkeypatch, root)
    record = deployment._ManagedProcess(9876, root.resolve(), 8501)
    deployment._write_managed_process(deployment._pid_path(root), record)
    monkeypatch.setattr(deployment, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(
        deployment,
        "_process_command_line",
        lambda pid: "unrelated-server.exe --port=8501",
    )
    monkeypatch.setattr(deployment, "_port_in_use", lambda port: True)
    monkeypatch.setattr(deployment, "_port_owner_pid", lambda port: 5555)
    monkeypatch.setattr(deployment, "_is_descendant", lambda pid, parent: False)
    monkeypatch.setattr(
        deployment,
        "_process_matches_installation",
        lambda *args, **kwargs: False,
    )
    monkeypatch.setattr(
        deployment,
        "_terminate_managed_process",
        lambda *args, **kwargs: pytest.fail("unrelated process must not be terminated"),
    )
    monkeypatch.setattr(
        deployment.subprocess,
        "Popen",
        lambda *args, **kwargs: pytest.fail("Streamlit must not launch onto occupied port"),
    )

    result = deployment.launch_pinakes(
        root,
        root / ".pinakes" / "app-config.json",
        port=8501,
    )

    assert result == 2
    error = capsys.readouterr().err
    assert "owned by another application" in error
    assert "Pinakes did not stop it" in error


def test_second_launch_reuses_first_managed_instance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "Pinakes"
    prepare_launch_test(monkeypatch, root)
    process = FakeStreamlitProcess(pid=2468)
    popen_calls = 0

    def fake_popen(command: list[str], **kwargs: object) -> FakeStreamlitProcess:
        nonlocal popen_calls
        popen_calls += 1
        return process

    monkeypatch.setattr(deployment, "_port_in_use", lambda port: False)
    monkeypatch.setattr(deployment, "_port_owner_pid", lambda port: process.pid)
    monkeypatch.setattr(deployment, "_url_ready", lambda url: True)
    monkeypatch.setattr(deployment, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(deployment, "_process_fingerprint", lambda pid: 123456)
    monkeypatch.setattr(
        deployment,
        "_process_command_line",
        lambda pid: pytest.fail("fingerprinted process must not need command-line access"),
    )
    monkeypatch.setattr(deployment.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(deployment.webbrowser, "open", lambda url: True)
    config_path = root / ".pinakes" / "app-config.json"

    first = deployment.launch_pinakes(root, config_path, port=8501)
    second = deployment.launch_pinakes(root, config_path, port=8501)

    assert first == second == 0
    assert popen_calls == 1


def test_stop_pinakes_does_not_terminate_unrelated_recorded_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "Pinakes"
    record = deployment._ManagedProcess(1357, root.resolve(), 8501)
    deployment._write_managed_process(deployment._pid_path(root), record)
    monkeypatch.setattr(deployment, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(
        deployment,
        "_process_command_line",
        lambda pid: "unrelated-server.exe --port=8501",
    )
    monkeypatch.setattr(deployment, "_port_owner_pid", lambda port: 9999)
    monkeypatch.setattr(deployment, "_is_descendant", lambda pid, parent: False)
    monkeypatch.setattr(
        deployment,
        "_process_matches_installation",
        lambda *args, **kwargs: False,
    )
    monkeypatch.setattr(
        deployment,
        "_terminate_managed_process",
        lambda *args, **kwargs: pytest.fail("unrelated process must not be terminated"),
    )

    result = deployment.stop_pinakes(root)

    assert result == 0
    assert "Pinakes is not running" in capsys.readouterr().out
    assert not deployment._pid_path(root).exists()


def test_windows_pid_alive_uses_native_fingerprint_not_os_kill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class WindowsOS:
        name = "nt"

        def __getattr__(self, name):
            return getattr(__import__("os"), name)

    monkeypatch.setattr(deployment, "os", WindowsOS())
    monkeypatch.setattr(deployment, "_process_fingerprint", lambda pid: 123456)
    monkeypatch.setattr(
        deployment.os,
        "kill",
        lambda *args: pytest.fail("Windows liveness must not call os.kill(pid, 0)"),
    )

    assert deployment._pid_alive(47748)

    monkeypatch.setattr(deployment, "_process_fingerprint", lambda pid: None)
    assert not deployment._pid_alive(47748)


def test_stop_accepts_alive_recorded_pinakes_owner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "Pinakes"
    record = deployment._ManagedProcess(
        100,
        root.resolve(),
        8501,
        1001,
        100,
        1001,
    )
    pid_path = deployment._pid_path(root)
    deployment._write_managed_process(pid_path, record)
    stopped: list[int | None] = []
    monkeypatch.setattr(deployment, "_process_fingerprint", lambda pid: 1001)
    monkeypatch.setattr(deployment, "_port_owner_pid", lambda port: 100)
    monkeypatch.setattr(
        deployment,
        "_terminate_managed_process",
        lambda process, **kwargs: stopped.append(kwargs["streamlit_pid"]) or True,
    )

    assert deployment.stop_pinakes(root) == 0
    assert stopped == [100]
    assert not pid_path.exists()


def test_recorded_parent_resolves_verified_streamlit_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class WindowsOS:
        name = "nt"

        def __getattr__(self, name):
            return getattr(__import__("os"), name)

    monkeypatch.setattr(deployment, "os", WindowsOS())
    root = tmp_path / "Pinakes"
    record = deployment._ManagedProcess(47748, root.resolve(), 8501, 111)
    monkeypatch.setattr(
        deployment,
        "_process_fingerprint",
        lambda pid: {47748: 111, 52592: 222}.get(pid),
    )
    monkeypatch.setattr(deployment, "_port_owner_pid", lambda port: 52592)
    monkeypatch.setattr(
        deployment,
        "_is_descendant",
        lambda pid, parent: (pid, parent) == (52592, 47748),
    )

    assert deployment._resolve_streamlit_pid(record, root=root) == 52592
    refreshed = deployment._refresh_streamlit_owner(record, root=root)
    assert refreshed.streamlit_pid == 52592
    assert refreshed.streamlit_fingerprint == 222


def test_dead_legacy_parent_can_resolve_verified_managed_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "Pinakes"
    record = deployment._ManagedProcess(47748, root.resolve(), 8501)
    monkeypatch.setattr(deployment, "_pid_alive", lambda pid: pid == 52592)
    monkeypatch.setattr(deployment, "_port_owner_pid", lambda port: 52592)
    monkeypatch.setattr(
        deployment,
        "_is_descendant",
        lambda pid, parent: (pid, parent) == (52592, 47748),
    )
    monkeypatch.setattr(
        deployment,
        "_process_matches_installation",
        lambda pid, **kwargs: False,
    )
    monkeypatch.setattr(deployment, "_process_name", lambda pid: "python")
    monkeypatch.setattr(deployment, "_url_ready", lambda url: True)

    assert deployment._resolve_streamlit_pid(record, root=root) == 52592


def test_stale_pid_record_is_cleaned_without_termination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "Pinakes"
    pid_path = deployment._pid_path(root)
    deployment._write_managed_process(
        pid_path,
        deployment._ManagedProcess(47748, root.resolve(), 8501, 111),
    )
    monkeypatch.setattr(deployment, "_process_fingerprint", lambda pid: None)
    monkeypatch.setattr(deployment, "_port_owner_pid", lambda port: None)
    monkeypatch.setattr(
        deployment,
        "_terminate_managed_process",
        lambda *args, **kwargs: pytest.fail("stale PID must not be terminated"),
    )

    assert deployment.stop_pinakes(root) == 0
    assert "Pinakes is not running" in capsys.readouterr().out
    assert not pid_path.exists()


def test_verified_windows_tree_stop_waits_for_streamlit_port_release(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class WindowsOS:
        name = "nt"

        def __getattr__(self, name):
            return getattr(__import__("os"), name)

    monkeypatch.setattr(deployment, "os", WindowsOS())
    root = tmp_path / "Pinakes"
    record = deployment._ManagedProcess(47748, root.resolve(), 8501, 111)
    alive = {47748: True, 52592: True}
    owners = iter((52592, None))
    commands: list[list[str]] = []
    sleeps: list[float] = []
    monkeypatch.setattr(deployment, "_managed_process_owned", lambda *args, **kwargs: True)
    monkeypatch.setattr(deployment, "_is_descendant", lambda pid, parent: True)
    monkeypatch.setattr(deployment, "_pid_alive", lambda pid: alive.get(pid, False))
    monkeypatch.setattr(deployment, "_port_owner_pid", lambda port: next(owners))
    monkeypatch.setattr(deployment, "_port_in_use", lambda port: False)
    monkeypatch.setattr(deployment.time, "sleep", lambda seconds: sleeps.append(seconds))

    def fake_run(command: list[str], **kwargs: object) -> SimpleNamespace:
        commands.append(command)
        alive[47748] = False
        alive[52592] = False
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(deployment.subprocess, "run", fake_run)

    assert deployment._terminate_managed_process(
        record,
        root=root,
        port=8501,
        streamlit_pid=52592,
    )
    assert commands == [["taskkill", "/PID", "47748", "/T"]]
    assert sleeps == [0.25]
    assert all("ollama" not in argument.casefold() for argument in commands[0])


def test_stop_is_idempotent_and_removes_managed_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "Pinakes"
    pid_path = deployment._pid_path(root)
    record = deployment._ManagedProcess(100, root.resolve(), 8501, 101, 200, 202)
    deployment._write_managed_process(pid_path, record)
    monkeypatch.setattr(deployment, "_port_owner_pid", lambda port: 200)
    monkeypatch.setattr(
        deployment,
        "_process_fingerprint",
        lambda pid: {100: 101, 200: 202}.get(pid),
    )
    monkeypatch.setattr(
        deployment,
        "_terminate_managed_process",
        lambda *args, **kwargs: True,
    )

    first = deployment.stop_pinakes(root)
    second = deployment.stop_pinakes(root)

    assert first == second == 0
    assert not pid_path.exists()
    output = capsys.readouterr().out
    assert "Pinakes stopped. Ollama was left running." in output
    assert "Pinakes is not running." in output


def test_daily_launcher_enforces_offline_and_never_pulls_models() -> None:
    start = (ROOT / "deployment" / "start-pinakes.ps1").read_text(encoding="utf-8")
    stop = (ROOT / "deployment" / "stop-pinakes.ps1").read_text(encoding="utf-8")
    installer = (ROOT / "deployment" / "install-pinakes.ps1").read_text(encoding="utf-8")
    bootstrap = (ROOT / "deployment" / "python-bootstrap.ps1").read_text(
        encoding="utf-8"
    )
    production = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (ROOT / "src" / "pinakes").glob("*.py")
    )

    assert '$env:PINAKES_OFFLINE = "1"' in start
    assert '$env:HF_HUB_OFFLINE = "1"' in start
    assert '$env:TRANSFORMERS_OFFLINE = "1"' in start
    assert " pull " not in start.casefold()
    assert "pull $llm" in installer
    assert "Get-PinakesRuntimePython" in start
    assert "Get-PinakesRuntimePython" in stop
    assert "Find-CompatibleBootstrapPython" not in start
    assert "Find-CompatibleBootstrapPython" not in stop
    assert "Python selection: private runtime" in installer
    assert "Python selection: compatible bootstrap Python" in installer
    assert "Python selection: freshly installed private Python" in installer
    assert '"-m", "venv"' in bootstrap
    assert '"-m", "pip", "install"' in installer
    assert "C:\\Projects\\pinakes-ai" not in production
    assert "C:\\Projects\\pinakes-test" not in production
