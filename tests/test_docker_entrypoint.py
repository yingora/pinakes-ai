from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from pinakes.config import APP_CONFIG_SCHEMA_VERSION, load_application_config


ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINT = ROOT / "deployment" / "docker_entrypoint.py"


def test_fresh_docker_configuration_uses_canonical_schema(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    state = tmp_path / "data"
    config_path = state / "app-config.json"
    vault.mkdir()

    environment = os.environ.copy()
    environment.update(
        {
            "PYTHONPATH": str(ROOT / "src"),
            "PINAKES_CONFIG": str(config_path),
            "PINAKES_RUNTIME_ROOT": str(state),
            "PINAKES_VAULT_PATH": str(vault),
            "OLLAMA_BASE_URL": "http://host.docker.internal:11434",
            "PINAKES_OLLAMA_MODEL": "qwen3.5:9b",
        }
    )
    completed = subprocess.run(
        [sys.executable, str(ENTRYPOINT), "--check"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == APP_CONFIG_SCHEMA_VERSION

    config = load_application_config(config_path)
    assert config.vault_path == vault.resolve()
    assert config.runtime_root == state.resolve()
    assert config.chunks_path == state.resolve() / "output" / "chunks.json"
    assert config.persist_dir == state.resolve() / ".pinakes" / "index"
    assert config.ollama_url == "http://host.docker.internal:11434"
    assert config.ollama_model == "qwen3.5:9b"
    assert config.integrated_candidate_retrieval_enabled is False
    assert config.coverage_enforcement_enabled is False
    assert list(vault.iterdir()) == []


def test_professor_compose_project_isolated_from_developer_volumes() -> None:
    compose = (ROOT / "compose.yaml").read_text(encoding="utf-8")

    assert compose.startswith("name: pinakes-professor\n")
    assert "source: pinakes_state" in compose
    assert "target: /data" in compose
    assert "source: pinakes_models" in compose
    assert "target: /models" in compose


def test_docker_preserves_research_switches_and_labels_demo(tmp_path, monkeypatch):
    import importlib.util
    from pinakes.config import ApplicationConfig, save_application_config
    spec = importlib.util.spec_from_file_location('docker_entrypoint', ENTRYPOINT)
    entrypoint = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entrypoint)
    vault = tmp_path / 'vault'
    vault.mkdir()
    runtime = tmp_path / 'state'
    config_path = runtime / 'config.json'
    save_application_config(ApplicationConfig(runtime_root=runtime,
        integrated_candidate_retrieval_enabled=True, coverage_enforcement_enabled=True), config_path)
    for key, value in {'PINAKES_CONFIG':str(config_path), 'PINAKES_RUNTIME_ROOT':str(runtime),
                       'PINAKES_VAULT_PATH':str(vault), 'PINAKES_VAULT_KIND':'demo'}.items():
        monkeypatch.setenv(key,value)
    entrypoint.prepare_configuration()
    config = load_application_config(config_path)
    assert config.vault_kind == 'demo'
    assert config.integrated_candidate_retrieval_enabled
    assert config.coverage_enforcement_enabled
