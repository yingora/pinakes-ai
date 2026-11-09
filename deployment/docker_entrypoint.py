"""Prepare isolated Docker configuration, then launch the requested command."""

from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

from pinakes.config import (
    ApplicationConfig,
    load_application_config,
    save_application_config,
)


def _environment_path(name: str, default: str) -> Path:
    value = os.environ.get(name, default).strip()
    if not value:
        raise ValueError(f"{name} cannot be empty")
    return Path(value).expanduser().resolve()


def prepare_configuration() -> Path:
    """Persist container paths and the accepted deployment configuration."""

    config_path = _environment_path("PINAKES_CONFIG", "/data/app-config.json")
    runtime_root = _environment_path("PINAKES_RUNTIME_ROOT", "/data")
    vault_path = _environment_path("PINAKES_VAULT_PATH", "/vault")
    ollama_url = os.environ.get(
        "OLLAMA_BASE_URL", "http://host.docker.internal:11434"
    ).strip()
    ollama_model = os.environ.get("PINAKES_OLLAMA_MODEL", "qwen3.5:4b").strip()

    if not vault_path.is_dir():
        raise ValueError(f"The mounted Vault directory does not exist: {vault_path}")
    if (
        vault_path == runtime_root
        or vault_path in runtime_root.parents
        or runtime_root in vault_path.parents
    ):
        raise ValueError("The Vault and writable runtime state must be separate paths")

    runtime_root.mkdir(parents=True, exist_ok=True)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    existing = (
        load_application_config(config_path)
        if config_path.exists()
        else ApplicationConfig(runtime_root=runtime_root)
    )
    config = replace(
        existing,
        vault_path=vault_path,
        vault_kind=os.environ.get("PINAKES_VAULT_KIND", existing.vault_kind).strip(),
        runtime_root=runtime_root,
        ollama_url=ollama_url,
        ollama_model=ollama_model,
    )
    return save_application_config(config, config_path)


def main(arguments: list[str]) -> int:
    try:
        config_path = prepare_configuration()
    except (OSError, TypeError, ValueError) as exc:
        print(f"Pinakes Docker configuration failed: {exc}", file=sys.stderr)
        return 2

    print(f"Pinakes Docker configuration ready: {config_path}", flush=True)
    if arguments == ["--check"]:
        return 0
    if not arguments:
        print("No container command was provided.", file=sys.stderr)
        return 2
    os.execvp(arguments[0], arguments)
    return 127


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
