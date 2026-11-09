"""Windows-first setup, readiness, and launcher services for Pinakes.

The deployment layer prepares local dependencies and then delegates knowledge
maintenance and answering to :class:`pinakes.application.PinakesApplication`.
It deliberately contains no second indexing or retrieval implementation.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from dataclasses import asdict, dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, Sequence

from pinakes.application import (
    KnowledgeBaseState,
    LocalModelState,
    LocalModelStatus,
    PinakesApplication,
    check_local_model,
)
from pinakes.config import (
    ApplicationConfig,
    load_application_config,
    save_application_config,
)
from pinakes.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    MODEL_CACHE_ENVIRONMENT_VARIABLE,
    OFFLINE_ENVIRONMENT_VARIABLE,
    SentenceTransformerEmbeddingProvider,
)
from pinakes.llm import DEFAULT_OLLAMA_MODEL, DEFAULT_OLLAMA_URL
from pinakes.reranking import (
    DEFAULT_RERANKER_MODEL,
    SentenceTransformerCrossEncoderReranker,
)


LOGGER = logging.getLogger("pinakes.deployment")
DEPLOYMENT_SPEC_RELATIVE_PATH = Path("deployment/pinakes-deployment.json")
DEFAULT_STREAMLIT_PORT = 8501


class DeploymentState(str, Enum):
    APP_NOT_PREPARED = "app_not_prepared"
    OLLAMA_MISSING = "ollama_missing"
    OLLAMA_NOT_RUNNING = "ollama_not_running"
    LLM_MISSING = "llm_missing"
    EMBEDDING_ASSET_MISSING = "embedding_asset_missing"
    RERANKER_ASSET_MISSING = "reranker_asset_missing"
    VAULT_NOT_CONFIGURED = "vault_not_configured"
    VAULT_MISSING = "vault_missing"
    INITIAL_INDEX_REQUIRED = "initial_index_required"
    INDEX_MAINTENANCE_REQUIRED = "index_maintenance_required"
    RECOVERY_REQUIRED = "recovery_required"
    READY = "ready"
    ERROR = "error"


@dataclass(frozen=True)
class DeploymentStatus:
    state: DeploymentState
    user_message: str
    detail: str
    checks: dict[str, bool]
    embedded_chunks: int | None = None

    @property
    def ready(self) -> bool:
        return self.state is DeploymentState.READY

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["state"] = self.state.value
        payload["ready"] = self.ready
        return payload


def load_deployment_spec(root: Path, path: Path | None = None) -> dict[str, Any]:
    spec_path = (path or root / DEPLOYMENT_SPEC_RELATIVE_PATH).resolve()
    try:
        value = json.loads(spec_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not load deployment specification: {exc}") from exc
    if not isinstance(value, dict) or value.get("schema_version") != "1":
        raise ValueError("Unsupported deployment specification")
    _require_spec_defaults(value)
    return value


def _require_spec_defaults(spec: dict[str, Any]) -> None:
    try:
        models = spec["models"]
        ollama = spec["ollama"]
        expected = {
            "embedding": (models["embedding"]["id"], DEFAULT_EMBEDDING_MODEL),
            "reranker": (models["reranker"]["id"], DEFAULT_RERANKER_MODEL),
            "local LLM": (models["local_llm"]["id"], DEFAULT_OLLAMA_MODEL),
            "Ollama URL": (ollama["local_url"], DEFAULT_OLLAMA_URL),
        }
    except (KeyError, TypeError) as exc:
        raise ValueError("Deployment specification is missing required fields") from exc
    mismatches = [label for label, pair in expected.items() if pair[0] != pair[1]]
    if mismatches:
        raise ValueError(
            "Deployment specification differs from canonical defaults: "
            + ", ".join(mismatches)
        )


def configure_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    for handler in tuple(LOGGER.handlers):
        handler.close()
        LOGGER.removeHandler(handler)
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False


def apply_model_environment(config: ApplicationConfig, *, offline: bool) -> None:
    cache = str(config.model_cache_dir)
    os.environ[MODEL_CACHE_ENVIRONMENT_VARIABLE] = cache
    os.environ["HF_HOME"] = cache
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["ANONYMIZED_TELEMETRY"] = "False"
    os.environ["NO_PROXY"] = "localhost,127.0.0.1,::1"
    if offline:
        os.environ[OFFLINE_ENVIRONMENT_VARIABLE] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    else:
        os.environ.pop(OFFLINE_ENVIRONMENT_VARIABLE, None)
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)


def is_local_ollama_url(value: str) -> bool:
    parsed = urllib.parse.urlparse(value)
    return (
        parsed.scheme == "http"
        and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        and parsed.port == 11434
    )


def resolve_ollama_executable() -> Path | None:
    configured = os.environ.get("OLLAMA_EXECUTABLE")
    candidates: list[Path] = []
    if configured:
        candidates.append(Path(configured).expanduser())
    located = shutil.which("ollama")
    if located:
        candidates.append(Path(located))
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        base = Path(local_app_data)
        candidates.extend(
            (
                base / "Programs" / "Ollama" / "ollama.exe",
                base / "Ollama" / "ollama.exe",
            )
        )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def _model_snapshot_path(model_id: str, cache_dir: Path) -> Path | None:
    try:
        from huggingface_hub import snapshot_download

        resolved = snapshot_download(
            repo_id=model_id,
            cache_dir=str(cache_dir),
            local_files_only=True,
        )
    except (ImportError, OSError, RuntimeError, ValueError):
        return None
    path = Path(resolved)
    has_weights = any(
        (path / filename).is_file()
        for filename in ("model.safetensors", "pytorch_model.bin")
    )
    has_configuration = (path / "config.json").is_file()
    has_tokenizer = any(
        (path / filename).is_file()
        for filename in ("tokenizer.json", "vocab.txt")
    )
    return path if has_weights and has_configuration and has_tokenizer else None


def embedding_asset_ready(config: ApplicationConfig) -> bool:
    path = _model_snapshot_path(config.embedding_model, config.model_cache_dir)
    return path is not None and (path / "modules.json").is_file()


def reranker_asset_ready(config: ApplicationConfig) -> bool:
    return _model_snapshot_path(config.reranker_model, config.model_cache_dir) is not None


def prepare_model_assets(
    config: ApplicationConfig,
    *,
    local_only: bool = False,
) -> None:
    """Explicitly download and validate the two Hugging Face assets."""

    config.model_cache_dir.mkdir(parents=True, exist_ok=True)
    apply_model_environment(config, offline=local_only)
    action = "Validating bundled" if local_only else "Downloading"
    print(
        f"{action} embedding model {config.embedding_model} "
        "(about 100 MB; required for local search)...",
        flush=True,
    )
    SentenceTransformerEmbeddingProvider(config.embedding_model).load()
    if not embedding_asset_ready(config):
        raise RuntimeError("Embedding model download did not produce a complete local asset")
    print("Embedding model ready.", flush=True)

    print(
        f"{action} reranker {config.reranker_model} "
        "(about 100 MB; required for evidence ranking)...",
        flush=True,
    )
    SentenceTransformerCrossEncoderReranker(config.reranker_model).load()
    if not reranker_asset_ready(config):
        raise RuntimeError("Reranker download did not produce a complete local asset")
    print("Reranker ready.", flush=True)


def check_disk_space(path: Path, minimum_free_bytes: int) -> tuple[bool, int]:
    free = shutil.disk_usage(path.resolve()).free
    return free >= minimum_free_bytes, free


def _base_checks() -> dict[str, bool]:
    return {
        "application": False,
        "ollama": False,
        "local_model": False,
        "embedding": False,
        "reranker": False,
        "knowledge_base": False,
        "offline_policy": False,
    }


def _load_deployment_config(config_path: Path) -> ApplicationConfig:
    if config_path.is_file():
        return load_application_config(config_path)
    return ApplicationConfig(runtime_root=config_path.parent.parent)


def check_readiness(
    config_path: Path,
    *,
    maintain: bool = True,
) -> DeploymentStatus:
    """Return the first actionable state without downloading or rebuilding."""

    checks = _base_checks()
    if importlib.util.find_spec("streamlit") is None:
        return DeploymentStatus(
            DeploymentState.APP_NOT_PREPARED,
            "Pinakes application files are not prepared. Run install-pinakes.bat.",
            "The private runtime does not contain Streamlit.",
            checks,
        )
    checks["application"] = True
    try:
        config = _load_deployment_config(config_path)
    except ValueError as exc:
        return DeploymentStatus(
            DeploymentState.ERROR,
            "Pinakes configuration needs administrator attention.",
            str(exc),
            checks,
        )
    apply_model_environment(config, offline=True)
    if not is_local_ollama_url(config.ollama_url):
        return DeploymentStatus(
            DeploymentState.ERROR,
            "Pinakes is configured with a non-local model service. Administrator action is required.",
            f"Only local Ollama at {DEFAULT_OLLAMA_URL} is allowed for deployment.",
            checks,
        )
    checks["offline_policy"] = True

    model_status = check_local_model(config)
    if model_status.state is LocalModelState.OLLAMA_UNAVAILABLE:
        executable = resolve_ollama_executable()
        state = (
            DeploymentState.OLLAMA_MISSING
            if executable is None
            else DeploymentState.OLLAMA_NOT_RUNNING
        )
        message = (
            "Ollama is not installed. Run install-pinakes.bat to prepare it."
            if state is DeploymentState.OLLAMA_MISSING
            else "Ollama is installed but is not running. Start Ollama or run Pinakes again."
        )
        return DeploymentStatus(state, message, model_status.admin_message, checks)
    if model_status.state is LocalModelState.MODEL_MISSING:
        checks["ollama"] = True
        return DeploymentStatus(
            DeploymentState.LLM_MISSING,
            f"The required local model {config.ollama_model} is missing. Run install-pinakes.bat.",
            model_status.admin_message,
            checks,
        )
    if model_status.state is not LocalModelState.READY:
        return DeploymentStatus(
            DeploymentState.ERROR,
            "The local model runtime needs administrator attention.",
            model_status.admin_message,
            checks,
        )
    checks["ollama"] = True
    checks["local_model"] = True

    if not embedding_asset_ready(config):
        return DeploymentStatus(
            DeploymentState.EMBEDDING_ASSET_MISSING,
            "The local search model is missing. Run install-pinakes.bat.",
            f"Embedding asset is not complete in {config.model_cache_dir}.",
            checks,
        )
    checks["embedding"] = True
    if not reranker_asset_ready(config):
        return DeploymentStatus(
            DeploymentState.RERANKER_ASSET_MISSING,
            "The local evidence-ranking model is missing. Run install-pinakes.bat.",
            f"Reranker asset is not complete in {config.model_cache_dir}.",
            checks,
        )
    checks["reranker"] = True

    ready_model = LocalModelStatus(
        LocalModelState.READY,
        "Local model ready",
        "Verified by deployment readiness.",
    )
    application = PinakesApplication(config, model_checker=lambda _: ready_model)
    knowledge = (
        application.ensure_knowledge_base_ready(refresh=True)
        if maintain
        else application.inspect_knowledge_base()
    )
    state_map = {
        KnowledgeBaseState.UNCONFIGURED: DeploymentState.VAULT_NOT_CONFIGURED,
        KnowledgeBaseState.VAULT_MISSING: DeploymentState.VAULT_MISSING,
        KnowledgeBaseState.INITIAL_SETUP_REQUIRED: DeploymentState.INITIAL_INDEX_REQUIRED,
        KnowledgeBaseState.MAINTENANCE_REQUIRED: DeploymentState.INDEX_MAINTENANCE_REQUIRED,
        KnowledgeBaseState.RECOVERY_REQUIRED: DeploymentState.RECOVERY_REQUIRED,
        KnowledgeBaseState.ERROR: DeploymentState.ERROR,
    }
    if not knowledge.ready:
        state = state_map.get(knowledge.state, DeploymentState.ERROR)
        messages = {
            DeploymentState.VAULT_NOT_CONFIGURED: "Choose a laboratory Vault or the bundled Demo Vault during setup.",
            DeploymentState.VAULT_MISSING: "The configured Vault is unavailable. Administrator action is required.",
            DeploymentState.INITIAL_INDEX_REQUIRED: "The initial knowledge index has not been built. Run install-pinakes.bat.",
            DeploymentState.INDEX_MAINTENANCE_REQUIRED: "The knowledge index needs explicit administrator maintenance.",
            DeploymentState.RECOVERY_REQUIRED: "An interrupted index update needs administrator recovery.",
            DeploymentState.ERROR: "The knowledge base needs administrator attention.",
        }
        return DeploymentStatus(
            state,
            messages[state],
            knowledge.admin_message,
            checks,
        )
    checks["knowledge_base"] = True
    embedded = (
        knowledge.update_report.embedded_chunks
        if knowledge.update_report is not None
        else None
    )
    return DeploymentStatus(
        DeploymentState.READY,
        "Pinakes is ready for local offline use.",
        knowledge.admin_message,
        checks,
        embedded_chunks=embedded,
    )


def save_vault_configuration(
    root: Path,
    config_path: Path,
    vault_path: Path,
    *,
    vault_kind: str,
) -> ApplicationConfig:
    vault = vault_path.expanduser().resolve()
    if not vault.is_dir():
        raise ValueError(f"Selected Vault directory does not exist: {vault}")
    existing = _load_deployment_config(config_path)
    config = replace(
        existing,
        vault_path=vault,
        vault_kind=vault_kind,
        runtime_root=root.resolve(),
    )
    save_application_config(config, config_path)
    return config


def build_initial_index(config_path: Path) -> DeploymentStatus:
    config = _load_deployment_config(config_path)
    apply_model_environment(config, offline=True)
    if not embedding_asset_ready(config) or not reranker_asset_ready(config):
        raise RuntimeError("Local model assets must be prepared before indexing")
    print("Building the initial local knowledge index...", flush=True)
    result = PinakesApplication(config).rebuild_index()
    if not result.ready:
        raise RuntimeError(result.admin_message)
    report = result.update_report
    if report is not None:
        if report.total_chunks == 0:
            raise RuntimeError(
                "The selected Vault contains no indexable Markdown content. "
                "Choose a populated laboratory Vault or the bundled Demo Vault."
            )
        print(
            f"Knowledge base ready: {report.total_documents} documents, "
            f"{report.total_chunks} chunks.",
            flush=True,
        )
    return check_readiness(config_path, maintain=False)


def start_ollama_if_available(config: ApplicationConfig) -> bool:
    if check_local_model(config).state is not LocalModelState.OLLAMA_UNAVAILABLE:
        return True
    executable = resolve_ollama_executable()
    if executable is None:
        return False
    if _ollama_process_running():
        LOGGER.info("Reusing an existing Ollama process while its API starts")
    else:
        # Close the small race between process discovery and server creation.
        if check_local_model(config).state is not LocalModelState.OLLAMA_UNAVAILABLE:
            return True
        log_path = config.startup_log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as log:
            options: dict[str, object] = {
                "stdout": log,
                "stderr": subprocess.STDOUT,
                "cwd": str(executable.parent),
            }
            if os.name == "nt":
                options["creationflags"] = (
                    subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
                )
            subprocess.Popen([str(executable), "serve"], **options)
        LOGGER.info("Started Ollama server process")
    for _ in range(120):
        time.sleep(1.0)
        if check_local_model(config).state is not LocalModelState.OLLAMA_UNAVAILABLE:
            return True
    return check_local_model(config).state is not LocalModelState.OLLAMA_UNAVAILABLE


def _ollama_process_running() -> bool:
    try:
        if os.name == "nt":
            completed = subprocess.run(
                [
                    "powershell.exe",
                    "-NoLogo",
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    "$p = Get-Process -Name 'ollama', 'ollama app' "
                    "-ErrorAction SilentlyContinue; if ($null -ne $p) { exit 0 }; exit 1",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
            return completed.returncode == 0
        completed = subprocess.run(
            ["pgrep", "-x", "ollama"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
        return completed.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _pid_path(root: Path) -> Path:
    return root / ".pinakes" / "run" / "pinakes.pid"


@dataclass(frozen=True)
class _ManagedProcess:
    pid: int
    root: Path
    port: int
    fingerprint: int | None = None
    streamlit_pid: int | None = None
    streamlit_fingerprint: int | None = None


def _read_managed_process(
    path: Path,
    *,
    root: Path,
    default_port: int,
) -> _ManagedProcess | None:
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except (FileNotFoundError, OSError, UnicodeDecodeError):
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        try:
            legacy_pid = int(raw)
        except ValueError:
            return None
        if legacy_pid <= 0:
            return None
        return _ManagedProcess(legacy_pid, root.resolve(), default_port)
    if isinstance(payload, int):
        if payload <= 0:
            return None
        return _ManagedProcess(payload, root.resolve(), default_port)
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        return None
    try:
        pid = int(payload["pid"])
        recorded_root = Path(str(payload["root"])).resolve()
        port = int(payload["port"])
        fingerprint_value = payload.get("process_fingerprint")
        fingerprint = (
            int(fingerprint_value) if fingerprint_value is not None else None
        )
        streamlit_pid_value = payload.get("streamlit_pid")
        streamlit_pid = (
            int(streamlit_pid_value) if streamlit_pid_value is not None else None
        )
        streamlit_fingerprint_value = payload.get("streamlit_process_fingerprint")
        streamlit_fingerprint = (
            int(streamlit_fingerprint_value)
            if streamlit_fingerprint_value is not None
            else None
        )
    except (KeyError, OSError, TypeError, ValueError):
        return None
    optional_identifiers = (fingerprint, streamlit_pid, streamlit_fingerprint)
    if (
        pid <= 0
        or port <= 0
        or port > 65535
        or any(value is not None and value <= 0 for value in optional_identifiers)
    ):
        return None
    return _ManagedProcess(
        pid,
        recorded_root,
        port,
        fingerprint,
        streamlit_pid,
        streamlit_fingerprint,
    )


def _write_managed_process(path: Path, process: _ManagedProcess) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "pid": process.pid,
        "root": str(process.root.resolve()),
        "port": process.port,
    }
    if process.fingerprint is not None:
        payload["process_fingerprint"] = process.fingerprint
    if process.streamlit_pid is not None:
        payload["streamlit_pid"] = process.streamlit_pid
    if process.streamlit_fingerprint is not None:
        payload["streamlit_process_fingerprint"] = process.streamlit_fingerprint
    path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")


def _pid_alive(pid: int) -> bool:
    if os.name == "nt":
        return _process_fingerprint(pid) is not None
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _process_fingerprint(pid: int) -> int | None:
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = (
                wintypes.DWORD,
                wintypes.BOOL,
                wintypes.DWORD,
            )
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.GetProcessTimes.argtypes = (
                wintypes.HANDLE,
                ctypes.POINTER(wintypes.FILETIME),
                ctypes.POINTER(wintypes.FILETIME),
                ctypes.POINTER(wintypes.FILETIME),
                ctypes.POINTER(wintypes.FILETIME),
            )
            kernel32.GetProcessTimes.restype = wintypes.BOOL
            kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
            kernel32.CloseHandle.restype = wintypes.BOOL
            handle = kernel32.OpenProcess(0x1000, False, pid)
            if not handle:
                return None
            created = wintypes.FILETIME()
            exited = wintypes.FILETIME()
            kernel = wintypes.FILETIME()
            user = wintypes.FILETIME()
            try:
                if not kernel32.GetProcessTimes(
                    handle,
                    ctypes.byref(created),
                    ctypes.byref(exited),
                    ctypes.byref(kernel),
                    ctypes.byref(user),
                ):
                    return None
                return (created.dwHighDateTime << 32) | created.dwLowDateTime
            finally:
                kernel32.CloseHandle(handle)
        except (AttributeError, OSError, ValueError):
            return None
    try:
        stat = (Path("/proc") / str(pid) / "stat").read_text(
            encoding="ascii"
        )
        fields = stat.rsplit(")", 1)[1].split()
        return int(fields[19])
    except (FileNotFoundError, IndexError, OSError, UnicodeDecodeError, ValueError):
        return None


def _process_command_line(pid: int) -> str | None:
    try:
        if os.name == "nt":
            command = (
                "$p = Get-CimInstance Win32_Process -Filter \"ProcessId = "
                f"{pid}\"; if ($null -ne $p) {{ $p.CommandLine }}"
            )
            completed = subprocess.run(
                [
                    "powershell.exe",
                    "-NoLogo",
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    command,
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            value = completed.stdout.strip()
            return value if completed.returncode == 0 and value else None
        proc_command = Path("/proc") / str(pid) / "cmdline"
        if proc_command.is_file():
            value = proc_command.read_bytes().replace(b"\0", b" ").decode(errors="replace")
            return value.strip() or None
        completed = subprocess.run(
            ["ps", "-p", str(pid), "-o", "command="],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        value = completed.stdout.strip()
        return value if completed.returncode == 0 and value else None
    except (OSError, subprocess.SubprocessError):
        return None


def _process_executable(pid: int) -> Path | None:
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = (
                wintypes.DWORD,
                wintypes.BOOL,
                wintypes.DWORD,
            )
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.QueryFullProcessImageNameW.argtypes = (
                wintypes.HANDLE,
                wintypes.DWORD,
                wintypes.LPWSTR,
                ctypes.POINTER(wintypes.DWORD),
            )
            kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
            kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
            handle = kernel32.OpenProcess(0x1000, False, pid)
            if not handle:
                return None
            try:
                size = wintypes.DWORD(32768)
                buffer = ctypes.create_unicode_buffer(size.value)
                if not kernel32.QueryFullProcessImageNameW(
                    handle,
                    0,
                    buffer,
                    ctypes.byref(size),
                ):
                    return None
                return Path(buffer.value).resolve()
            finally:
                kernel32.CloseHandle(handle)
        except (AttributeError, OSError, ValueError):
            return None
    try:
        return (Path("/proc") / str(pid) / "exe").resolve(strict=True)
    except (FileNotFoundError, OSError, RuntimeError):
        return None


def _process_name(pid: int) -> str | None:
    if os.name == "nt":
        try:
            completed = subprocess.run(
                [
                    "powershell.exe",
                    "-NoLogo",
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    f"$p = Get-Process -Id {pid} -ErrorAction SilentlyContinue; "
                    "if ($null -ne $p) { $p.ProcessName }",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        value = completed.stdout.strip()
        return value if completed.returncode == 0 and value else None
    try:
        value = (Path("/proc") / str(pid) / "comm").read_text(encoding="utf-8").strip()
        return value or None
    except (FileNotFoundError, OSError, UnicodeDecodeError):
        return None


def _process_parent_map() -> dict[int, int]:
    if os.name != "nt":
        parents: dict[int, int] = {}
        try:
            entries = tuple(Path("/proc").iterdir())
        except OSError:
            return parents
        for entry in entries:
            if not entry.name.isdigit():
                continue
            try:
                stat = (entry / "stat").read_text(encoding="ascii")
                fields = stat.rsplit(")", 1)[1].split()
                parents[int(entry.name)] = int(fields[1])
            except (FileNotFoundError, IndexError, OSError, UnicodeDecodeError, ValueError):
                continue
        return parents
    try:
        import ctypes
        from ctypes import wintypes

        class ProcessEntry32(ctypes.Structure):
            _fields_ = (
                ("dwSize", wintypes.DWORD),
                ("cntUsage", wintypes.DWORD),
                ("th32ProcessID", wintypes.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t),
                ("th32ModuleID", wintypes.DWORD),
                ("cntThreads", wintypes.DWORD),
                ("th32ParentProcessID", wintypes.DWORD),
                ("pcPriClassBase", wintypes.LONG),
                ("dwFlags", wintypes.DWORD),
                ("szExeFile", wintypes.WCHAR * 260),
            )

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
        kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        kernel32.Process32FirstW.argtypes = (
            wintypes.HANDLE,
            ctypes.POINTER(ProcessEntry32),
        )
        kernel32.Process32FirstW.restype = wintypes.BOOL
        kernel32.Process32NextW.argtypes = (
            wintypes.HANDLE,
            ctypes.POINTER(ProcessEntry32),
        )
        kernel32.Process32NextW.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        snapshot = kernel32.CreateToolhelp32Snapshot(0x00000002, 0)
        if snapshot == wintypes.HANDLE(-1).value:
            return {}
        parents = {}
        entry = ProcessEntry32()
        entry.dwSize = ctypes.sizeof(ProcessEntry32)
        try:
            available = kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
            while available:
                parents[int(entry.th32ProcessID)] = int(entry.th32ParentProcessID)
                available = kernel32.Process32NextW(snapshot, ctypes.byref(entry))
        finally:
            kernel32.CloseHandle(snapshot)
        return parents
    except (AttributeError, OSError, ValueError):
        return {}


def _is_descendant(pid: int, ancestor_pid: int) -> bool:
    parents = _process_parent_map()
    seen: set[int] = set()
    current = pid
    while current > 0 and current not in seen:
        seen.add(current)
        parent = parents.get(current)
        if parent is None:
            return False
        if parent == ancestor_pid:
            return True
        current = parent
    return False


def _port_owner_pid(port: int) -> int | None:
    if os.name != "nt":
        return None
    try:
        completed = subprocess.run(
            ["netstat", "-ano", "-p", "TCP"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    for line in completed.stdout.splitlines():
        fields = line.split()
        if len(fields) < 5 or fields[0].upper() != "TCP":
            continue
        local_address, state, owner = fields[1], fields[3].upper(), fields[4]
        if state != "LISTENING" or not local_address.endswith(f":{port}"):
            continue
        host = local_address.rsplit(":", 1)[0].strip("[]")
        if host not in {"127.0.0.1", "0.0.0.0", "::1", "::"}:
            continue
        try:
            return int(owner)
        except ValueError:
            continue
    return None


def _managed_process_owned(
    process: _ManagedProcess,
    *,
    root: Path,
    port: int,
) -> bool:
    resolved_root = root.resolve()
    if process.root != resolved_root or process.port != port or not _pid_alive(process.pid):
        return False
    if process.fingerprint is not None:
        return _process_fingerprint(process.pid) == process.fingerprint
    command_line = _process_command_line(process.pid)
    if command_line is None:
        return False
    normalized = command_line.casefold().replace("/", "\\")
    entrypoint = str((resolved_root / "streamlit_app.py").resolve()).casefold().replace(
        "/", "\\"
    )
    return (
        "streamlit" in normalized
        and entrypoint in normalized
        and f"--server.port={port}" in normalized
    )


def _process_matches_installation(pid: int, *, root: Path, port: int) -> bool:
    resolved_root = root.resolve()
    command_line = _process_command_line(pid)
    if command_line is not None:
        normalized = command_line.casefold().replace("/", "\\")
        entrypoint = str((resolved_root / "streamlit_app.py").resolve()).casefold().replace(
            "/", "\\"
        )
        if (
            "streamlit" in normalized
            and entrypoint in normalized
            and f"--server.port={port}" in normalized
        ):
            return True
    executable = _process_executable(pid)
    if executable is None:
        return False
    expected = (
        resolved_root / ".pinakes" / "runtime" / "python" / "python.exe",
        resolved_root
        / ".pinakes"
        / "runtime"
        / "environment"
        / "Scripts"
        / "python.exe",
    )
    executable_key = os.path.normcase(str(executable.resolve()))
    return any(executable_key == os.path.normcase(str(path.resolve())) for path in expected)


def _resolve_streamlit_pid(process: _ManagedProcess, *, root: Path) -> int | None:
    if process.root != root.resolve():
        return None
    owner_pid = _port_owner_pid(process.port)
    if owner_pid is None:
        return None
    if process.streamlit_pid == owner_pid and process.streamlit_fingerprint is not None:
        if _process_fingerprint(owner_pid) == process.streamlit_fingerprint:
            return owner_pid
    recorded_process_owned = _managed_process_owned(
        process,
        root=root,
        port=process.port,
    )
    is_child = owner_pid != process.pid and _is_descendant(owner_pid, process.pid)
    in_recorded_tree = owner_pid == process.pid or is_child
    if in_recorded_tree and (
        recorded_process_owned
        or _process_matches_installation(owner_pid, root=root, port=process.port)
    ):
        return owner_pid
    if process.fingerprint is None and is_child:
        process_name = (_process_name(owner_pid) or "").casefold()
        health_url = f"http://127.0.0.1:{process.port}/_stcore/health"
        if process_name in {"python", "python.exe", "pythonw", "pythonw.exe"} and _url_ready(
            health_url
        ):
            return owner_pid
    return None


def _refresh_streamlit_owner(process: _ManagedProcess, *, root: Path) -> _ManagedProcess:
    owner_pid = _resolve_streamlit_pid(process, root=root)
    if owner_pid is None:
        return process
    return replace(
        process,
        streamlit_pid=owner_pid,
        streamlit_fingerprint=_process_fingerprint(owner_pid),
    )


def _url_ready(url: str, timeout: float = 1.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return 200 <= response.status < 300
    except (OSError, urllib.error.URLError):
        return False


def _port_in_use(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.25):
            return True
    except OSError:
        return False


def _terminate_managed_process(
    process: _ManagedProcess,
    *,
    root: Path,
    port: int,
    streamlit_pid: int | None = None,
) -> bool:
    recorded_owned = _managed_process_owned(process, root=root, port=port)
    resolved_streamlit_pid = streamlit_pid or _resolve_streamlit_pid(process, root=root)
    if resolved_streamlit_pid is None and not recorded_owned:
        return False
    target_pid = resolved_streamlit_pid or process.pid
    kill_root = (
        process.pid
        if recorded_owned
        and (target_pid == process.pid or _is_descendant(target_pid, process.pid))
        else target_pid
    )
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(kill_root), "/T"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        try:
            os.kill(kill_root, signal.SIGTERM)
        except OSError:
            pass

    def released() -> bool:
        owner = _port_owner_pid(port)
        return not _pid_alive(target_pid) and (
            owner != target_pid and (owner is not None or not _port_in_use(port))
        )

    for _ in range(40):
        if released():
            return True
        time.sleep(0.25)
    force_verified = False
    if os.name == "nt" and _port_owner_pid(port) == target_pid:
        force_verified = _resolve_streamlit_pid(process, root=root) == target_pid
        if (
            not force_verified
            and process.fingerprint is None
            and target_pid != process.pid
            and _is_descendant(target_pid, process.pid)
        ):
            force_verified = (_process_name(target_pid) or "").casefold() in {
                "python",
                "python.exe",
                "pythonw",
                "pythonw.exe",
            }
    if os.name == "nt" and force_verified:
        subprocess.run(
            ["taskkill", "/PID", str(target_pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        for _ in range(20):
            if released():
                return True
            time.sleep(0.25)
    return released()


def _print_ready_checks(status: DeploymentStatus) -> None:
    labels = {
        "application": "Application ready",
        "ollama": "Ollama ready",
        "local_model": "Local model ready",
        "embedding": "Embedding asset ready",
        "reranker": "Reranker asset ready",
        "knowledge_base": "Knowledge base ready",
        "offline_policy": "Offline policy active",
    }
    print("Checking Pinakes...", flush=True)
    for key, label in labels.items():
        if status.checks.get(key):
            print(f"\N{CHECK MARK} {label}", flush=True)


def launch_pinakes(root: Path, config_path: Path, *, port: int) -> int:
    config = _load_deployment_config(config_path)
    configure_logging(config.startup_log_path)
    LOGGER.info("Daily startup began")
    apply_model_environment(config, offline=True)
    start_ollama_if_available(config)
    status = check_readiness(config_path, maintain=True)
    _print_ready_checks(status)
    LOGGER.info("Readiness state=%s detail=%s", status.state.value, status.detail)
    for check_name, check_ready in status.checks.items():
        LOGGER.info("Readiness check %s=%s", check_name, check_ready)
    if status.embedded_chunks is not None:
        LOGGER.info("Incremental maintenance embedded_chunks=%s", status.embedded_chunks)
    if not status.ready:
        print(status.user_message, file=sys.stderr, flush=True)
        print(f"Technical details: {status.detail}", file=sys.stderr, flush=True)
        return 2

    pid_path = _pid_path(root)
    local_url = f"http://localhost:{port}"
    health_url = local_url + "/_stcore/health"
    existing = _read_managed_process(pid_path, root=root, default_port=port)
    existing_streamlit_pid = (
        _resolve_streamlit_pid(existing, root=root) if existing is not None else None
    )
    existing_recorded_owned = (
        _managed_process_owned(existing, root=root, port=port)
        if existing is not None
        else False
    )
    if existing is not None and existing_streamlit_pid is not None:
        if _url_ready(health_url):
            _write_managed_process(
                pid_path,
                _refresh_streamlit_owner(existing, root=root),
            )
            print("Pinakes is already running. Opening it now...", flush=True)
            webbrowser.open(local_url)
            return 0
        LOGGER.warning(
            "Restarting tracked Pinakes process pid=%s streamlit_pid=%s after failed health check",
            existing.pid,
            existing_streamlit_pid,
        )
        if not _terminate_managed_process(
            existing,
            root=root,
            port=port,
            streamlit_pid=existing_streamlit_pid,
        ):
            print(
                "The tracked Pinakes process is not healthy and could not be stopped safely. "
                "No other process was terminated.",
                file=sys.stderr,
            )
            return 2
        pid_path.unlink(missing_ok=True)
    elif existing is not None and existing_recorded_owned:
        if not _terminate_managed_process(existing, root=root, port=port):
            print(
                "The tracked Pinakes launcher could not be stopped safely. "
                "No other process was terminated.",
                file=sys.stderr,
            )
            return 2
        pid_path.unlink(missing_ok=True)
    else:
        pid_path.unlink(missing_ok=True)
    if _port_in_use(port):
        print(
            f"Port {port} is owned by another application. Pinakes did not stop it. "
            "Close that application or configure it to use another port, then launch Pinakes again.",
            file=sys.stderr,
        )
        LOGGER.error("Streamlit port %s is owned by an untracked application", port)
        return 2

    log_path = config.startup_log_path
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["PINAKES_CONFIG"] = str(config_path.resolve())
    environment["PINAKES_HOME"] = str(root.resolve())
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(root / "streamlit_app.py"),
        "--server.headless=true",
        "--browser.gatherUsageStats=false",
        "--server.address=127.0.0.1",
        f"--server.port={port}",
        "--server.fileWatcherType=none",
        "--server.runOnSave=false",
    ]
    with log_path.open("a", encoding="utf-8") as log:
        options: dict[str, object] = {
            "cwd": str(root),
            "env": environment,
            "stdout": log,
            "stderr": subprocess.STDOUT,
        }
        if os.name == "nt":
            options["creationflags"] = (
                subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
            )
        process = subprocess.Popen(command, **options)
    managed_process = _ManagedProcess(
        process.pid,
        root.resolve(),
        port,
        _process_fingerprint(process.pid),
    )
    _write_managed_process(pid_path, managed_process)
    for _ in range(60):
        if process.poll() is not None:
            pid_path.unlink(missing_ok=True)
            print("Pinakes could not start. See the startup log for details.", file=sys.stderr)
            LOGGER.error("Streamlit exited during startup with code %s", process.returncode)
            return 2
        if _url_ready(health_url):
            managed_process = _refresh_streamlit_owner(managed_process, root=root)
            _write_managed_process(pid_path, managed_process)
            print("Opening Pinakes...", flush=True)
            LOGGER.info(
                "Streamlit ready launcher_pid=%s streamlit_pid=%s port=%s",
                process.pid,
                managed_process.streamlit_pid or process.pid,
                port,
            )
            webbrowser.open(local_url)
            return 0
        time.sleep(0.5)
    process.terminate()
    pid_path.unlink(missing_ok=True)
    print("Pinakes startup timed out. See the startup log for details.", file=sys.stderr)
    LOGGER.error("Streamlit health check timed out")
    return 2


def stop_pinakes(root: Path) -> int:
    pid_path = _pid_path(root)
    process = _read_managed_process(
        pid_path,
        root=root,
        default_port=DEFAULT_STREAMLIT_PORT,
    )
    if process is None:
        pid_path.unlink(missing_ok=True)
        print("Pinakes is not running.")
        return 0
    streamlit_pid = _resolve_streamlit_pid(process, root=root)
    recorded_owned = _managed_process_owned(
        process,
        root=root,
        port=process.port,
    )
    if streamlit_pid is None and not recorded_owned:
        pid_path.unlink(missing_ok=True)
        print("Pinakes is not running.")
        return 0
    if _terminate_managed_process(
        process,
        root=root,
        port=process.port,
        streamlit_pid=streamlit_pid,
    ):
        pid_path.unlink(missing_ok=True)
        print("Pinakes stopped. Ollama was left running.")
        return 0
    print("Pinakes did not stop cleanly. Close its console or contact support.", file=sys.stderr)
    return 2


def offline_readiness(config_path: Path, *, ask_question: str | None = None) -> int:
    config = _load_deployment_config(config_path)
    apply_model_environment(config, offline=True)
    status = check_readiness(config_path, maintain=True)
    if not status.ready:
        print(status.user_message, file=sys.stderr)
        return 2
    if str(config.vault_path or "").startswith("\\\\"):
        print("The configured Vault is a network path, not a local offline path.", file=sys.stderr)
        return 2
    if ask_question:
        print("Running one local Ask smoke check with network model downloads disabled...")
        result = PinakesApplication(config).ask(ask_question)
        if not result.answer.strip():
            print("The local Ask smoke check returned no answer.", file=sys.stderr)
            return 2
        print(f"Local Ask smoke check passed with {len(result.all_sources)} evidence chunks.")
    print("Offline readiness verified: all required services, assets, Vault, and index are local.")
    return 0


def _root_argument(value: str | None) -> Path:
    selected = value or os.environ.get("PINAKES_HOME") or os.getcwd()
    return Path(selected).expanduser().resolve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pinakes local deployment helper")
    parser.add_argument("--root", help="Pinakes installation directory")
    subparsers = parser.add_subparsers(dest="command", required=True)

    status = subparsers.add_parser("status", help="Check deployment readiness")
    status.add_argument("--json", action="store_true", dest="as_json")
    status.add_argument("--no-maintenance", action="store_true")

    prepare = subparsers.add_parser(
        "prepare-assets", help="Download setup-only model assets"
    )
    prepare.add_argument(
        "--local-only",
        action="store_true",
        help="Validate a pre-bundled cache without contacting the network",
    )

    configure = subparsers.add_parser("configure", help="Persist the selected Vault")
    configure.add_argument("--vault", type=Path, required=True)
    configure.add_argument("--kind", choices=("laboratory", "demo"), required=True)

    subparsers.add_parser("build-index", help="Build the explicit initial index")

    disk = subparsers.add_parser("disk-check", help="Verify conservative setup space")
    disk.add_argument("--minimum-bytes", type=int)

    offline = subparsers.add_parser("offline-check", help="Verify local offline readiness")
    offline.add_argument("--ask")

    launch = subparsers.add_parser("launch", help="Run readiness and start Streamlit")
    launch.add_argument("--port", type=int, default=DEFAULT_STREAMLIT_PORT)

    subparsers.add_parser("stop", help="Stop the Pinakes Streamlit process")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = _root_argument(args.root)
    config_path = root / ".pinakes" / "app-config.json"
    try:
        spec = load_deployment_spec(root)
        if args.command == "status":
            result = check_readiness(
                config_path,
                maintain=not args.no_maintenance,
            )
            if args.as_json:
                print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
            else:
                _print_ready_checks(result)
                print(result.user_message)
                if not result.ready:
                    print(f"Technical details: {result.detail}")
            return 0 if result.ready else 2
        if args.command == "prepare-assets":
            config = _load_deployment_config(config_path)
            prepare_model_assets(config, local_only=args.local_only)
            return 0
        if args.command == "configure":
            save_vault_configuration(
                root,
                config_path,
                args.vault,
                vault_kind=args.kind,
            )
            label = "Demo Vault" if args.kind == "demo" else "laboratory Vault"
            print(f"Configured {label}.")
            return 0
        if args.command == "build-index":
            build_initial_index(config_path)
            return 0
        if args.command == "disk-check":
            minimum = args.minimum_bytes or int(spec["disk"]["minimum_free_bytes_before_fresh_setup"])
            ready, free = check_disk_space(root, minimum)
            print(json.dumps({"ready": ready, "free_bytes": free, "required_bytes": minimum}))
            return 0 if ready else 2
        if args.command == "offline-check":
            return offline_readiness(config_path, ask_question=args.ask)
        if args.command == "launch":
            if args.port <= 0 or args.port > 65535:
                raise ValueError("port must be between 1 and 65535")
            return launch_pinakes(root, config_path, port=args.port)
        if args.command == "stop":
            return stop_pinakes(root)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as exc:
        try:
            configure_logging(root / ".pinakes" / "logs" / "pinakes-startup.log")
            LOGGER.exception("Deployment command failed: %s", args.command)
        except OSError:
            pass
        print(f"Pinakes setup could not continue: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEPLOYMENT_SPEC_RELATIVE_PATH",
    "DeploymentState",
    "DeploymentStatus",
    "apply_model_environment",
    "build_initial_index",
    "check_disk_space",
    "check_readiness",
    "embedding_asset_ready",
    "is_local_ollama_url",
    "load_deployment_spec",
    "main",
    "prepare_model_assets",
    "reranker_asset_ready",
    "resolve_ollama_executable",
    "save_vault_configuration",
]
