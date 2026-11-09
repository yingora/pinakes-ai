"""Local chat-model abstraction and non-streaming Ollama HTTP client."""

from __future__ import annotations

import json
import math
import socket
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from json import JSONDecodeError
from typing import Protocol, runtime_checkable

from pinakes.prompting import ChatMessage


DEFAULT_OLLAMA_MODEL = "qwen3.5:4b"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
SUPPORTED_CHAT_ROLES = frozenset({"system", "user", "assistant"})


class LLMError(RuntimeError):
    """Base error for expected local chat-model failures."""


class LLMConnectionError(LLMError):
    """Raised when the local Ollama service cannot be reached."""


class LLMResponseError(LLMError):
    """Raised when Ollama returns an invalid or unsuccessful response."""


@dataclass(frozen=True)
class ChatResponse:
    """Provider-neutral assistant response and optional Ollama usage data."""

    content: str
    model_name: str
    done_reason: str | None = None
    prompt_eval_count: int | None = None
    eval_count: int | None = None
    total_duration: int | None = None
    load_duration: int | None = None
    prompt_eval_duration: int | None = None
    eval_duration: int | None = None
    created_at: str | None = None
    thinking_output_present: bool = False


@dataclass(frozen=True)
class OllamaModelInfo:
    """Locally installed Ollama model identity from ``GET /api/tags``."""

    name: str
    model: str
    modified_at: str | None
    size: int | None
    digest: str | None
    parent_model: str | None
    format: str | None
    family: str | None
    families: tuple[str, ...]
    parameter_size: str | None
    quantization_level: str | None


class OllamaClient:
    """Small local-only client for Ollama inventory and identity metadata."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_OLLAMA_URL,
        timeout_seconds: float = 30.0,
    ) -> None:
        if not base_url.strip():
            raise ValueError("base_url cannot be empty")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero")
        self.base_url = base_url.strip().rstrip("/")
        self.timeout_seconds = float(timeout_seconds)

    def list_models(self) -> tuple[OllamaModelInfo, ...]:
        """Return deterministic metadata for locally installed models."""

        payload = self._request_json("/api/tags", method="GET")
        raw_models = payload.get("models")
        if not isinstance(raw_models, list):
            raise LLMResponseError("Ollama model inventory is missing 'models'.")
        models = tuple(_model_info(value, index) for index, value in enumerate(raw_models))
        return tuple(sorted(models, key=lambda value: value.name.casefold()))

    def show_model(self, model_name: str) -> dict[str, object]:
        """Return JSON-safe metadata from Ollama's local model show endpoint."""

        if not model_name.strip():
            raise ValueError("model_name cannot be empty")
        return self._request_json(
            "/api/show",
            method="POST",
            request_payload={"model": model_name.strip()},
        )

    def version(self) -> str | None:
        """Return the local Ollama version when the endpoint provides it."""

        payload = self._request_json("/api/version", method="GET")
        value = payload.get("version")
        return value if isinstance(value, str) and value.strip() else None

    def unload_model(self, model_name: str) -> dict[str, object]:
        """Request immediate model eviction through Ollama's local API."""

        if not model_name.strip():
            raise ValueError("model_name cannot be empty")
        return self._request_json(
            "/api/generate",
            method="POST",
            request_payload={
                "model": model_name.strip(),
                "keep_alive": 0,
                "stream": False,
            },
        )

    def list_running_models(self) -> tuple[str, ...]:
        """Return model names currently reported as resident by Ollama."""

        payload = self._request_json("/api/ps", method="GET")
        raw_models = payload.get("models")
        if not isinstance(raw_models, list):
            raise LLMResponseError("Ollama running-model response is missing 'models'.")
        names: list[str] = []
        for index, value in enumerate(raw_models):
            if not isinstance(value, dict):
                raise LLMResponseError(
                    f"Ollama running model at index {index} must be an object."
                )
            name = value.get("name", value.get("model"))
            if not isinstance(name, str) or not name.strip():
                raise LLMResponseError(
                    f"Ollama running model at index {index} is missing its name."
                )
            names.append(name.strip())
        return tuple(sorted(set(names), key=str.casefold))

    def _request_json(
        self,
        path: str,
        *,
        method: str,
        request_payload: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        data = (
            json.dumps(dict(request_payload), ensure_ascii=False).encode("utf-8")
            if request_payload is not None
            else None
        )
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"} if data is not None else {},
            method=method,
        )
        try:
            with _urlopen(request, timeout=self.timeout_seconds) as response:
                raw_response = response.read()
        except urllib.error.HTTPError as exc:
            detail = _http_error_detail(exc)
            suffix = f": {detail}" if detail else ""
            raise LLMResponseError(
                f"Ollama returned HTTP {exc.code} for {self.base_url}{path}{suffix}"
            ) from exc
        except (urllib.error.URLError, ConnectionError, socket.timeout, TimeoutError) as exc:
            raise _connection_error(self.base_url, exc) from exc
        return _decode_json_object(raw_response, label="Ollama response")


@runtime_checkable
class ChatModel(Protocol):
    """Minimal interface implemented by answer-generation chat models."""

    @property
    def model_name(self) -> str:
        ...

    def chat(self, messages: Sequence[ChatMessage]) -> ChatResponse:
        ...


class OllamaChatModel:
    """Call a local Ollama ``POST /api/chat`` endpoint using urllib."""

    def __init__(
        self,
        model_name: str,
        *,
        base_url: str = DEFAULT_OLLAMA_URL,
        timeout_seconds: float = 120.0,
        temperature: float = 0.1,
        top_p: float | None = None,
        seed: int | None = None,
        num_predict: int | None = None,
        think: bool | None = False,
        keep_alive: str | None = None,
        json_mode: bool = False,
    ) -> None:
        if not model_name.strip():
            raise ValueError("model_name cannot be empty")
        if not base_url.strip():
            raise ValueError("base_url cannot be empty")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature cannot be negative")
        if top_p is not None and (
            not math.isfinite(top_p) or not 0 < top_p <= 1
        ):
            raise ValueError("top_p must be greater than zero and at most one")
        if seed is not None and (
            not isinstance(seed, int) or isinstance(seed, bool)
        ):
            raise ValueError("seed must be an integer")
        if num_predict is not None and (
            not isinstance(num_predict, int)
            or isinstance(num_predict, bool)
            or num_predict <= 0
        ):
            raise ValueError("num_predict must be greater than zero")
        if think is not None and not isinstance(think, bool):
            raise ValueError("think must be a boolean or null")
        if keep_alive is not None and not keep_alive.strip():
            raise ValueError("keep_alive cannot be empty")
        if not isinstance(json_mode, bool):
            raise ValueError("json_mode must be a boolean")

        self._model_name = model_name.strip()
        self.base_url = base_url.strip().rstrip("/")
        self.timeout_seconds = float(timeout_seconds)
        self.temperature = float(temperature)
        self.top_p = float(top_p) if top_p is not None else None
        self.seed = seed
        self.num_predict = num_predict
        self.think = think
        self.keep_alive = keep_alive
        self.json_mode = json_mode

    @property
    def model_name(self) -> str:
        return self._model_name

    def chat(self, messages: Sequence[ChatMessage]) -> ChatResponse:
        return self._chat(messages, num_predict=self.num_predict)

    def chat_with_options(
        self,
        messages: Sequence[ChatMessage],
        *,
        num_predict: int | None = None,
    ) -> ChatResponse:
        """Call chat with a request-local output budget for adaptive routes."""

        if num_predict is not None and (
            not isinstance(num_predict, int)
            or isinstance(num_predict, bool)
            or num_predict <= 0
        ):
            raise ValueError("num_predict must be greater than zero")
        return self._chat(
            messages,
            num_predict=num_predict if num_predict is not None else self.num_predict,
        )

    def _chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        num_predict: int | None,
    ) -> ChatResponse:
        prepared_messages = _prepare_messages(messages)
        options: dict[str, object] = {"temperature": self.temperature}
        if self.top_p is not None:
            options["top_p"] = self.top_p
        if self.seed is not None:
            options["seed"] = self.seed
        if num_predict is not None:
            options["num_predict"] = num_predict
        payload: dict[str, object] = {
            "model": self.model_name,
            "messages": prepared_messages,
            "stream": False,
            "options": options,
        }
        if self.think is not None:
            payload["think"] = self.think
        if self.keep_alive is not None:
            payload["keep_alive"] = self.keep_alive
        if self.json_mode:
            payload["format"] = "json"

        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with _urlopen(request, timeout=self.timeout_seconds) as response:
                raw_response = response.read()
        except urllib.error.HTTPError as exc:
            raise self._http_error(exc) from exc
        except (urllib.error.URLError, ConnectionError, socket.timeout, TimeoutError) as exc:
            raise _connection_error(self.base_url, exc) from exc

        return self._parse_response(raw_response)

    def _http_error(self, error: urllib.error.HTTPError) -> LLMResponseError:
        detail = _http_error_detail(error)

        lowered = detail.casefold()
        if error.code == 404 or (
            "model" in lowered and ("not found" in lowered or "not available" in lowered)
        ):
            return LLMResponseError(
                f"Ollama model '{self.model_name}' is unavailable.\n"
                f"Pull it first with:\nollama pull {self.model_name}"
            )
        suffix = f": {detail}" if detail else ""
        return LLMResponseError(
            f"Ollama returned HTTP {error.code} for {self.base_url}/api/chat{suffix}"
        )

    def _parse_response(self, raw_response: bytes) -> ChatResponse:
        payload = _decode_json_object(raw_response, label="Ollama response")
        message = payload.get("message")
        if not isinstance(message, dict):
            raise LLMResponseError("Ollama response is missing 'message'.")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise LLMResponseError(
                "Ollama response is missing non-empty assistant content."
            )

        response_model = payload.get("model")
        model_name = (
            response_model
            if isinstance(response_model, str) and response_model.strip()
            else self.model_name
        )
        return ChatResponse(
            content=content,
            model_name=model_name,
            done_reason=_optional_string(payload, "done_reason"),
            prompt_eval_count=_optional_int(payload, "prompt_eval_count"),
            eval_count=_optional_int(payload, "eval_count"),
            total_duration=_optional_int(payload, "total_duration"),
            load_duration=_optional_int(payload, "load_duration"),
            prompt_eval_duration=_optional_int(payload, "prompt_eval_duration"),
            eval_duration=_optional_int(payload, "eval_duration"),
            created_at=_optional_string(payload, "created_at"),
            thinking_output_present=(
                isinstance(message.get("thinking"), str)
                and bool(message["thinking"].strip())
            ),
        )


def _prepare_messages(messages: Sequence[ChatMessage]) -> list[dict[str, str]]:
    if not messages:
        raise ValueError("messages cannot be empty")
    prepared: list[dict[str, str]] = []
    for index, message in enumerate(messages):
        if message.role not in SUPPORTED_CHAT_ROLES:
            raise ValueError(
                f"message at index {index} has unsupported role {message.role!r}"
            )
        if not message.content.strip():
            raise ValueError(f"message content at index {index} cannot be empty")
        prepared.append({"role": message.role, "content": message.content})
    return prepared


def _optional_string(payload: dict[object, object], key: str) -> str | None:
    value = payload.get(key)
    return value if isinstance(value, str) else None


def _optional_int(payload: dict[object, object], key: str) -> int | None:
    value = payload.get(key)
    return (
        value
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0
        else None
    )


def _model_info(value: object, index: int) -> OllamaModelInfo:
    if not isinstance(value, dict):
        raise LLMResponseError(f"Ollama model at index {index} must be an object.")
    name = value.get("name", value.get("model"))
    model = value.get("model", name)
    if not isinstance(name, str) or not name.strip():
        raise LLMResponseError(
            f"Ollama model at index {index} is missing a non-empty name."
        )
    if not isinstance(model, str) or not model.strip():
        model = name
    details = value.get("details")
    if not isinstance(details, dict):
        details = {}
    raw_families = details.get("families")
    families = (
        tuple(item for item in raw_families if isinstance(item, str))
        if isinstance(raw_families, list)
        else ()
    )
    return OllamaModelInfo(
        name=name,
        model=model,
        modified_at=_optional_string(value, "modified_at"),
        size=_optional_int(value, "size"),
        digest=_optional_string(value, "digest"),
        parent_model=_optional_string(details, "parent_model"),
        format=_optional_string(details, "format"),
        family=_optional_string(details, "family"),
        families=families,
        parameter_size=_optional_string(details, "parameter_size"),
        quantization_level=_optional_string(details, "quantization_level"),
    )


def _decode_json_object(raw_response: bytes, *, label: str) -> dict[str, object]:
    try:
        payload = json.loads(raw_response.decode("utf-8"))
    except (JSONDecodeError, UnicodeDecodeError) as exc:
        raise LLMResponseError(f"{label} returned malformed JSON.") from exc
    if not isinstance(payload, dict):
        raise LLMResponseError(f"{label} must be a JSON object.")
    return payload


def _http_error_detail(error: urllib.error.HTTPError) -> str:
    try:
        body = error.read().decode("utf-8", errors="replace")
        parsed = json.loads(body)
        if isinstance(parsed, dict) and isinstance(parsed.get("error"), str):
            return parsed["error"]
        return body.strip()
    except (OSError, JSONDecodeError, UnicodeError):
        return ""


def _connection_error(base_url: str, error: BaseException) -> LLMConnectionError:
    reason = error.reason if isinstance(error, urllib.error.URLError) else error
    if isinstance(reason, (socket.timeout, TimeoutError)):
        return LLMConnectionError(
            f"Timed out connecting to Ollama at {base_url}. "
            "Make sure Ollama is installed and running."
        )
    return LLMConnectionError(
        f"Could not connect to Ollama at {base_url}. "
        "Make sure Ollama is installed and running."
    )


def _urlopen(
    request: urllib.request.Request,
    *,
    timeout: float,
):
    return urllib.request.urlopen(request, timeout=timeout)
