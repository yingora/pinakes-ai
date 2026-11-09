import io
import json
import socket
import urllib.error
from collections.abc import Sequence

import pytest

from pinakes import llm
from pinakes.llm import (
    ChatModel,
    LLMConnectionError,
    LLMResponseError,
    OllamaChatModel,
    OllamaClient,
)
from pinakes.prompting import ChatMessage


class FakeHTTPResponse:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def __enter__(self) -> "FakeHTTPResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self.payload


def valid_response(**overrides: object) -> bytes:
    payload: dict[str, object] = {
        "model": "qwen3:4b",
        "message": {"role": "assistant", "content": "Grounded answer [S1]."},
    }
    payload.update(overrides)
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def messages() -> list[ChatMessage]:
    return [
        ChatMessage("system", "Policy"),
        ChatMessage("user", "Question with café"),
    ]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"model_name": " "}, "model_name"),
        ({"model_name": "m", "base_url": " "}, "base_url"),
        ({"model_name": "m", "timeout_seconds": 0}, "timeout_seconds"),
        ({"model_name": "m", "temperature": -0.1}, "temperature"),
        ({"model_name": "m", "keep_alive": " "}, "keep_alive"),
    ],
)
def test_constructor_validation(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        OllamaChatModel(**kwargs)  # type: ignore[arg-type]


def test_construction_is_lazy_and_protocol_compatible(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm, "_urlopen", lambda *args, **kwargs: pytest.fail("network"))
    model = OllamaChatModel("model", base_url="http://localhost:11434///")

    assert isinstance(model, ChatModel)
    assert model.model_name == "model"
    assert model.base_url == "http://localhost:11434"


def test_request_endpoint_json_timeout_and_utf8(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    def fake_urlopen(request: object, *, timeout: float) -> FakeHTTPResponse:
        seen["request"] = request
        seen["timeout"] = timeout
        return FakeHTTPResponse(valid_response())

    monkeypatch.setattr(llm, "_urlopen", fake_urlopen)
    model = OllamaChatModel(
        "qwen3:4b",
        base_url="http://localhost:11434/",
        timeout_seconds=17,
        temperature=0.25,
        keep_alive="5m",
    )

    response = model.chat(messages())

    request = seen["request"]
    assert request.full_url == "http://localhost:11434/api/chat"  # type: ignore[union-attr]
    assert request.method == "POST"  # type: ignore[union-attr]
    assert request.headers["Content-type"] == "application/json"  # type: ignore[union-attr]
    payload = json.loads(request.data.decode("utf-8"))  # type: ignore[union-attr]
    assert payload == {
        "model": "qwen3:4b",
        "messages": [
            {"role": "system", "content": "Policy"},
            {"role": "user", "content": "Question with café"},
        ],
        "stream": False,
        "think": False,
        "options": {"temperature": 0.25},
        "keep_alive": "5m",
    }
    assert seen["timeout"] == 17
    assert response.content == "Grounded answer [S1]."


def test_keep_alive_is_omitted_and_usage_fields_are_parsed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = valid_response(
        done_reason="stop",
        prompt_eval_count=12,
        eval_count=7,
        total_duration=99,
    )
    captured: list[object] = []

    def fake_urlopen(request: object, *, timeout: float) -> FakeHTTPResponse:
        captured.append(request)
        return FakeHTTPResponse(payload)

    monkeypatch.setattr(llm, "_urlopen", fake_urlopen)
    response = OllamaChatModel("model").chat(messages())
    request_payload = json.loads(captured[0].data.decode("utf-8"))  # type: ignore[union-attr]

    assert "keep_alive" not in request_payload
    assert response.done_reason == "stop"
    assert response.prompt_eval_count == 12
    assert response.eval_count == 7
    assert response.total_duration == 99


def test_structured_timing_thinking_and_generation_options_are_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = valid_response(
        load_duration=10,
        prompt_eval_duration=20,
        eval_duration=30,
        created_at="2026-08-18T00:00:00Z",
        message={
            "role": "assistant",
            "content": "Grounded answer [S1].",
            "thinking": "not stored by benchmark",
        },
    )
    captured: list[object] = []

    def fake_urlopen(request: object, *, timeout: float) -> FakeHTTPResponse:
        captured.append(request)
        return FakeHTTPResponse(payload)

    monkeypatch.setattr(llm, "_urlopen", fake_urlopen)
    response = OllamaChatModel(
        "model",
        temperature=0.0,
        top_p=0.9,
        seed=42,
        num_predict=512,
        think=False,
    ).chat(messages())
    request_payload = json.loads(captured[0].data.decode("utf-8"))  # type: ignore[union-attr]

    assert request_payload["options"] == {
        "temperature": 0.0,
        "top_p": 0.9,
        "seed": 42,
        "num_predict": 512,
    }
    assert request_payload["think"] is False
    assert response.load_duration == 10
    assert response.prompt_eval_duration == 20
    assert response.eval_duration == 30
    assert response.created_at == "2026-08-18T00:00:00Z"
    assert response.thinking_output_present is True


def test_json_mode_requests_structured_ollama_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[object] = []

    def fake_urlopen(request: object, *, timeout: float) -> FakeHTTPResponse:
        captured.append(request)
        return FakeHTTPResponse(valid_response(done_reason="stop"))

    monkeypatch.setattr(llm, "_urlopen", fake_urlopen)
    OllamaChatModel("model", json_mode=True).chat(messages())
    request_payload = json.loads(captured[0].data.decode("utf-8"))  # type: ignore[union-attr]
    assert request_payload["format"] == "json"


def test_ollama_inventory_show_and_version_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, str, object]] = []

    def fake_urlopen(request: object, *, timeout: float) -> FakeHTTPResponse:
        seen.append((request.full_url, request.method, request.data))  # type: ignore[union-attr]
        if request.full_url.endswith("/api/tags"):  # type: ignore[union-attr]
            payload = {
                "models": [
                    {
                        "name": "qwen3.5:4b",
                        "model": "qwen3.5:4b",
                        "modified_at": "2026-01-01T00:00:00Z",
                        "size": 123,
                        "digest": "sha256:abc",
                        "details": {
                            "format": "gguf",
                            "family": "qwen",
                            "families": ["qwen"],
                            "parameter_size": "4B",
                            "quantization_level": "Q4_K_M",
                        },
                    }
                ]
            }
        elif request.full_url.endswith("/api/show"):  # type: ignore[union-attr]
            payload = {"details": {"family": "qwen"}, "model_info": {"ctx": 32768}}
        else:
            payload = {"version": "0.12.0"}
        return FakeHTTPResponse(json.dumps(payload).encode())

    monkeypatch.setattr(llm, "_urlopen", fake_urlopen)
    client = OllamaClient(base_url="http://localhost:11434/")

    models = client.list_models()
    shown = client.show_model("qwen3.5:4b")
    version = client.version()

    assert models[0].name == "qwen3.5:4b"
    assert models[0].digest == "sha256:abc"
    assert models[0].size == 123
    assert models[0].parameter_size == "4B"
    assert models[0].quantization_level == "Q4_K_M"
    assert shown["model_info"] == {"ctx": 32768}
    assert version == "0.12.0"
    assert json.loads(seen[1][2].decode()) == {"model": "qwen3.5:4b"}  # type: ignore[union-attr]


def test_ollama_inventory_optional_metadata_can_be_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        llm,
        "_urlopen",
        lambda *args, **kwargs: FakeHTTPResponse(
            json.dumps({"models": [{"name": "minimal"}]}).encode()
        ),
    )

    model = OllamaClient().list_models()[0]

    assert model.name == "minimal"
    assert model.model == "minimal"
    assert model.digest is None
    assert model.size is None


def test_ollama_inventory_accepts_model_only_name_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        llm,
        "_urlopen",
        lambda *args, **kwargs: FakeHTTPResponse(
            json.dumps({"models": [{"model": "model-only:latest"}]}).encode()
        ),
    )

    model = OllamaClient().list_models()[0]

    assert model.name == "model-only:latest"
    assert model.model == "model-only:latest"


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (b"{bad", "malformed JSON"),
        (b"[]", "JSON object"),
        (json.dumps({}).encode(), "missing 'models'"),
        (json.dumps({"models": [{}]}).encode(), "missing a non-empty name"),
    ],
)
def test_ollama_inventory_invalid_responses_are_clear(
    monkeypatch: pytest.MonkeyPatch,
    payload: bytes,
    message: str,
) -> None:
    monkeypatch.setattr(
        llm,
        "_urlopen",
        lambda *args, **kwargs: FakeHTTPResponse(payload),
    )

    with pytest.raises(LLMResponseError, match=message):
        OllamaClient().list_models()


def test_ollama_unload_and_running_model_confirmation_use_local_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[object] = []

    def fake_urlopen(request: object, *, timeout: float) -> FakeHTTPResponse:
        seen.append(request)
        if request.full_url.endswith("/api/generate"):  # type: ignore[union-attr]
            payload = {
                "model": "model-a",
                "done": True,
                "done_reason": "unload",
            }
        else:
            payload = {"models": [{"name": "model-b"}]}
        return FakeHTTPResponse(json.dumps(payload).encode())

    monkeypatch.setattr(llm, "_urlopen", fake_urlopen)
    client = OllamaClient()

    response = client.unload_model("model-a")
    running = client.list_running_models()

    unload_request = seen[0]
    assert unload_request.full_url.endswith("/api/generate")  # type: ignore[union-attr]
    assert json.loads(unload_request.data.decode()) == {  # type: ignore[union-attr]
        "model": "model-a",
        "keep_alive": 0,
        "stream": False,
    }
    assert response["done_reason"] == "unload"
    assert running == ("model-b",)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (b"{bad", "malformed JSON"),
        (b"[]", "JSON object"),
        (json.dumps({}).encode(), "missing 'message'"),
        (json.dumps({"message": {}}).encode(), "assistant content"),
        (json.dumps({"message": {"content": "  "}}).encode(), "assistant content"),
    ],
)
def test_invalid_responses_are_clear(
    monkeypatch: pytest.MonkeyPatch,
    payload: bytes,
    message: str,
) -> None:
    monkeypatch.setattr(
        llm,
        "_urlopen",
        lambda *args, **kwargs: FakeHTTPResponse(payload),
    )
    with pytest.raises(LLMResponseError, match=message):
        OllamaChatModel("model").chat(messages())


@pytest.mark.parametrize(
    "error",
    [
        urllib.error.URLError(ConnectionRefusedError()),
        urllib.error.URLError(socket.timeout()),
        TimeoutError(),
    ],
)
def test_connection_and_timeout_errors_are_project_owned(
    monkeypatch: pytest.MonkeyPatch,
    error: BaseException,
) -> None:
    def fail(*args: object, **kwargs: object) -> object:
        raise error

    monkeypatch.setattr(llm, "_urlopen", fail)
    with pytest.raises(LLMConnectionError, match="Ollama"):
        OllamaChatModel("model").chat(messages())


def test_http_model_not_found_has_pull_guidance(monkeypatch: pytest.MonkeyPatch) -> None:
    error = urllib.error.HTTPError(
        "http://localhost/api/chat",
        404,
        "Not Found",
        {},
        io.BytesIO(b'{"error":"model not found"}'),
    )

    def fail(*args: object, **kwargs: object) -> object:
        raise error

    monkeypatch.setattr(llm, "_urlopen", fail)
    with pytest.raises(LLMResponseError, match=r"ollama pull missing"):
        OllamaChatModel("missing").chat(messages())


@pytest.mark.parametrize(
    ("input_messages", "message"),
    [
        ([], "messages cannot be empty"),
        ([ChatMessage("tool", "x")], "unsupported role"),
        ([ChatMessage("user", " ")], "cannot be empty"),
    ],
)
def test_message_validation(
    input_messages: Sequence[ChatMessage],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        OllamaChatModel("model").chat(input_messages)
