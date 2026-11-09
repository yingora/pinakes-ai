import pytest

from pinakes import embeddings
from pinakes.embeddings import DEFAULT_EMBEDDING_MODEL, SentenceTransformerEmbeddingProvider


class FakeSentenceTransformer:
    instances: list["FakeSentenceTransformer"] = []

    def __init__(
        self,
        model_name: str,
        device: str | None = None,
        cache_folder: str | None = None,
        local_files_only: bool = False,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.cache_folder = cache_folder
        self.local_files_only = local_files_only
        self.max_seq_length = 512
        self.encode_calls: list[dict[str, object]] = []
        FakeSentenceTransformer.instances.append(self)

    def get_sentence_embedding_dimension(self) -> int:
        return 2

    def encode(
        self,
        texts: list[str],
        *,
        batch_size: int,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
        prompt: str | None = None,
    ) -> list[list[float]]:
        self.encode_calls.append(
            {
                "texts": texts,
                "batch_size": batch_size,
                "normalize_embeddings": normalize_embeddings,
                "convert_to_numpy": convert_to_numpy,
                "prompt": prompt,
            }
        )
        return [[float(index), float(len(text))] for index, text in enumerate(texts)]


@pytest.fixture(autouse=True)
def fake_sentence_transformer(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeSentenceTransformer.instances = []
    monkeypatch.setattr(embeddings, "_sentence_transformer_class", lambda: FakeSentenceTransformer)


def test_provider_uses_default_model_name() -> None:
    provider = SentenceTransformerEmbeddingProvider()

    assert provider.model_name == DEFAULT_EMBEDDING_MODEL


def test_model_loads_lazily() -> None:
    SentenceTransformerEmbeddingProvider()

    assert FakeSentenceTransformer.instances == []


def test_model_name_and_device_are_passed_to_sentence_transformer() -> None:
    provider = SentenceTransformerEmbeddingProvider("lab/model", device="cpu")

    provider.embed_query("sample query")

    assert len(FakeSentenceTransformer.instances) == 1
    assert FakeSentenceTransformer.instances[0].model_name == "lab/model"
    assert FakeSentenceTransformer.instances[0].device == "cpu"


def test_deployment_environment_uses_owned_cache_and_forbids_downloads(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PINAKES_MODEL_CACHE", str(tmp_path / "模型 cache"))
    monkeypatch.setenv("PINAKES_OFFLINE", "1")

    SentenceTransformerEmbeddingProvider().load()

    model = FakeSentenceTransformer.instances[0]
    assert model.cache_folder == str(tmp_path / "模型 cache")
    assert model.local_files_only is True


def test_embed_documents_preserves_input_order_and_returns_lists() -> None:
    provider = SentenceTransformerEmbeddingProvider()

    vectors = provider.embed_documents(["alpha", "beta", "gamma"])

    assert vectors == [[0.0, 5.0], [1.0, 4.0], [2.0, 5.0]]
    assert all(isinstance(vector, list) for vector in vectors)
    assert all(isinstance(value, float) for vector in vectors for value in vector)


def test_embed_documents_empty_sequence_returns_empty_list() -> None:
    provider = SentenceTransformerEmbeddingProvider()

    assert provider.embed_documents([]) == []
    assert FakeSentenceTransformer.instances == []


def test_embed_documents_rejects_single_string_before_model_initialization() -> None:
    provider = SentenceTransformerEmbeddingProvider()

    with pytest.raises(TypeError, match="not a single string"):
        provider.embed_documents("hello")

    assert FakeSentenceTransformer.instances == []


def test_embed_query_returns_single_vector() -> None:
    provider = SentenceTransformerEmbeddingProvider()

    vector = provider.embed_query("one query")

    assert vector == [0.0, 9.0]
    assert all(isinstance(value, float) for value in vector)


def test_embeddings_request_normalization_and_batch_size() -> None:
    provider = SentenceTransformerEmbeddingProvider(batch_size=2)

    provider.embed_documents(["alpha", "beta", "gamma"])

    call = FakeSentenceTransformer.instances[0].encode_calls[0]
    assert call["texts"] == ["alpha", "beta", "gamma"]
    assert call["batch_size"] == 2
    assert call["normalize_embeddings"] is True
    assert call["convert_to_numpy"] is True


def test_empty_document_text_raises_value_error() -> None:
    provider = SentenceTransformerEmbeddingProvider()

    with pytest.raises(ValueError, match="document text at index 1 cannot be empty"):
        provider.embed_documents(["valid", "   "])

    assert FakeSentenceTransformer.instances == []


def test_empty_query_text_raises_value_error() -> None:
    provider = SentenceTransformerEmbeddingProvider()

    with pytest.raises(ValueError, match="query text cannot be empty"):
        provider.embed_query("")

    with pytest.raises(ValueError, match="query text cannot be empty"):
        provider.embed_query("   ")

    assert FakeSentenceTransformer.instances == []


@pytest.mark.parametrize("batch_size", [0, -1])
def test_invalid_batch_size_raises_value_error(batch_size: int) -> None:
    with pytest.raises(ValueError, match="batch_size must be greater than zero"):
        SentenceTransformerEmbeddingProvider(batch_size=batch_size)


def test_model_instance_is_reused() -> None:
    provider = SentenceTransformerEmbeddingProvider()

    provider.embed_query("first")
    provider.embed_query("second")

    assert len(FakeSentenceTransformer.instances) == 1
    assert len(FakeSentenceTransformer.instances[0].encode_calls) == 2


def test_provider_exposes_runtime_metadata_and_adjustable_batch_size() -> None:
    provider = SentenceTransformerEmbeddingProvider(device="cpu", batch_size=16)

    provider.load()
    provider.set_batch_size(4)

    assert provider.embedding_dimension == 2
    assert provider.max_sequence_length == 512
    assert provider.requested_device == "cpu"
    assert provider.resolved_device == "cpu"
    assert provider.batch_size == 4


def test_empty_prompt_explicitly_disables_model_packaged_prompts() -> None:
    provider = SentenceTransformerEmbeddingProvider(prompt="")

    provider.embed_documents(["same path for documents and queries"])
    provider.embed_query("same path for documents and queries")

    assert FakeSentenceTransformer.instances[0].encode_calls[0]["prompt"] == ""
    assert FakeSentenceTransformer.instances[0].encode_calls[1]["prompt"] == ""
