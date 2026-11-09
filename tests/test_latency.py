import time

from pinakes.latency import LatencyTrace
from pinakes.llm import ChatResponse


def test_trace_records_stages_counts_reuse_and_ollama_metadata() -> None:
    trace = LatencyTrace(
        initial_route="fast",
        route="fast",
        intent="factual",
        embedding_model_reused=True,
        index_reused=True,
    )
    with trace.measure("dense_retrieval"):
        time.sleep(0.001)
    trace.final_evidence_count = 1
    trace.final_context_characters = 400
    trace.record_ollama(
        ChatResponse(
            "Answer [S1].",
            "model",
            prompt_eval_count=100,
            eval_count=12,
            load_duration=10,
            prompt_eval_duration=2_000_000_000,
            eval_duration=3_000_000_000,
        )
    )

    diagnostics = trace.finalize()

    assert diagnostics.stage_seconds["dense_retrieval"] > 0
    assert diagnostics.stage_seconds["ollama_prompt_evaluation"] == 2.0
    assert diagnostics.stage_seconds["ollama_generation"] == 3.0
    assert diagnostics.generated_token_count == 12
    assert diagnostics.ollama_already_resident is True
    assert diagnostics.to_dict()["route"] == "fast"

