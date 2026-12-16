# Pinakes AI

**A local, evidence-grounded assistant for Markdown research knowledge.** Pinakes combines hybrid retrieval, bounded document-link expansion, local cross-encoder reranking and an Ollama language model. Answers expose source documents, headings and original line ranges so a researcher can inspect the evidence.

Pinakes is an AI/LLM engineering and research prototype with a working local retrieval-augmented generation pipeline, incremental indexing and inspectable evidence provenance. It does not claim general factual accuracy or autonomous scientific reasoning.

**Engineering evidence:** automated regression coverage runs on Ubuntu and Windows with Python 3.11/3.12. [View CI results](https://github.com/yingora/pinakes-ai/actions/workflows/ci.yml). See [validation details](docs/VALIDATION.md) for measured results and limits.

**Start here:** [three-minute fictional demo](docs/DEMO.md) · [validation](docs/VALIDATION.md) · [research results](docs/RESEARCH-RESULTS.md) · [license](LICENSE)

## Problem and approach

Research knowledge is often distributed across Markdown notes. A useful assistant must retrieve the right evidence, preserve its original location, and make unsupported answers inspectable rather than simply generate plausible text. Pinakes explores a local-first RAG approach to this problem using synthetic research notes.

## Project contributions

- **Retrieval and ranking:** dense and BM25 retrieval, reciprocal-rank fusion, bounded document-link expansion and cross-encoder reranking.
- **Evidence provenance:** heading-aware parsing and source-line mapping, with citation labels tied to the evidence actually supplied to the model.
- **Engineering reliability:** incremental indexing, interruption recovery, a reusable application service, local deployment and cross-platform regression tests.
- **Experimental analysis:** comparison of chunking, candidate fusion, evidence retention and reranking interventions, including negative results and their limitations.

## Evaluation at a glance

| Evaluation | Recorded result | What it establishes |
| --- | --- | --- |
| Showcase regression suite (2026-11-09) | 693 passed / 10 skipped on Ubuntu; 703 passed on Windows | Engineering regression coverage, not answer accuracy |
| Fictional end-to-end smoke | Correct owner with original source lines; abstention on an unsupported serial-number question | Two illustrative cases, not a quality benchmark |
| Historical synthetic retrieval experiment | MRR 0.8696 at the 2000/250 character setting | Corpus-specific baseline, not a score for the showcase |
| Historical rendered-evidence audit | 66/157 targets retained (42.04%) | Evidence can be lost between retrieval and generation |

**Research takeaway:** retrieving relevant candidates is not enough. What reaches the final model context must be measured separately. In the historical experiments, quota-based fusion and need-aware reranking did not improve the recorded target-retention results.

See [validation](docs/VALIDATION.md) for the dated showcase checks, [research results](docs/RESEARCH-RESULTS.md) for metric definitions and negative experiments, and [the fictional demo](docs/DEMO.md) for a reproducible walkthrough. A fresh held-out quality evaluation of the current showcase remains future work.

## System architecture

```mermaid
flowchart TD
    A[Markdown Vault: read-only source] --> B[Front matter exclusion and heading-aware parsing]
    B --> C[Chunks: 2000 characters / 250 overlap]
    C --> D[Local MiniLM embeddings and Chroma]
    C --> E[BM25 lexical index]
    C --> F[Bounded Wikilink document graph]
    Q[Question] --> P[Deterministic planning and route budgets]
    P --> D
    P --> E
    D --> R[Reciprocal-rank fusion]
    E --> R
    R --> G[Optional graph and role/scope adjustment]
    F --> G
    G --> CE[Global-query CrossEncoder]
    CE --> S[Bounded evidence assembly and context]
    S --> L[Local Ollama generation]
    L --> V[Citation checks and answer sanitation]
    V --> UI[Streamlit answer, sources and evidence]
```

`PinakesApplication` owns readiness, safe incremental maintenance and resource reuse. Streamlit delegates to that service; the CLI reuses the same ingestion/retrieval/answer components. FAST routes may bypass reranking, while STANDARD and SYNTHESIS have bounded candidate, evidence and generation budgets. Hierarchical candidates are an opt-in research switch. The graph is a document/Wikilink graph, not a verified semantic ontology.

## Technical stack and algorithms

| Layer | Implementation |
| --- | --- |
| Runtime and application | Python 3.11+, dataclasses, Streamlit, standard-library HTTP client |
| Ingestion | markdown-it-py; heading/block boundaries; explicit original-source spans |
| Dense retrieval | `sentence-transformers/all-MiniLM-L6-v2`, Sentence Transformers, persistent Chroma |
| Lexical retrieval | BM25 with identifier-aware tokenization |
| Rank fusion | Reciprocal-rank fusion, `sum(1 / (k + rank))`, rather than mixing incompatible raw scores |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` over bounded query/candidate pairs |
| Evidence | Deduplication, role/scope handling, bounded assembly and deterministic context compression |
| Generation | Host Ollama; default `qwen3.5:4b`; explicit model override supported |
| Provenance | Application-owned `[S1]` labels, source path, heading, chunk ID and original one-based line range |
| Persistence | Content hashes, incremental snapshot, compatibility fingerprint and interruption journal |
| Optional feedback | Local SQLite counts and explicit ratings; disabled by default, no raw content storage |
| Deployment | Non-root Docker image, CPU-only PyTorch; Windows launch/install scripts |

The chunk ceiling and overlap are measured in **characters**, not tokens. Index updates embed changed documents and reuse unchanged snapshots. The recovery journal prevents a partially completed update from being treated as a healthy index. Index schema **3** requires an explicit rebuild of previous indexes after the parsing/citation fix; see [migration](docs/INDEX-MIGRATION.md).

## Quick start

Use a virtual environment; Python 3.12 is the deployment reference. Install Ollama separately and explicitly prepare the generation model:

```bash
git clone https://github.com/yingora/pinakes-ai.git
cd pinakes-ai
python -m venv .venv
source .venv/bin/activate
python -m pip install -c deployment/constraints.txt '.[dev,web]'
ollama pull qwen3.5:4b
streamlit run streamlit_app.py
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. Alternatively, use the supplied installer described below.

In **Admin / Setup**, select `deployment/demo-vault`, choose the fictional demo type, save configuration with a separate writable runtime directory, and explicitly build the index. Initial preparation needs internet for the embedding and reranker assets. Ask **“Who owns the Aurora project?”** and inspect the cited original lines. The bundled Aurora notes and names are fictional and are the only supplied Vault.

After model preparation, offline startup is supported:

```bash
PINAKES_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 streamlit run streamlit_app.py
```

Normal Ask does not pull Ollama models. Do not set offline flags before the initial cache preparation and expect missing assets to be downloaded.

### CLI and reproducible fictional retrieval smoke

```bash
python -m pinakes.cli scan --vault deployment/demo-vault --output artifacts/chunks.json
python -m pinakes.cli graph-build --chunks artifacts/chunks.json --output artifacts/graph.json
python -m pinakes.cli index --input artifacts/chunks.json --persist-dir artifacts/index
python -m pinakes.cli search --query 'Who owns Aurora?' --persist-dir artifacts/index --top-k 3
python -m pinakes.cli ask --question 'Who owns the Aurora project?' \
  --chunks artifacts/chunks.json --persist-dir artifacts/index --graph artifacts/graph.json
python -m pinakes.cli evaluate --help
python -m pytest -q -rs
```

`benchmarks/demo_cases.json` contains two fictional source-level retrieval cases for exercising the evaluator. It is a smoke fixture, not a quality benchmark. Generated artifacts stay outside the source Vault. For a graph-free CLI answer, pass `--retrieval-mode reranked`.

## Docker deployment

```bash
cp .env.example .env
# Edit PINAKES_VAULT_PATH to an absolute host path.
# For the fictional Demo Vault also set PINAKES_VAULT_KIND=demo.
docker compose up --build
```

Open [localhost:8501](http://127.0.0.1:8501), then explicitly build the initial index in Admin. Docker binds the UI to host loopback, mounts the Vault read-only, and keeps state/model cache in separate named volumes. Ollama runs on the host through `host.docker.internal`. The Docker build selects CPU-only PyTorch from its [official CPU wheel index](https://download.pytorch.org/whl/cpu/torch/) to avoid unused CUDA downloads. GPU container deployment is outside this profile.

See [Docker guide](docs/DOCKER.md) for setup, readiness and troubleshooting. `docker compose down` preserves volumes; do not remove volumes unless you intend to discard generated state.

## Windows deployment

Copy the repository/release into a user-writable folder and run `install-pinakes.bat`. It prepares an isolated runtime and model assets, then offers an existing Vault or the fictional demo. Later use `Pinakes.bat` and `Stop-Pinakes.bat`. Daily launch uses offline settings and does not silently pull models.

See [installation](docs/INSTALL-WINDOWS.md) and [administrator guide](docs/ADMIN-TROUBLESHOOTING.md). Python regression tests cover configuration, paths and process ownership; native PowerShell and installer behavior still require an actual Windows run. The clean candidate passed native PowerShell regression scenarios in Windows CI on Python 3.11 and 3.12. A full fresh-machine installer/model-download/browser-start workflow is still a separate manual validation task.

## Evaluation and reproducibility

The maintainer confirms that all historical Vault and evaluation data were self-constructed **Fake Vault / Synthetic Data**; no confidential real laboratory Vault was used. Fictional people and experimental records are test fixtures. The default demonstration ships the small fictional Aurora Vault rather than the full historical research corpus.

| Historical experiment | Recorded observation | Research conclusion |
| --- | --- | --- |
| Chunk size | 2000/250: MRR 0.8696; macro final evidence proxy recall 44.19% | Keep this corpus-specific baseline; larger ceilings produced identical chunks |
| Candidate fusion | F0/F1/F2 chunk proxy recall 57.96/56.05/54.14% | Quota/interleaved variants regressed |
| Rendered evidence | 66/157 targets survived, 42.04% | Candidate recall can overstate what reaches generation |
| Need-aware reranking | Global/need-aware/protected retained 66/64/63 targets | Do not promote the interventions |

These are observations from the historical research pipeline on synthetic fixtures, not scores of the corrected showcase runtime. **57.96% chunk proxy recall and 42.04% rendered-context target recall are different metrics.** The old parser, route settings and candidate pools differ from this version. Full definitions, the 72-case suite composition, timing limitations and aggregate snapshot are in [research results](docs/RESEARCH-RESULTS.md).

The retained regression suite checks engineering behavior, not arbitrary-question accuracy. Run `python -m pytest -q -rs` and use `scripts/validate_demo.py` with a fresh `--runtime` and `--output` to reproduce the fictional smoke after preparing model assets. New quality claims require a fresh controlled/held-out evaluation and human source-support review.

## Tests and provenance

Regression coverage includes front matter exclusion, BOM/CRLF, original line mapping, chunk overlap, citation-label binding, schema migration, incremental recovery, graph bounds, retrieval/reranking, local model transport, application reuse, Web UI and SQLite feedback. Synthetic unit fixtures keep normal tests independent of large historical research outputs. [Validation](docs/VALIDATION.md) separates completed tests from unexecuted Windows checks.

To enable content-free metadata and usefulness ratings, set `PINAKES_INTERACTION_DB` to an absolute local SQLite path before launching Streamlit. The optional store records timestamps, UUIDs, counts and explicit ratings; it never stores question, answer, source text, comments or exception payloads. There is no automatic upload/export.

## Known limitations and publication status

- Citation-label validity does not establish semantic entailment or answer correctness. Verify the original source before relying on an answer.
- Local models can be wrong; deterministic query planning and exact-field classification can miss relevant evidence. Evidence can be lost during bounded candidate selection or context assembly.
- Character budgets can truncate evidence. Line ranges identify original enclosing spans, not character-perfect subranges after compression.
- Front matter metadata is excluded rather than used as searchable structured fields. Preambles preceding the first body heading may not enter heading-based chunks.
- This is a single-deployment local application without authentication or document-level access control. Treat retrieved text as untrusted input; prompt instructions alone are not a complete prompt-injection defense.
- Direct deployment dependencies are constrained; transitive dependencies are recorded in validation artifacts rather than fully locked across all platforms.
- No YAGO dump, ontology store, internal Vault, real logs or raw historical evaluation outputs are supplied. Generic benchmark engines remain available for user-authorized datasets.
- The showcase starts from a clean-root code candidate. Historical research branches remain in a separate private research repository, with their data confirmed synthetic by the maintainer; see [publication boundaries](docs/PUBLICATION-BOUNDARIES.md).
- Third-party libraries and model weights retain their own terms; see [third-party notices](THIRD_PARTY_NOTICES.md). Model weights and upstream training datasets are not bundled here.

The next research step is a held-out reranker comparison with frozen candidate pools and budgets, using rendered-context target retention, semantic evidence review, regression counts and warm/cold latency. Negative results are retained as research findings rather than promoted to production features.

## License and attribution

Original Pinakes AI code, documentation and project-authored synthetic fixtures in this distribution use the [MIT License](LICENSE). Separately installed software and models retain their own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
