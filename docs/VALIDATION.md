# Release validation

All observations below were executed on 2026-11-09 against the new independently initialized showcase repository. No old research refs or Actions runs were imported. CI for every subsequent tip is available in [GitHub Actions](https://github.com/yingora/pinakes-ai/actions/workflows/ci.yml).

## Independent GitHub CI

[Run 42608654943](https://github.com/yingora/pinakes-ai/actions/runs/42608654943), source `11ef0129b20accd637c27375d1f152a8ecd0e1b7`:

| Runner | Python | Result | Test time |
| --- | --- | --- | --- |
| Ubuntu | 3.11 | 693 passed, 10 skipped | 5.95s |
| Ubuntu | 3.12 | 693 passed, 10 skipped | 7.97s |
| Windows | 3.11 | 703 passed | 19.08s |
| Windows | 3.12 | 703 passed | 18.41s |

Native PowerShell cases run on Windows and are skipped on Unix. Regression success verifies engineering behavior, not semantic correctness for arbitrary questions. Source-line tests include 300 mixed Markdown configurations.

## Fresh clone and installation

Cloned the new GitHub repository into a separate directory and created a new Python 3.12 virtual environment without system site packages. The README constrained `.[dev,web]` installation and `pip check` succeeded. Regression result: **693 passed, 10 skipped in 9.84s**, macOS arm64. The resolver selected macOS PyTorch 2.15.0; CI and Docker explicitly selected CPU PyTorch 2.13.0. Transitive dependencies are resolved rather than globally locked.

## Fictional model smoke

The fresh clone scanned three Markdown documents into four chunks, constructed a three-node/one-edge Wikilink graph, and built a schema-3 index. Search ranked the owner evidence first. `scripts/validate_demo.py` then rebuilt a separate runtime and verified all chunk spans against original document lines, excluding YAML metadata. Cached embedding/reranker assets and host Ollama `qwen3.5:4b` were used offline; weights are not bundled.

- Owner question: Mira Chen, citation `Aurora Project.md`, original lines **7–12**, no unknown labels; 12.51s.
- Unsupported camera serial number: insufficient-evidence abstention, no citation; 0.99s.
- Full application smoke including index preparation: 19.24s.

These are two synthetic smoke observations, not a model-quality benchmark or controlled latency study. Generated prose can contain unnecessary qualifications; citation validity alone does not establish full semantic entailment. A new held-out, human-reviewed quality evaluation remains future work.

## Docker

Built a new Linux arm64 image from the showcase source, including project and third-party license notices. An isolated container ran as UID 999, mounted only the fictional Vault read-only, used separate writable state, bound host loopback port 18571, passed `pip check`, and returned `ok` from Streamlit health. The container was stopped after verification; no existing state volumes were removed. This validates build/startup, not a fresh container-model download or Docker GPU execution.

## Remaining limits

A full fresh-machine Windows installer/model-download/browser workflow and x86_64 Docker runtime remain manual validation tasks. Historical aggregate metrics are documented separately in RESEARCH-RESULTS.md and are not assigned to this corrected runtime. No weights, raw evaluation logs or private research metadata are distributed.

## Windows fixture isolation fix

A subsequent documentation/image-notice commit exposed a nondeterministic test fixture: the simulated child PID 4321 happened to belong to a real Windows runner process, so the unmocked fingerprint lookup returned a genuine creation timestamp. The launcher correctly persisted that timestamp, but the test expected no fingerprint (702 passed, one failed in Windows Python 3.11). The fake-process fixture now isolates fingerprint probes from host processes, and the launch test explicitly covers both missing and present fingerprints. Runtime process-ownership checks were retained unchanged. The corrected suite has one additional parameterized case; its exact-tip result is available in Actions.
