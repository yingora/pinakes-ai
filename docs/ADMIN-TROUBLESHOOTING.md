# Pinakes Windows administration and troubleshooting

## Deployment model

Distribute Pinakes as an extracted release archive; Git is not part of the
laboratory workflow. The destination must be user-writable because the private
runtime, configuration, models, index, and logs live beneath the release folder.
Do not deploy under `Program Files` unless permissions are deliberately changed.

Run `install-pinakes.bat`. Optional unattended selection arguments are:

```powershell
install-pinakes.bat -VaultPath "D:\Laboratory Vault" -SkipLaunch
install-pinakes.bat -UseDemo -SkipLaunch
```

The setup is idempotent. It reuses the downloaded installers, installed
Pinakes-managed Python runtime, package cache, Hugging Face cache, Ollama
models, configuration, and a
compatible index. Rerunning it after an interrupted initial build explicitly
recovers by rebuilding only the selected Pinakes index artifacts. It never
deletes the Vault.

After indexing, setup disables model-hub access and runs one local Ask smoke
check before declaring the deployment ready.

## What setup downloads

Online first setup may contact:

- `www.python.org` for the signed Python 3.12.10 per-install runtime;
- `pypi.org` and `files.pythonhosted.org` for application wheels;
- `ollama.com` for the signed Windows installer;
- `registry.ollama.ai` for `qwen3.5:4b` (about 3.4 GB);
- `huggingface.co` for the MiniLM embedding and CrossEncoder reranker assets
  (roughly 100 MB each for the files used by Sentence Transformers).

The Python/application environment measured about 1.5 GB in the development
baseline. Ollama documents up to 4 GB for its Windows binary installation. The
installer conservatively requires 12 GB free before a fresh setup; actual use
depends on wheel versions, Ollama GPU components, model revisions, and index
size. No administrator rights are normally required: Python is installed inside
Pinakes, or an existing compatible 64-bit Python 3.12 is used only to create
`.pinakes/runtime/environment`. Global packages and `PATH` are never changed,
and daily launch always uses the Pinakes-managed interpreter. Ollama installs
per-user. Corporate execution policies, proxies, or
endpoint controls may still require IT assistance.

## Persistent locations

All paths are derived from the extracted release directory; no developer path is
hard-coded.

| Asset | Location |
|---|---|
| Installed private Python | `.pinakes/runtime/python` |
| Isolated environment bootstrapped from compatible Python | `.pinakes/runtime/environment` |
| Application configuration | `.pinakes/app-config.json` |
| Embedding/reranker cache | `.pinakes/models/huggingface` |
| Chroma index | `.pinakes/index` |
| Graph | `.pinakes/graph.json` |
| Index state | `.pinakes/index-state.json` |
| Interrupted-update journal | `.pinakes/update-journal.json` |
| Chunks snapshot | `output/chunks.json` |
| Startup/support log | `.pinakes/logs/pinakes-startup.log` |
| Ollama binaries | normally `%LOCALAPPDATA%\Programs\Ollama` |
| Ollama models | normally `%USERPROFILE%\.ollama\models`, or `OLLAMA_MODELS` |

The startup log records readiness, asset, Ollama, index, and launch failures. It
does not log Vault document contents, evidence context, questions, answers, or
secrets.

## Readiness states and actions

| State | Administrator action |
|---|---|
| Application not prepared | Rerun `install-pinakes.bat`. |
| Ollama missing | Rerun setup; it downloads and silently installs signed Ollama. |
| Ollama installed but stopped | Open Ollama or relaunch Pinakes; the launcher attempts a local start. |
| `qwen3.5:4b` missing | Rerun setup. Daily startup never pulls it. |
| Embedding/reranker missing | Rerun setup. Daily Ask cannot download them. |
| Vault not configured/missing | Rerun setup with the correct existing folder. |
| Initial index required | Rerun setup to perform the explicit first build. |
| Maintenance required | Review the diagnostic detail; use Admin / Setup for an explicit rebuild. |
| Recovery required | Preserve the journal for diagnosis, then use explicit administrator setup/rebuild. |

For a machine-readable result after installation:

Use `Pinakes.bat` for normal operation. It automatically selects the prepared
interpreter from one of the two runtime locations above and never falls back to
a system Python during daily use.

If the signed private Python installer returns Windows Installer code 1603,
setup scans again for compatible Python 3.12. When found, it creates the
isolated environment and continues. When none is found, setup stops with the
cached installer path and preserves `.pinakes/logs/python-installer.log` for
diagnosis; rerunning setup reuses the cached installer.

These are support commands; ordinary users use the `.bat` launchers.

Setup first probes `http://localhost:11434/api/tags`. A healthy API is reused
immediately. Otherwise, setup reuses an existing Ollama process or starts one
server when no Ollama process exists, then polls for up to 120 seconds and
performs a final API probe. It reports failure only after that bounded wait.
An already-listed `qwen3.5:4b` is never pulled again.

Streamlit binds only to `127.0.0.1:8501`. The launcher records its process ID,
Windows process-creation fingerprint, installation root, port, and the verified
Streamlit listener identity when the listener is a child process. The live
fingerprints must still match before a process is treated as managed; legacy PID
records require matching process-tree lineage plus either a Pinakes command
line/managed-runtime executable or a Python listener with a healthy Streamlit
endpoint. A healthy tracked instance is opened instead of
duplicated; an unhealthy tracked instance may be restarted only after ownership
verification. If an untracked application owns 8501, Pinakes does not terminate
it and exits with an actionable diagnostic.

## Index safety and shutdown

The deployment layer calls the existing `IncrementalIndexer`; it has no separate
index path. A successful unchanged launch reports `embedded_chunks = 0`.
Changed files use `update(rebuild=False)`. Compatibility mismatches and retained
journals stop automatic maintenance. No silent destructive rebuild occurs during
daily startup.

Use `Stop-Pinakes.bat` to send a normal stop request only to a process whose
identity, installation root, and port match the tracked Pinakes record.
Shutdown resolves the current 8501 listener dynamically, verifies its lineage
when the recorded launcher PID differs, stops only that verified Pinakes process
tree, and waits for the listener to release the port. A stale record is removed
and reported as not running; an unrelated listener is left untouched.
Initial/incremental indexing completes before Streamlit is launched, so
the daily web process does not own an in-progress startup index transaction.
Unrelated processes and Ollama are deliberately left running.

## Future full offline release layout

Large artifacts are intentionally absent from Git. A future release builder can
place them at these manifest-defined paths:

```text
deployment/bundle/
  python-3.12.10-amd64.exe
  OllamaSetup.exe
  wheelhouse/
    <Pinakes and every transitive Windows wheel>
  models/
    huggingface/
      <complete cache for both canonical model IDs>
    ollama/
      <approved qwen3.5:4b import/model-store artifacts>
```

The current installer already prefers the bundled signed Python/Ollama
installers and a populated wheelhouse. Completing a fully offline first install
still requires a release-build process that freezes every transitive wheel,
copies and verifies the two Hugging Face snapshots into the expected cache, and
imports or prepositions an Ollama model artifact under the exact
`qwen3.5:4b` name. The same readiness checks then validate those artifacts; no
application redesign is needed.

## Privacy and security

Only setup contacts external download services. Daily launch sets
`PINAKES_OFFLINE=1`, `HF_HUB_OFFLINE=1`, and `TRANSFORMERS_OFFLINE=1`, and only
accepts the canonical loopback Ollama URL. Hugging Face and Chroma telemetry are
explicitly disabled. There is no telemetry, analytics,
remote error reporting, cloud inference, hosted embeddings, API key, or Vault
upload.
