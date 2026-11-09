# Run Pinakes AI with Docker Desktop

This deployment runs the Pinakes application in a container while Ollama and
the Markdown Vault remain on the host computer. Streamlit is published only on
the host loopback interface. The Vault is mounted read-only, and Docker uses
separate named volumes for its index/application state and Hugging Face model
cache.

## Prerequisites

- Git
- Docker Desktop (Apple Silicon/arm64 is supported by the multi-architecture
  Python base image)
- Ollama running on the host
- The `qwen3.5:4b` Ollama model
- An existing Markdown Vault

The validated setup used an Apple Silicon Mac with 16 GB of unified memory and
`qwen3.5:4b` running through host Ollama. This is a reference configuration,
not a universal minimum: available RAM and storage requirements depend on the
selected model and the size of the Vault.

Install the Ollama model before starting Pinakes:

```sh
ollama pull qwen3.5:4b
```

## Configure and start

Clone the repository, enter it, and create the local environment file:

```sh
# Available only after the clean-root branch has been reviewed and pushed.
git clone --single-branch --no-tags --branch main \
  https://github.com/yingora/pinakes-ai.git
cd pinakes-ai
cp .env.example .env
```

Edit only `PINAKES_VAULT_PATH` in `.env` and set it to the absolute host path
of the Vault. Do not use `/vault` there; `/vault` is the stable path inside the
container. For example:

```dotenv
PINAKES_VAULT_PATH=/Users/professor/Documents/my-lab-vault
```

Docker mounts that host directory read-only at `/vault`. Keep `/vault` in the
Web application's configuration; do not replace it with the host path in
**Admin / Setup**. On macOS, Docker Desktop may request permission to access or
share the selected Vault directory.

Keep Ollama open and make sure Docker Desktop is running. Then build and start
Pinakes:

```sh
docker compose up --build
```

After the first successful startup, open
[http://127.0.0.1:8501](http://127.0.0.1:8501), then select
**Admin / Setup → Build initial index**. The first setup may take time because
embedding/reranker assets may need to be downloaded and the Vault must be
indexed. The build writes only to the Docker state volume; the source Vault
remains read-only. Downloaded assets remain in the persistent model-cache
volume.

## Stop, restart, and update

Start the existing deployment:

```sh
docker compose up
```

Rebuild and start after deployment source or dependency changes:

```sh
docker compose up --build
```

Stop the application while keeping its index and model cache:

```sh
docker compose down
```

Docker stores generated chunks, Chroma data, graph data, index state, and the
application configuration in the project-scoped `pinakes_state` named volume.
It stores downloaded embedding/reranker assets in `pinakes_models`. Normal
`docker compose down` does not remove them. **Do not use
`docker compose down -v` during ordinary operation:** it deletes the
Docker-managed Pinakes state and model-cache volumes, requiring first-time
setup and indexing again.

## Privacy and network boundaries

- The Vault bind mount is read-only at `/vault`.
- Ollama and `qwen3.5:4b` stay on the host; they are not included in the image.
- Streamlit is bound to `127.0.0.1` on the host and is not exposed to the local
  network.
- Docker state is isolated from the repository's `.pinakes` and `output`
  directories.
- The initial Python image/package build and first Hugging Face model downloads
  require internet access. Normal use is local after those assets exist.

## Troubleshooting Ollama connectivity

The container uses `http://host.docker.internal:11434`, not `localhost`, to
reach host Ollama. First confirm Ollama and the configured model on the host:

```sh
curl http://localhost:11434/api/tags
ollama list
```

Then inspect Pinakes and its health:

```sh
docker compose ps
docker compose logs pinakes
docker compose exec pinakes curl -sS http://host.docker.internal:11434/api/tags
```

If the host command works but the container command fails, restart Ollama and
Docker Desktop. Keep `OLLAMA_BASE_URL` at the Docker Desktop address shown in
`.env.example`. Do not publish Ollama on a public interface. On a non-Docker
Desktop Linux host, `host.docker.internal` is supplied through Compose's
host-gateway mapping, but Ollama must accept connections from that Docker bridge
without being exposed beyond the host firewall.

If Streamlit does not appear, check `docker compose ps` and the logs. A missing
or non-absolute Vault path is reported before Streamlit starts.

If port 8501 is already used by another local application or Streamlit process,
stop that process or choose another `PINAKES_PORT` in `.env`. Open the selected
port through `127.0.0.1`, for example `http://127.0.0.1:8502` when
`PINAKES_PORT=8502`; avoid `localhost` because it may resolve to a different
IPv6 service.

Deployment note: fresh configuration retains ApplicationConfig defaults; container startup preserves saved hierarchy and coverage choices instead of forcing the historical demo profile.

## Final-candidate validation (2026-11-09)

The final Linux arm64 image built successfully with CPU-only PyTorch and passed the full 693-test suite (10 native-PowerShell skips), non-root import checks and Streamlit health checks. The validation container used a read-only fictional Vault, ephemeral state and host loopback port 18561. Production Compose continues to default to port 8501. Set `PINAKES_VAULT_KIND=demo` when using the fictional bundle. These are source-version validation observations, not a build of this newly neutralized candidate. Native Windows and x86_64 container execution remain unverified; see [validation](VALIDATION.md).
