# Deployment

Tapal supports two execution modes. **Docker is optional**: the application is
pure Python and the recommended development setup is a local virtualenv with
LM Studio running natively on macOS.

---

## Why Docker exists here (and what it does not do)

An audit of the dependency tree:

| Component | Runs in a container? | Why |
|---|---|---|
| Streamlit dashboard | **Yes** | Pure Python, no native dependency |
| SQLite (`tapal.db`) | **Yes** | A file on disk - needs a volume to persist |
| ChromaDB (`.cache/chroma`) | **Yes** | A directory on disk - needs a volume to persist |
| XP / badge database | **Yes** | A SQLite file - needs the same volume |
| LM Studio | **No** | A macOS desktop application with its own runtime; there is no Linux container image for it |
| Ollama | **No** | A native macOS binary with a Metal-backed runtime |

**Nothing in this project genuinely requires containerisation.** Docker buys
two things and no more:

1. **A reproducible Python environment** - the pinned dependency set, without
   touching the host Python.
2. **An isolated runtime** - the app cannot affect anything else on the
   machine.

It does **not** solve inference. LM Studio and Ollama stay on the host, so a
containerised Tapal has to reach them over the network. That is why the
compose file uses `host.docker.internal` and never `localhost`.

The container image contains one service: the dashboard. There is no database
container (SQLite is a file), no vector-database container (ChromaDB is a
library), and no model container (the model server cannot be containerised on
macOS).

---

## Mode A - native macOS (recommended for development)

This is the primary development path.

### 1. Python environment

```bash
cd tapal
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pip install -r requirements.txt
```

`make install` does the same thing.

### 2. Inference: LM Studio (primary) or Ollama (fallback)

**LM Studio** (primary local provider):

1. Install and start LM Studio.
2. Load the model you want (`google/gemma-4-e2b` is the default in `.env`).
3. Start the local server. Either use the Developer tab in the app, or the
   bundled CLI:

   ```bash
   lms server start          # serves on http://localhost:1234/v1
   lms ps                    # shows the loaded models and their size
   ```

4. Note the model id from `http://localhost:1234/v1/models`. LM Studio uses
   the `publisher/name` form, e.g. `google/gemma-4-e2b`.

```bash
export MODEL_PROVIDER=lmstudio
export MODEL_NAME=google/gemma-4-e2b
export MODEL_BASE_URL=http://localhost:1234/v1
export MODEL_API_KEY=lm-studio
```

Gemma 4 is a hybrid reasoning model: without `reasoning_effort=none` it
spends its whole token budget on a "Thinking Process" block and returns an
empty answer. Tapal sends `none` by default, because a chain of thought
would leak the prompt into the UI. Set `MODEL_REASONING_EFFORT=` (empty) to
leave the server's default alone.

**Ollama** (fallback and benchmark baseline):

```bash
ollama serve
ollama pull lfm3:1.7b

export MODEL_PROVIDER=ollama
export OLLAMA_BASE_URL=http://localhost:11434
export OLLAMA_MODEL=lfm3:1.7b
```

Put the settings in `.env` (`cp .env.example .env`) so they are picked up
automatically.

### 3. Storage

Everything stays local and needs no container:

```
.cache/tapal.db        SQLite article store
.cache/chroma/         ChromaDB vector index
.cache/progress.db     XP, levels, streaks, badges
```

### 4. Run

```bash
tapal scrape     # fetch articles
tapal enrich     # tag and summarise them
make run         # streamlit on http://localhost:8501
```

---

## Mode B - optional Docker deployment

Use this when you want an isolated, reproducible runtime. The inference
server stays on the host.

### 1. Point the container at the host's model server

`localhost` inside a container is the container itself. On macOS the host is
reachable as `host.docker.internal`:

```bash
# LM Studio on the host
export MODEL_PROVIDER=lmstudio
export MODEL_NAME=google/gemma-4-e2b
export MODEL_BASE_URL=http://host.docker.internal:1234/v1
export MODEL_API_KEY=lm-studio

# or Ollama on the host
export MODEL_PROVIDER=ollama
export OLLAMA_BASE_URL=http://host.docker.internal:11434
export OLLAMA_MODEL=lfm3:1.7b
```

The compose file already defaults to `host.docker.internal` for both, and
declares `extra_hosts: host.docker.internal:host-gateway` so the name also
resolves on Linux.

### 2. Build and run

```bash
docker compose up --build
```

The dashboard is on http://localhost:8501. SQLite, ChromaDB and the XP
database live in the named volume `tapal-cache`, so they survive
`docker compose down` and image rebuilds.

### 3. Check the wiring

```bash
docker compose exec tapal python -m tapal.cli providers
```

It must report the provider as reachable. If it says the endpoint is
unreachable, the usual cause is `localhost` where `host.docker.internal` was
needed.

---

## Production (Render)

**Production must not depend on a local Mac or a localhost inference
endpoint.** LM Studio is a desktop application and does not exist on a
Render host, so model serving has to be separated from the application.

`render.yaml` is a Render blueprint that encodes this:

* `MODEL_PROVIDER`, `MODEL_NAME`, `MODEL_BASE_URL` and `MODEL_API_KEY` are
  supplied as environment variables and must point at an endpoint reachable
  from the internet.
* A **persistent disk** is mounted at `/app/.cache`, so SQLite
  (`DB_PATH=/app/.cache/tapal.db`), ChromaDB (`CHROMA_DIR=/app/.cache/chroma`)
  and the XP database (`TAPAL_PROGRESS_DB=/app/.cache/progress.db`) survive a
  redeploy. Without the disk, every deploy would silently lose the article
  store and the vector index.

```bash
# Deploy
cp render.yaml <your-repo>
# Render dashboard -> New -> Blueprint -> select the repository
# then fill in MODEL_NAME, MODEL_BASE_URL and MODEL_API_KEY
```

The container image is the same one used locally: `python -m streamlit run`,
a non-root user, a health check on `/_stcore/health`, and the data
directory declared as a volume.

---

## Which inference endpoint for production?

| Endpoint | Suitable for production? |
|---|---|
| LM Studio on the same Mac | No - it is a desktop application and the host may sleep |
| Ollama on the same Mac | No - same reason, plus no Metal passthrough on most hosts |
| Hosted OpenAI-compatible endpoint | **Yes** - set `MODEL_BASE_URL` to its URL |
| NVIDIA NIM via LiteLLM | **Yes** - set `MODEL_PROVIDER=litellm` and the role models |

The provider abstraction is the same in both cases: only environment
variables change.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `tapal providers` says the endpoint is unreachable | The server is not running | Start LM Studio's server, or `ollama serve` |
| Works natively, fails in Docker | `localhost` used inside the container | Use `host.docker.internal` |
| Model id rejected | LM Studio uses the folder name | Read `http://localhost:1234/v1/models` |
| `json_schema supported=False` | The server does not implement structured output | Fall back to `MODEL_PROVIDER=ollama`, or check `tapal schema-check` |
| Articles disappear after a redeploy | No persistent disk | Mount a disk at `/app/.cache` (see `render.yaml`) |
| Tags come from rules only | The model did not return a valid label | Run `tapal schema-check` and `tapal bench` |
