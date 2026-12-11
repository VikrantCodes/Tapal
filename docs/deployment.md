# Deployment

Tapal is a **native Python application**. There is no container image, no
`docker compose` file and no container in the deployment path: the dashboard,
the SQLite store, the ChromaDB index and the CLI all run directly on the host.

---

## Why there is no Docker

An audit of every runtime dependency:

| Component | Where it runs | Containerisable? |
|---|---|---|
| Streamlit dashboard | Native Python | Technically yes, but it buys nothing here |
| SQLite (`tapal.db`) | A file on disk | A container would still need a volume for it |
| ChromaDB (`.cache/chroma`) | A directory on disk | A container would still need a volume for it |
| XP / badge database | A SQLite file | Same |
| **LM Studio** | macOS desktop application | **No** - there is no Linux image for it |
| **Ollama** | Native macOS binary with a Metal runtime | **No** |

The model server can never live in a container, so a containerised Tapal would
have packaged the app while its most important dependency stayed outside,
reached over `host.docker.internal`. That is more moving parts, not fewer.

The remaining benefit - a reproducible Python environment - is already
provided by the pinned dependency set in `requirements.txt` and
`pyproject.toml`, plus a virtualenv. A container added a build step, a volume
to manage and a second way for things to break, in exchange for nothing.

**Conclusion: Docker was removed.** The repository is native-only.

---

## Mode A - native macOS (the only supported local mode)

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
automatically. The model can also be switched **from the dashboard**: the
model picker in the top bar lists every model the active provider serves.

### 3. Storage

Everything stays local and needs no container:

```
.cache/tapal.db        SQLite article store
.cache/chroma/         ChromaDB vector index
.cache/progress.db     XP, levels, streaks, badges
.cache/settings.json   UI settings (the selected model)
```

### 4. Run

```bash
tapal scrape     # fetch articles
tapal enrich     # tag and summarise them
make run         # streamlit on http://localhost:8501
```

---

## Production (Render)

**Production must not depend on a local Mac or a localhost inference
endpoint.** LM Studio is a desktop application and does not exist on a Render
host, so model serving has to be separated from the application.

`render.yaml` is a Render blueprint that uses Render's **native Python
buildpack** - no container image:

* `buildCommand` installs the pinned dependencies into Render's Python
  environment.
* `startCommand` launches Streamlit, bound to `0.0.0.0` so Render can reach
  it, with no browser-usage statistics.
* A **persistent disk** is mounted at `/app/.cache`, so SQLite
  (`DB_PATH=/app/.cache/tapal.db`), ChromaDB (`CHROMA_DIR=/app/.cache/chroma`)
  and the XP database (`TAPAL_PROGRESS_DB=/app/.cache/progress.db`) survive a
  redeploy. Without the disk, every deploy would silently lose the article
  store and the vector index.
* `MODEL_PROVIDER`, `MODEL_NAME`, `MODEL_BASE_URL` and `MODEL_API_KEY` are
  supplied as environment variables and must point at an endpoint reachable
  from the internet.

```bash
# Deploy
cp render.yaml <your-repo>
# Render dashboard -> New -> Blueprint -> select the repository
# then fill in MODEL_NAME, MODEL_BASE_URL and MODEL_API_KEY
```

The Python version is pinned with `runtime.txt`.

### Which inference endpoint for production?

| Endpoint | Suitable for production? |
|---|---|
| LM Studio on the same Mac | No - it is a desktop application and the host may sleep |
| Ollama on the same Mac | No - same reason, plus no Metal passthrough on most hosts |
| Hosted OpenAI-compatible endpoint | **Yes** - set `MODEL_BASE_URL` to its URL |
| NVIDIA NIM via LiteLLM | **Yes** - set `MODEL_PROVIDER=litellm` and the role models |

The provider abstraction is the same in both cases: only environment
variables change.

### Any other PaaS

The same three rules apply on every platform:

1. **Storage must be on a persistent volume.** Point `DB_PATH`, `CHROMA_DIR`
   and `TAPAL_PROGRESS_DB` at it.
2. **The inference endpoint must be reachable from the internet.** Never
   `localhost`.
3. **Start the app with** `streamlit run src/tapal/app.py --server.address=0.0.0.0 --server.port=$PORT --server.headless=true`.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `tapal providers` says the endpoint is unreachable | The server is not running | `lms server start`, or `ollama serve` |
| Model id rejected | LM Studio uses `publisher/name` | Read `http://localhost:1234/v1/models` |
| `json_schema supported=False` | The server does not implement structured output | Fall back to `MODEL_PROVIDER=ollama`, or check `tapal schema-check` |
| The model returns an empty answer | A reasoning model is spending its budget on thinking | `MODEL_REASONING_EFFORT=none` (the default) |
| Articles disappear after a redeploy | No persistent volume | Point `DB_PATH` and `CHROMA_DIR` at a persistent disk |
| Tags come from rules only | The model did not return a valid label | Run `tapal schema-check` and `tapal bench` |
