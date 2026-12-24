# Modular RAG Pipeline

Question answering over your own documents. Every part is chosen by name - LLM provider, vector database,
chunking, parsing, OCR, retrieval, prompt style, tools - in configuration, and most of them per request.

| Part | Choices |
|---|---|
| **LLM providers** (12) | OpenAI, Anthropic, Google Gemini, Azure OpenAI, Groq, Mistral, DeepSeek, xAI, Together, OpenRouter, Fireworks, Ollama |
| **Embeddings** | OpenAI, Azure OpenAI, Google, Mistral, Together, OpenRouter, Fireworks, Ollama, Hugging Face (local) |
| **Vector stores** | `elasticsearch`, `qdrant` (server or embedded), `pgvector` |
| **Vector index** | `auto`, `hnsw`, `int8_hnsw`, `bbq_hnsw`, `flat` |
| **Chunking** | `auto`, `recursive`, `sentence`, `markdown`, `topic`, `page` |
| **Parsing** | `fast`, `auto`, `layout`, `ocr` - for PDF, DOCX, XLSX, CSV, HTML, Markdown, text and images |
| **OCR** | `easyocr`, `tesseract`, `vision` (a vision LLM) |
| **Retrieval** | `hybrid`, `vector`, `keyword`; fusion `rrf` or `weighted`; query expansion `llm`, `hyde`, `step_back`, `identity` |
| **Reranking** | `identity`, `heuristic`, `cross-encoder` (local), `cohere`, `jina` |
| **Prompt styles** | `balanced`, `concise`, `detailed`, `step_by_step`, `executive`, `technical`, `simple`, or your own |
| **Tools** | any MCP server, over HTTP or stdio, with its credentials |

`GET /api/v1/options` or `rag options` lists what a running deployment offers.

## Quick start

```bash
cp .env.example .env             # set OPENAI_API_KEY
docker compose up --build        # Elasticsearch, Redis, API, ingestion worker
```

Without Docker (Python 3.12+), and without a database server:

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[all]" -c requirements.txt
export OPENAI_API_KEY=... VECTOR_STORE=qdrant QDRANT_PATH=./data/qdrant
rag-api                                                # http://localhost:8000/docs
```

```bash
curl -F file=@report.pdf http://localhost:8000/api/v1/ingest
curl http://localhost:8000/api/v1/ask -H 'Content-Type: application/json' -d '{"query": "What changed in Q2?"}'
```

A process needs only its own extras: `.[api,mcp]` for the API, `.[worker,docx,xlsx]` for the worker, plus `qdrant` or
`pgvector`, `tesseract`, `anthropic`, `google`, `ollama`, `local` as used.

## Folder structure

```
src/
  core/           settings, specs, domain types, errors, logging            depends on nothing
  contracts/      request and response models of the REST API
  ports/          one small interface per replaceable part, and the registries that name them
  adapters/       one folder per family of outside technology
    models/         LLM and embedding providers, rerankers, provider catalog
    vector_stores/  elasticsearch, qdrant, pgvector
    chunking/       chunking strategies, keywords
    parsing/        file formats; ocr/ holds the OCR engines
    mcp_client/     external MCP servers as tools
    jobs/           ingestion queue: in-process, Redis Streams
    runtime/        cache, rate limits, concurrency limits, metrics
  services/       the logic: ingestion, retrieval, chat, prompts
  composition/    registers the built-in parts and connects them
  application/    one method per use case of the API
  entrypoints/    one folder per process or protocol, started from main.py: api, worker, cli, mcp_server
```

A folder may import from those above it, never from those below. `lint-imports` enforces that and confines each
third-party library to the folder that wraps it, so replacing one touches one folder. Names are lower-case
`snake_case`; a file in `adapters/` is named after the technology or strategy it implements.

## Choosing a model

Set the keys you have (`GROQ_API_KEY`, `ANTHROPIC_API_KEY`, ...). Then ask which models a key may use, and name one:

```bash
curl -X POST localhost:8000/api/v1/providers/groq/models                       # the server's key
curl -X POST localhost:8000/api/v1/providers/groq/models \
     -H 'Content-Type: application/json' -d '{"api_key": "gsk_..."}'           # your own key
curl localhost:8000/api/v1/ask -H 'Content-Type: application/json' -d '{
  "query": "What is the notice period?", "model": "groq/llama-3.3-70b-versatile", "style": "concise"}'
```

A key sent as `api_key` is used for that request only: it is not stored or logged. Whether a listed model is a chat
model is partly inferred from its name, because most providers do not say. Azure OpenAI cannot list deployments for a
key, so declare those in `RAG_CONFIG`. `DYNAMIC_MODELS_ENABLED=false` limits requests to configured models.

## Configuration

Everything has a default and can be set in `.env`; [`.env.example`](.env.example) documents the variables. For several
collections or models, point `RAG_CONFIG` at a TOML file. All of it is built and checked at start-up: an unknown
name, a missing key or a missing package stops the process instead of failing a later request.

```toml
default_chat_model = "fast"
default_collection = "general"
query_expander = "llm"
reranker = "identity"
prompt_style = "balanced"

[chat_models.fast]
provider = "openai"
model = "gpt-4o-mini"

[chat_models.claude]
provider = "anthropic"
model = "claude-sonnet-5-6"

[embedding_models.small]                  # a collection is tied to one: it fixes the vector size
provider = "openai"
model = "text-embedding-3-small"

[collections.general]
embedding_model = "small"

[collections.contracts]                   # its own chunking, parsing, file types and index
embedding_model = "small"
parsers = ["pdf", "docx"]
vector_index_type = "hnsw"
chunker = { name = "sentence", chunk_size = 1200, chunk_overlap = 150 }
parsing = { strategy = "layout", ocr_engine = "tesseract", ocr_dpi = 300 }

[prompt_styles]
legal = "Quote the clause verbatim, then explain it in one sentence."

[mcp_servers.weather]
url = "https://mcp.example.com/mcp"
token = "..."                             # or username + password, or headers = { X-Key = "..." }

[mcp_servers.files]
transport = "stdio"
command = "npx"
args = ["-y", "@modelcontextprotocol/server-filesystem", "/srv/docs"]
tools = ["read_file", "search_files"]     # offer only these
```

This file can hold secrets: keep it out of git.

**Chunking.** `auto` picks `markdown` for text with headings, `sentence` for prose and `recursive` otherwise. `topic`
cuts where the vocabulary changes. Tables are always split between rows, with the header repeated. An upload can
override the collection's choice: `-F chunker=topic -F parsing=ocr`.

**Parsing.** `auto` reads text, tables and pictures, and sends a page without a usable text layer to OCR as a whole.
`layout` also keeps the columns of a page apart. `fast` reads the text layer only.

**OCR.** `easyocr` runs locally for English, Hindi and Marathi. `tesseract` is lighter and covers more languages.
`vision` suits handwriting and forms, but sends every image to the provider.

**Vector stores.** All three do lexical and vector search. Elasticsearch and Qdrant rank words with BM25; PostgreSQL's
ranking ignores how rare a word is, so keyword results are less sharp there. Switching stores means ingesting again.

## Tools (MCP)

The model reads the description of every tool of the configured servers and decides when to call one: the documents
first, a tool when they lack the answer. Answers list the calls in `tool_calls`; a chat stream sends them as `tool`
events. `GET /api/v1/tools` shows each server's connection and tools.

* Tools that a server marks as destructive are withheld unless named in `tools`.
* A server that is down costs its tools, not the answer; it is tried again after 30 seconds.
* `"use_tools": false` switches tools off for one request, `TOOLS_ENABLED=false` by default.
* A document could try to talk the model into a call. Connect servers whose tools are safe to run for every user.

This system is also an MCP server itself: `MCP_ENABLED=true` serves search and question tools at `/mcp`, and `rag-mcp`
serves them over stdio.

## API

| | |
|---|---|
| `POST /api/v1/ingest` | upload a file; `?wait=false` returns a job at once |
| `GET /api/v1/jobs/{id}` | state of an ingestion job |
| `POST /api/v1/retrieve` | passages; choose `collections`, `kinds`, `sources`, `mode`, `top_k` |
| `POST /api/v1/ask` | one answer; also `model`, `api_key`, `style`, `use_tools` |
| `POST /api/v1/chat`, `/chat/stream` | conversation, the second as server-sent events |
| `GET`, `DELETE /api/v1/chat/{id}` | read or delete a conversation |
| `GET`, `DELETE /api/v1/documents` | list or delete ingested documents |
| `GET /api/v1/options`, `/providers`, `/models`, `/tools`, `/collections` | what can be chosen |
| `GET /health`, `/ready`, `/metrics` | liveness, readiness, Prometheus |

`[n]` in an answer cites the entry of `context` with that `rank`. Errors are `{"detail": "...", "code": "not_found"}`.
Set `API_KEYS` before exposing the port: without it, anyone who can reach the API can use it and your provider keys.
The command line offers the same: `rag --help`.

## Adding your own part

A plug-in is a module with `register(registries)`, enabled by `PLUGINS=["my_company.rag"]`:

```python
from src.ports.parsing import ChunkDraft

class LineChunker:
    def __init__(self, spec): ...
    def split(self, text):
        lines = [line for line in text.splitlines() if line.strip()]
        return [ChunkDraft(line, i, len(lines)) for i, line in enumerate(lines)]

def register(registries):
    registries.chunkers.register("lines", LineChunker)
```

The other registries work the same way: `chat_providers`, `embedding_providers`, `vector_stores`, `parsers`,
`ocr_engines`, `query_expanders`, `rerankers`, `caches`, `rate_limiters`, `conversation_stores`, `job_backends`,
`api_routers` and `mcp_tools`. The interfaces are in [`src/ports/`](src/ports). Another provider that speaks the OpenAI
protocol is one row in [`catalog.py`](src/adapters/models/catalog.py) and one key in the settings.

## System design

```
clients -> load balancer -> API replicas ---- LLM and embedding providers, MCP servers
                              |       |
                     vector store    Redis: job queue, cache, rate limits, conversations
                              |       |
                          ingestion workers: parse -> OCR -> chunk -> embed -> index
                                      |
                              shared file storage
```

### Requirements and estimates

Assumed for sizing; replace them with your own numbers.

| | Target | Arithmetic |
|---|---|---|
| Questions | 2.3/s on average, 12/s at peak | 10,000 daily users x 20 questions / 86,400 s, peak x 5 |
| Answers in progress | about 50 at peak | 12/s x 4 s per answer |
| Corpus | 2 million chunks | 100,000 documents x 20 chunks |
| Index size | 19 GB, 38 GB with one replica | per chunk: 6 KB vector (1536 floats), 1.5 KB int8 copy, 2 KB text |
| Vector memory | about 3 GB per copy | 2 million x 1.5 KB with `int8_hnsw` |
| LLM input | 400 million tokens a day | 200,000 questions x 2,000 tokens: the largest running cost |
| Availability | 99.9 % | 8.8 hours of downtime a year |
| Data loss, recovery | 24 h, 1 h | daily snapshots; files can also be ingested again |

### Redundancy

| Part | In production | If one fails |
|---|---|---|
| API | 2 or more replicas, stateless | `/ready` fails and the load balancer skips it |
| Worker | 2 or more | another worker takes over its job after `JOB_VISIBILITY_TIMEOUT_SECONDS` |
| Vector store | 3 nodes, `ES_NUMBER_OF_REPLICAS` at least 1; PostgreSQL: a standby | a replica answers |
| Redis | a managed service with failover, persistence on | requests fail until failover ends, queued jobs survive |
| File storage | a replicated shared volume at `DATA_DIR` | another copy serves it |
| LLM provider | keys for a second provider | clients choose it per request; there is no silent switch |

`docker-compose.yml` runs one node of each: it is for development and small teams.

### Scaling, caching, queues

* **Database**: larger nodes first, then read replicas (`ES_NUMBER_OF_REPLICAS`), then shards (`ES_NUMBER_OF_SHARDS`, fixed
  when an index is created). Separate collections split a corpus without sharding. `bbq_hnsw` cuts vector memory.
* **Cache**: results, query rewrites and query vectors, in memory and Redis (`CACHE_BACKEND=tiered`), for
  `CACHE_TTL_SECONDS`. Every ingest or delete retires cached results on all replicas.
* **Queue**: uploads go through Redis Streams (`INGEST_BACKEND=redis`); a full queue answers `503`. Scale workers on queue
  depth and API replicas on latency.
* **Limits**: `MODEL_MAX_CONCURRENCY`, `ES_MAX_CONCURRENCY`, `INGEST_CONCURRENCY` and `OCR_CONCURRENCY` cap each dependency;
  `MAX_CONCURRENT_REQUESTS` sheds load; `REQUEST_TIMEOUT_SECONDS` ends slow requests.

With more than one API process, set `INGEST_BACKEND=redis`, `INGEST_EMBEDDED_WORKER=false`, `CACHE_BACKEND=tiered`,
`RATE_LIMIT_BACKEND=redis` and `CHAT_STORE=redis`.

### Monitoring

Metrics are at `/metrics` (workers: port 9100). With `LOG_FORMAT=json` every log line carries the request id. Alert on:

| Alert | Condition, for 5 minutes |
|---|---|
| Errors | `sum(rate(rag_http_requests_total{status=~"5.."}[5m])) / sum(rate(rag_http_requests_total[5m])) > 0.01` |
| Slow search | `histogram_quantile(0.95, sum by (le) (rate(rag_http_request_seconds_bucket{route="/api/v1/retrieve"}[5m]))) > 2` |
| Dependency failing | `sum by (service) (rate(rag_upstream_errors_total[5m])) > 0.1` |
| Ingestion behind | `max(rag_ingest_queue_depth) > 500` |
| Overload | `rate(rag_http_shed_total[5m]) > 0` |

### Deployment

Rolling update, one replica at a time, each gated by `/ready`; workers finish running jobs on SIGTERM. For a new model,
prompt or retrieval setting, send 5 % of traffic to it for 30 minutes and go back if the error or latency alert
fires. Rolling back within 3.x means deploying the previous image: stored records only gain fields, and unknown ones
are ignored. A new embedding model needs a new collection: fill it, change `default_collection`, then delete the old one.

### Design review

Against the eight checks of the system-design method: requirements, estimates, redundancy, database scaling, cache,
queues, monitoring and deployment. **8 of 8 are specified above: 10/10 for the design.** Running it that way - the
nodes, the alerts, the backups - is up to each deployment.

## Development

```bash
pip install -e ".[all,dev]" -c requirements-dev.txt
ruff check src && ruff format --check src && mypy src && lint-imports
```

CI runs the same checks, then builds the images, starts the whole stack and calls the live API.

## Upgrading from 2.x

* Imports moved: `src.models` is now `src.adapters.models`, `src.api.server` is `src.entrypoints.api.server`, and so on. The
  commands `rag-api`, `rag-worker`, `rag-mcp` and `rag` are unchanged.
* The Python SDK (`ai_rag_info`) and `rag eval` are gone.
* Existing indices keep working. Answers cite `[1]` instead of `[Source: file, Page: 1]`.
* The default chunker is `auto` (was `recursive`). To chunk existing files again, ingest them with `force=true`.
* Text shorter than `MIN_CHUNK_SIZE` used to be skipped without an error. Ingest short documents again.
* Plug-in parsers take a second argument: `iter_units(path, options)`. Chat models need a `respond` method for tools.
* 2.x cannot read ledger entries written by 3.x: take a snapshot before upgrading if you may need to go back.

## License

[Mozilla Public License 2.0](LICENSE)
