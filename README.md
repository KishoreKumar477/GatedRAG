# Enterprise Multi-Tenant Agentic RAG Platform (`enterprise_agentic_rag`)

A multi-tenant **Agentic Retrieval-Augmented Generation (RAG)** gateway built with **FastAPI**, **LangGraph**, **PostgreSQL (`pgvector`)**, **Redis** and **OpenTelemetry**, designed for local/hybrid execution on **Apple Silicon (M-series) with Ollama**.

The platform enforces identity and clearance boundaries across storage, caching and agent actions, to guard against cross-tenant data leaks, intra-tenant privilege escalation, semantic cache poisoning and unauthorized tool execution.

---

## Contents

- [Architecture](#architecture)
- [Security Model](#security-model)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [API Reference](#api-reference)
- [Testing and Evaluation](#testing-and-evaluation)
- [Configuration](#configuration)

---

## Architecture

```mermaid
flowchart TD
    C["Client / API consumer<br/>Bearer HS256 JWT"] --> GW["FastAPI gateway<br/>JWT verification, tracing"]
    GW --> IG["Input PII redaction"]

    IG -->|"/v1/query"| SC{"Semantic cache hit?<br/>scoped by tenant and role"}
    IG -->|"/v1/agent/*"| SUP["LangGraph supervisor"]

    SC -->|Miss| HR["Hybrid retrieval<br/>dense + full-text, RRF, rerank"]
    SC -->|Hit| OG["Output PII redaction"]

    SUP -->|Question| RW["Retrieval worker"]
    SUP -->|Action| GATE{"user_role >= 3?"}

    RW --> HR
    HR --> DB[("PostgreSQL + pgvector<br/>RLS + clearance filter")]
    DB --> GEN["Grounded generation<br/>with citations"]
    GEN --> OG

    GATE -->|No| DENY["Action denied"]
    GATE -->|Yes| HITL["interrupt: await human approval<br/>Redis checkpoint"]
    HITL -->|"/v1/agent/resume"| EXEC["Apply reviewer decision"]

    EXEC --> OG
    OG --> R["Response"]
```

---

## Security Model

| Control | Module | Behaviour |
|---|---|---|
| **Verified identity** | `src/auth.py` | `tenant_id` and `user_role` supplied in request bodies are rejected. Protected endpoints derive `Principal(sub, tenant_id, user_role)` only from a verified HS256 Bearer JWT. |
| **Row-Level Security** | `src/database.py`, `src/retrieval.py` | Each transaction sets `SET LOCAL app.tenant_id`, and chunks are filtered by `access_level <= user_role` (tiers 1–4). |
| **Isolated semantic cache** | `src/semantic_cache.py` | Entries are namespaced by tenant and role (`semcache:t:{tenant_id}:r:{user_role}:*`) and validated on read. |
| **Two-way PII redaction** | `src/guardrails.py` | Emails, phone numbers, SSNs and secrets/keys are redacted from queries (before embedding and caching) and from LLM output. |
| **Human-in-the-loop actions** | `src/agent_graph.py` | Operational actions are blocked for `user_role < 3`. Authorized requests pause via LangGraph `interrupt()`. Resumption is bound to the originating `(tenant_id, session_id)` and operator clearance. |

---

## Technology Stack

| Layer | Technology | Role |
|---|---|---|
| API gateway | FastAPI, Uvicorn, Pydantic v2 | Async request handling, validation, OpenAPI docs |
| Agent orchestration | LangGraph (`AsyncRedisSaver`) | Supervisor-worker graph, durable checkpoints, HITL |
| Database | PostgreSQL 16 + `pgvector` | Multi-tenant storage, RLS, hybrid search |
| Cache and checkpoints | Redis 7 | Semantic cache and LangGraph state |
| Embeddings | Ollama `nomic-embed-text` | 768-dimensional dense embeddings |
| Reranker | `bge-reranker-v2-m3` | Cross-encoder reranking with circuit-breaker fallback |
| Generation and judge | Ollama `gemma3:4b`, `qwen3.5:9b` | Grounded generation and offline evaluation judge |
| Observability | OpenTelemetry + Arize Phoenix | Traces across retrieval, reranking, caching and LLM calls |

---

## Project Structure

```text
enterprise_agentic_rag/
├── docker-compose.yml          # rag_api, rag_postgres, rag_redis, rag_phoenix
├── Dockerfile                  # Python 3.11 slim image with spaCy and ML dependencies
├── pyproject.toml              # Dependencies and build metadata
├── pytest.ini                  # Pytest configuration
├── .env.example                # Environment variable template
├── src/
│   ├── config.py               # Pydantic BaseSettings
│   ├── auth.py                 # HS256 JWT minting, verification, RBAC dependencies
│   ├── database.py             # Async PostgreSQL pool and RLS context helpers
│   ├── ingest.py               # Chunking, PII scrubbing, embedding, upsert
│   ├── retrieval.py            # Hybrid search, RRF fusion, reranking
│   ├── semantic_cache.py       # Redis cache scoped by (tenant_id, user_role)
│   ├── router.py               # Query complexity and model tier router
│   ├── generator.py            # Citation-enforcing LLM synthesis
│   ├── guardrails.py           # PII detection and redaction
│   ├── agent_graph.py          # Supervisor, retrieval worker, RBAC gate, HITL
│   ├── telemetry.py            # OpenTelemetry tracer and OTLP exporter
│   └── main.py                 # FastAPI entrypoint and routes
├── evals/
│   └── run_rag_eval.py         # Golden-set evaluation gate
└── tests/
    ├── test_phases_1_to_3.py   # Auth, RLS, clearance, cache isolation
    └── test_phase_4_agent.py   # Agent Q&A, RBAC denial, HITL, resume protection
```

---

## Getting Started

### Prerequisites

- Docker Desktop (or Colima / OrbStack) on macOS or Linux
- Ollama running on the host at `http://localhost:11434`

```bash
ollama pull nomic-embed-text:latest
ollama pull gemma3:4b
ollama pull qwen3.5:9b
ollama pull qllama/bge-reranker-v2-m3:q8_0
```

### Start the platform

```bash
cd enterprise_agentic_rag
cp .env.example .env   # then edit the values
docker compose up -d --build
```

Check that the services are healthy:

```bash
docker compose ps
curl -s http://localhost:8000/health
# Expected: {"status":"ok","phase":5}
```

- API docs (Swagger UI): <http://localhost:8000/docs>
- Traces (Arize Phoenix): <http://localhost:6006>

---

## API Reference

### `POST /v1/auth/dev-token`

Mints a scoped HS256 JWT when `APP_ENV` is `local`, `development` or `test`.

> **Warning:** this endpoint issues any tenant and role on request. Never expose a deployment running in these environments to an untrusted network.

```bash
TOKEN=$(curl -s -X POST http://localhost:8000/v1/auth/dev-token \
  -H "Content-Type: application/json" \
  -d '{"sub":"sre-lead@acme.com","tenant_id":"acme_corp","user_role":3}' \
  | python3 -c "import sys, json; print(json.load(sys.stdin)['access_token'])")
```

### `POST /v1/ingest`

Requires `user_role >= 2`. Binds chunks to the caller's `tenant_id` and assigns a minimum `access_level` (1–4).

```bash
curl -X POST http://localhost:8000/v1/ingest \
  -H "Authorization: Bearer $TOKEN" \
  -F "file=@docs/security_audit.md" \
  -F "source_doc_id=acme_sec_audit_q4" \
  -F "access_level=3"
```

### `POST /v1/query`

Runs PII redaction, cache lookup, hybrid retrieval, reranking and grounded synthesis with `[source_doc_id]` citations.

```bash
curl -X POST http://localhost:8000/v1/query \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"session_id": "sess-001", "query": "What is the SEV-2 target ack time?", "top_k": 5}'
```

### `POST /v1/agent/run` and `POST /v1/agent/resume`

Informational requests return cited answers. Operational escalations pause for human approval.

```bash
# 1. Trigger the workflow (returns status="interrupted" for operational actions)
curl -X POST http://localhost:8000/v1/agent/run \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"session_id": "hitl-sess-001", "query": "Escalate SEV-2 latency degradation to on-call engineer."}'

# 2. Resume as an authorized operator in the same tenant
curl -X POST http://localhost:8000/v1/agent/resume \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"session_id": "hitl-sess-001", "approved": true, "reviewer_note": "Verified on-call rotation; approved."}'
```

---

## Testing and Evaluation

```bash
# Phases 1–3: JWT enforcement, RLS isolation, clearance filtering, cache isolation
docker compose exec -T app python - < tests/test_phases_1_to_3.py

# Phase 4: agent Q&A, RBAC denial, HITL persistence, resume protection
docker compose exec -T app python - < tests/test_phase_4_agent.py

# Evaluation gate
docker compose exec -T app python - < evals/run_rag_eval.py
```

The evaluation gate runs golden queries against `/v1/agent/run` and uses `qwen3.5:9b` as a judge for answer faithfulness, fact recall and citation format. It fails if the composite score is below **0.85**.

---

## Configuration

Settings are defined in `src/config.py`.

| Variable | Default | Description |
|---|---|---|
| `APP_ENV` | `local` | `local`, `development`, `test` or `production` |
| `DATABASE_URL` | *(required)* | Non-superuser PostgreSQL DSN, subject to RLS |
| `ADMIN_DATABASE_URL` | none | Privileged DSN for schema migrations |
| `REDIS_URL` | `redis://localhost:6379/0` | Cache and checkpoint store |
| `OLLAMA_BASE_URL` | `http://host.docker.internal:11434` | Host Ollama endpoint |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Embedding model (768 dimensions) |
| `RERANK_MODEL` | `qllama/bge-reranker-v2-m3:q8_0` | Reranker model |
| `CACHE_THRESHOLD` | `0.93` | Minimum cosine similarity for a cache hit |
| `JWT_SECRET_KEY` | `dev-only-...` | HS256 signing secret; override outside local development |
| `JWT_TTL_MINUTES` | `60` | Token lifetime |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | `http://localhost:6006/v1/traces` | Trace collector endpoint |
