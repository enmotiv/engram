# Engram

Memory infrastructure that takes, classifies, and connects memories.

Engram stores memories as-is, embeds them across six perceptual dimensions, and builds a typed edge graph between them. Recall scores candidates by convergence across dimensions rather than similarity within one.

Engram does not interpret content, infer anything about the memory's owner, or generate new content. It does perform structural maintenance: similarity-based deduplication of near-identical memories, and LLM-classified typing of edges between existing memories. It never decides what a memory means.

## Status

Engram is an **experimental reference implementation**, maintained on a best-effort basis. Issues and pull requests are welcome, but there is no guaranteed response time and no support commitment. Pin a version if you depend on it.

Several mechanisms are implemented but **off by default** and enabled per mechanism through `ENGRAM_FLAG_*` settings: context-scaffolded retrieval, retrieval-induced forgetting, attractor settling, metaplasticity, STDP sequence learning, and hourly activation decay.

Engram is the open memory substrate. Its author also builds a proprietary interpretive layer on top of it, called Enmotiv. Engram does not depend on Enmotiv, and anyone can build their own layer against the same API.

## Quick Start

```bash
# 1. Start PostgreSQL with pgvector and create the app's database role
docker compose up -d db db-roles

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure and run
cp .env.example .env  # set OPENROUTER_API_KEY and DATABASE_URL
uvicorn engram.main:app --host 0.0.0.0 --port 8000
```

## First Memory

```bash
# Create a memory
curl -X POST http://localhost:8000/v1/memories \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"content": "User prefers dark mode", "source_type": "conversation"}'

# Recall it
curl -X POST http://localhost:8000/v1/recall \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"cue": "interface preferences"}'
```

## Architecture

Engram embeds each memory into six dimensions (temporal, emotional, semantic, sensory, action, procedural), then retrieves by convergence across those dimensions. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## API Reference

Full endpoint documentation with request/response schemas and curl examples. See [docs/API.md](docs/API.md).

## Security

Tenant isolation via Row-Level Security, API key authentication, vector-as-PII policy. See [docs/SECURITY.md](docs/SECURITY.md).

## Extensions

Plugin system for adding routes and background jobs. See [docs/EXTENSIONS.md](docs/EXTENSIONS.md).

## Contributing

Dev setup, test commands, code style. See [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md).

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
