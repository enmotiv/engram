# Changelog

All notable changes to Engram are documented here. This project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Tenants: owners are grouped into tenants. Migration 009 gives every existing
  owner a tenant of its own, so behaviour is unchanged until owners are grouped.
- Tenant-scoped API keys: may read every owner in their tenant (recall with
  `owner_ids` / `all_owners`); still write only as their own owner.
- Provenance: `derived_from_owners` on `POST /v1/memories` (tenant keys).
- Admin: `POST /v1/admin/tenants`, `POST /v1/admin/owners/{id}/move`,
  `DELETE /v1/admin/owners/{id}`; `tenant_id` on provision, `scope` on keys.
- Recall results include `score` (and `owner_id` for recall across owners).
- `scripts/check_tenant_isolation.py`: end-to-end isolation check.
- `exclude_types` on `POST /v1/recall`: per-request type exclusion.
- Frozen owners (migration 010): `POST /v1/admin/owners/{id}/freeze` and
  `/unfreeze`. Background jobs skip frozen owners, so an owner's data can be
  kept as an archive.
- Hard delete by memory: `DELETE /v1/memories/{id}?hard=true` and
  `POST /v1/memories/hard-delete` (up to 500 ids). Removes the memory, its
  edges and its provenance rows in one transaction; the key owner's memories
  only. Soft delete stays the default.

### Changed
- `ENGRAM_RETRIEVAL_EXCLUDE_TAGS` is empty in `.env.example` and
  `docker-compose.yml`, so recall excludes nothing unless the deployment or
  the request says so. Deployments that relied on the old example value should
  set it explicitly or send `exclude_types`.
- Type exclusion reads the `metadata_type` column first, then legacy
  `metadata.type`, the same as `metadata_type` filtering.
- Row-level security now has one policy per command. Reads may span a
  tenant for tenant-scoped keys; writes are always limited to the session's
  own owner. Edges must connect memories of their own owner.
- Admin secret comparison is constant-time.

## [1.0.0] - 2026-03-08

### Added

- **Core schema**: Memory nodes with 6 vector dimensions (temporal, emotional, semantic, sensory, action, procedural), typed edges with per-axis classification
- **Write path**: Content dedup via SHA-256, 6-axis embedding via OpenRouter, salience scoring from emotional vector
- **Read path**: Multi-axis vector search, convergence scoring, spreading activation (1-hop with excitatory/inhibitory/associative/temporal/modulatory edges), post-filtering, reconsolidation
- **Dreamer**: LLM-based edge classification across all 6 axes, activation decay, edge weight decay, near-duplicate detection with edge transfer, low-weight edge pruning
- **API surface**: REST API with `POST /v1/memories`, `GET /v1/memories/:id`, `GET /v1/memories` (cursor pagination), `DELETE /v1/memories/:id`, `POST /v1/recall`, `GET /v1/health`, `GET /v1/stats`
- **Authentication**: Bearer token API keys with SHA-256 hashing, per-key rate limits
- **Rate limiting**: In-memory sliding-window per key, separate read/write buckets
- **Tenant isolation**: Row-Level Security on memory_nodes and edges, application-level owner_id filtering
- **Observability**: Structured JSON logging via structlog, ContextVar-based correlation_id and owner_id injection, Span timing with WARNING/ERROR thresholds, `?trace=true` retrieval diagnostics, Prometheus metrics (recall/write/embed/dreamer histograms, error counter, node/edge/activation gauges)
- **Error handling**: Standard error schema on all endpoints, Pydantic 422→400 remapping, generic 500 handler that logs but never leaks
- **Extension system**: Plugin loading via `ENGRAM_EXTENSIONS` env var
- **Test suite**: Unit tests (math, scoring, validation), integration tests (write/read/CRUD), tenant isolation tests, Dreamer tests, security tests (auth, injection, rate limiting)
- **Documentation**: README, ARCHITECTURE, API reference, SECURITY, EXTENSIONS, CONTRIBUTING, CHANGELOG
