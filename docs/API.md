# API Reference

Base URL: `http://localhost:8000/v1`

All endpoints except `/v1/health` require authentication via `Authorization: Bearer <api_key>`.

---

## Authentication

```
Authorization: Bearer eng_your_api_key_here
```

API keys are SHA-256 hashed before storage. The hash is compared on each request to resolve the owner. Revoked keys are rejected.

### Rate Limits

Per-key sliding window (default 60 seconds):
- **Writes** (POST, PUT, PATCH, DELETE): 100/minute
- **Reads** (GET): 500/minute

Rate limit info is returned in response headers:
```
X-RateLimit-Remaining: 99
X-RateLimit-Reset: 1709913600
```

When rate limited, the response includes:
```
Retry-After: 45
```

---

## POST /v1/memories

Create a new memory.

### Request

```json
{
  "content": "User prefers dark mode for all interfaces",
  "source_type": "conversation",
  "session_id": "optional-uuid",
  "metadata": {"key": "value"}
}
```

| Field | Type | Required | Constraints |
|-------|------|----------|-------------|
| content | string | yes | 1-4096 chars |
| source_type | string | yes | conversation, event, observation, correction, system |
| session_id | uuid | no | Groups memories by session |
| metadata | object | no | Arbitrary JSON |
| derived_from_owners | uuid[] | no | Tenant-scoped keys only. Owners in the same tenant this memory was derived from; recorded as provenance (see `DELETE /v1/admin/owners/{id}`) |

### Response (201)

```json
{
  "data": {
    "id": "01912345-6789-7abc-def0-123456789abc",
    "salience": 0.72
  }
}
```

### Errors

- **400** `INVALID_INPUT` — Validation failed
- **409** `DUPLICATE_CONTENT` — Content already exists (includes `existing_id`)

```bash
curl -X POST http://localhost:8000/v1/memories \
  -H "Authorization: Bearer YOUR_KEY" \
  -H "Content-Type: application/json" \
  -d '{"content": "User prefers dark mode", "source_type": "conversation"}'
```

---

## GET /v1/memories/{id}

Fetch a single memory by ID.

### Response (200)

```json
{
  "data": {
    "id": "01912345-...",
    "content": "User prefers dark mode",
    "content_hash": "a1b2c3...",
    "activation_level": 0.85,
    "salience": 0.72,
    "source_type": "conversation",
    "session_id": null,
    "metadata": {},
    "created_at": "2024-06-01T12:00:00+00:00",
    "last_accessed": "2024-06-01T14:30:00+00:00",
    "access_count": 3
  }
}
```

### Errors

- **404** `NOT_FOUND` — Memory does not exist or is deleted

```bash
curl http://localhost:8000/v1/memories/01912345-6789-7abc-def0-123456789abc \
  -H "Authorization: Bearer YOUR_KEY"
```

---

## GET /v1/memories

List memories with cursor pagination.

### Parameters

| Param | Type | Default | Description |
|-------|------|---------|-------------|
| limit | int | 20 | 1-100 |
| cursor | string | null | ISO 8601 datetime from `next_cursor` |
| sort | string | created_at:desc | created_at:desc, created_at:asc, activation_level:desc |
| source_type | string | null | Comma-separated filter: conversation,event |

### Response (200)

```json
{
  "data": {
    "memories": [...],
    "next_cursor": "2024-06-01T12:00:00+00:00"
  }
}
```

`next_cursor` is `null` when there are no more pages.

Note: cursor pagination is designed for `created_at` sorts. When using `activation_level:desc`, cursor behavior is approximate.

```bash
curl "http://localhost:8000/v1/memories?limit=10&source_type=conversation" \
  -H "Authorization: Bearer YOUR_KEY"
```

---

## DELETE /v1/memories/{id}

Soft-delete a memory: it stops appearing in reads and recall, but its row and
edges stay. Add `?hard=true` to delete it permanently.

### Query Parameters

| Param | Type | Default | Description |
|-------|------|---------|-------------|
| hard | boolean | false | Delete permanently, in one transaction: the memory, every edge where it is the source or the target, and its provenance rows (the owners it was recorded as derived from) |

### Response (200)

```json
{
  "data": {
    "id": "01912345-...",
    "deleted": true
  }
}
```

With `?hard=true`:

```json
{
  "data": {
    "id": "01912345-...",
    "deleted": true,
    "deleted_nodes": 1,
    "deleted_edges": 4,
    "deleted_derivations": 2
  }
}
```

Hard delete applies only to the key owner's own memories, tenant-scoped keys
included. It also applies to memories that were already soft-deleted, and to
frozen owners (freezing stops background jobs, not explicit requests).
Provenance records source owners, not source memories, so deleting a memory
never changes another memory's provenance.

### Errors

- **404** `NOT_FOUND` — Memory does not exist or is not the key owner's. Without `hard`, also when already soft-deleted

```bash
curl -X DELETE http://localhost:8000/v1/memories/01912345-6789-7abc-def0-123456789abc \
  -H "Authorization: Bearer YOUR_KEY"

curl -X DELETE "http://localhost:8000/v1/memories/01912345-6789-7abc-def0-123456789abc?hard=true" \
  -H "Authorization: Bearer YOUR_KEY"
```

---

## POST /v1/memories/hard-delete

Permanently delete up to 500 memories in one transaction, as `DELETE
/v1/memories/{id}?hard=true` does for one. Ids that are not the key owner's
memories are listed in `not_found` and left alone.

### Request

```json
{ "ids": ["01912345-...", "01912346-..."] }
```

### Response (200)

```json
{
  "data": {
    "deleted_nodes": 1,
    "deleted_edges": 3,
    "deleted_derivations": 0,
    "deleted_ids": ["01912345-..."],
    "not_found": ["01912346-..."]
  }
}
```

An edge between two deleted memories is counted once.

### Errors

- **400** `INVALID_INPUT` — `ids` empty or longer than 500

---

## POST /v1/recall

Retrieve memories by semantic cue across all six dimensions.

### Request

```json
{
  "cue": "interface preferences",
  "top_k": 5,
  "min_convergence": 0.0,
  "include_edges": false
}
```

| Field | Type | Default | Constraints |
|-------|------|---------|-------------|
| cue | string | required | 1-4096 chars |
| top_k | int | 5 | 1-20 |
| min_convergence | float | 0.0 | >= 0.0 |
| include_edges | bool | false | Include edge graph data |
| metadata_type | string | none | Return only nodes of this type (exclusions do not apply) |
| exclude_types | string[] | none | Leave out nodes of these types. When omitted, the server's `ENGRAM_RETRIEVAL_EXCLUDE_TAGS` applies (empty by default); `[]` excludes nothing |
| owner_ids | uuid[] | none | Tenant-scoped keys only: recall across these owners in the key's tenant |
| all_owners | bool | false | Tenant-scoped keys only: recall across every owner in the tenant |

Recall across owners runs once per owner and merges by `score`. Other
owners' memories are returned without side effects (no reconsolidation), and
each result carries `owner_id`.

### Response (200)

```json
{
  "data": {
    "memories": [
      {
        "id": "01912345-...",
        "content": "User prefers dark mode",
        "content_hash": "a1b2c3...",
        "convergence_score": 3.45,
        "activation_level": 0.85,
        "dimension_scores": {
          "temporal": 0.12,
          "emotional": 0.45,
          "semantic": 0.92,
          "sensory": 0.78,
          "action": 0.33,
          "procedural": 0.05
        },
        "matched_axes": ["emotional", "semantic", "sensory"],
        "metadata": {},
        "salience": 0.72,
        "created_at": "2024-06-01T12:00:00+00:00",
        "last_accessed": "2024-06-01T14:30:00+00:00",
        "access_count": 3,
        "session_id": null,
        "source_type": "conversation",
        "score": 0.61,
        "owner_id": null
      }
    ],
    "confidence": "high",
    "edges": []
  }
}
```

### Trace Mode

Add `?trace=true` to get retrieval diagnostics:

```json
{
  "data": {
    "memories": [...],
    "confidence": "high",
    "edges": [],
    "trace": {
      "correlation_id": "req_a1b2c3d4e5f6",
      "total_ms": 245.3,
      "embedding_ms": 180.5,
      "cue_preview": "interface preferences",
      "per_dimension_results": {
        "temporal": {"candidates": 20, "top_score": 0.45},
        "semantic": {"candidates": 20, "top_score": 0.92}
      },
      "unique_candidates": 35,
      "convergence_scores": [...],
      "spreading_activation": {
        "edges_loaded": 12,
        "excitatory_fired": 5,
        "inhibitory_fired": 1,
        "modulatory_fired": 0,
        "nodes_activated_by_spread": 3
      },
      "reconsolidation": {"nodes_boosted": 5, "edges_strengthened": 2},
      "post_filter": {"nodes_excluded": 0, "exclude_tags": []}
    }
  }
}
```

```bash
curl -X POST "http://localhost:8000/v1/recall?trace=true" \
  -H "Authorization: Bearer YOUR_KEY" \
  -H "Content-Type: application/json" \
  -d '{"cue": "interface preferences", "top_k": 5}'
```

---

## GET /v1/health

Health check. No authentication required.

### Response (200)

```json
{
  "status": "healthy",
  "db": "connected",
  "openrouter": "reachable"
}
```

Returns 503 if database is disconnected. Returns "degraded" if OpenRouter is unreachable but DB is fine.

```bash
curl http://localhost:8000/v1/health
```

---

## GET /v1/stats

Per-owner statistics. Requires authentication.

### Response (200)

```json
{
  "data": {
    "node_count": 1523,
    "edge_count": 4210,
    "avg_activation": 0.6234,
    "unprocessed_nodes": 12
  }
}
```

```bash
curl http://localhost:8000/v1/stats \
  -H "Authorization: Bearer YOUR_KEY"
```

---

## Admin: tenants and owners

All admin endpoints require the `X-Admin-Secret` header. See
[SECURITY.md](SECURITY.md#tenant-isolation) for the isolation rules.

| Endpoint | Purpose |
|---|---|
| `POST /v1/admin/tenants` `{tenant_id, label?}` | Create a tenant (idempotent) |
| `POST /v1/admin/provision` `{owner_id, label?, tenant_id?}` | Create an owner and an owner-scoped key. Without `tenant_id` the owner gets a tenant of its own. 409 if the owner exists in another tenant |
| `POST /v1/admin/keys` `{owner_id, label?, scope?}` | Create a key; `scope` is `owner` (default) or `tenant` |
| `POST /v1/admin/owners/{owner_id}/move` `{tenant_id}` | Move an owner and all its rows to another tenant, in one transaction. Revokes the owner's tenant-scoped keys. 409 while provenance links it to owners it would leave |
| `POST /v1/admin/owners/{owner_id}/freeze` | Background jobs (classification, decay, dedup, pruning) skip the owner, so its data stays as it is. Reads still work; keys are not revoked |
| `POST /v1/admin/owners/{owner_id}/unfreeze` | Background jobs process the owner again |
| `DELETE /v1/admin/owners/{owner_id}` | Hard-delete an owner and everything it owns. Returns `affected_derived_nodes`: other owners' memories that listed it as a source |

## Error Schema

All errors follow the same structure:

```json
{
  "error": {
    "code": "NOT_FOUND",
    "message": "Memory not found",
    "status": 404,
    "correlation_id": "req_a1b2c3d4e5f6"
  }
}
```

### Error Codes

| Code | Status | Description |
|------|--------|-------------|
| INVALID_INPUT | 400 | Request validation failed |
| UNAUTHORIZED | 401 | Missing or invalid API key |
| FORBIDDEN | 403 | Access denied |
| NOT_FOUND | 404 | Resource does not exist |
| METHOD_NOT_ALLOWED | 405 | HTTP method not supported |
| CONFLICT | 409 | Admin operation conflicts with current state |
| DUPLICATE_CONTENT | 409 | Content already exists (includes `existing_id`) |
| RATE_LIMITED | 429 | Too many requests (includes `Retry-After` header) |
| INTERNAL_ERROR | 500 | Server error (details logged, not returned) |
| SERVICE_UNAVAILABLE | 503 | Dependency down |

Every error response includes `X-Correlation-ID` in the response header and `correlation_id` in the body for support tracing.
