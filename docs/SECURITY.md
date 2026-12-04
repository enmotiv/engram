# Security

## Threat Model

Engram stores personal memories. The primary threats are:

1. **Cross-tenant access**: Owner A reading/modifying owner B's data
2. **API key compromise**: Unauthorized access to an owner's memories
3. **Content extraction**: Reversing embeddings to reconstruct memory content
4. **Injection attacks**: SQL injection, payload manipulation
5. **Denial of service**: Exhausting resources via API abuse

## Tenant Isolation

### Owners and tenants

Every memory belongs to an **owner**. Owners are grouped into **tenants**.
Each API key belongs to one owner and has a scope:

| Key scope | Reads | Writes |
|---|---|---|
| `owner` (default) | its own owner's rows | its own owner's rows |
| `tenant` | any owner's rows in its tenant | its own owner's rows only |

No key, and no API, reaches outside its tenant. An owner created without a
tenant gets a tenant of its own, so isolation between owners is the default.

### Application Layer

Queries filter on `owner_id` with parameterized values. The owner, tenant and
key scope come only from the authenticated API key, never from request input.
Recall across owners (`owner_ids` / `all_owners`) is accepted only from
tenant-scoped keys, runs without side effects on other owners' memories, and
refuses owners outside the key's tenant.

### Database Layer (Defense-in-Depth)

PostgreSQL row-level security on `memory_nodes`, `edges` and `derivations`
enforces the same rules, with a separate policy per command:

```sql
-- SELECT
tenant_id = app.tenant_id AND (owner_id = app.owner_id OR app.key_scope = 'tenant')
-- INSERT / UPDATE / DELETE, for every key scope
tenant_id = app.tenant_id AND owner_id = app.owner_id
```

There is no `FOR ALL` policy, so a read rule can never widen a write. With no
session settings, no rows are visible. Triggers keep each row's `tenant_id`
equal to its owner's tenant and require both endpoints of an edge to belong
to the edge's owner.

The application sets `app.owner_id`, `app.tenant_id` and `app.key_scope` on
each connection before any query (`engram/core/db.py`).

**Production requirement**: The application must connect as a non-superuser role. Superusers bypass RLS. See below.

`scripts/check_tenant_isolation.py` checks all of the above end to end
against a throwaway database.

### Moving and deleting owners

Admin operations (admin secret required):

- `POST /v1/admin/owners/{owner_id}/move` moves an owner and all its rows to
  another tenant in one transaction. Tenant-scoped keys of the owner are
  revoked. It is refused while provenance links the owner to owners it would
  leave behind, so no derived memory spans two tenants.
- `DELETE /v1/admin/owners/{owner_id}` hard-deletes the owner, its memories,
  edges, keys and provenance. It returns the IDs of other owners' memories
  that listed this owner in `derived_from_owners`; what to do with those is
  the caller's decision.

### Production Database Setup

The app must connect as a non-superuser role; superusers and `BYPASSRLS`
roles skip row-level security. Migrations run as the schema owner over a
separate connection, because some of them update existing rows and must not
be subject to RLS.

`scripts/create_app_role.sql` creates the `engram_app` role (idempotent) and
grants it access to current and future tables. Run it as the schema owner:

```bash
psql -U engram -d engram -v app_password='<strong-password>' -f scripts/create_app_role.sql
```

Then configure:

```bash
DATABASE_URL=postgresql://engram_app:...@db/engram               # app and worker
ENGRAM_MIGRATION_DATABASE_URL=postgresql://engram:...@db/engram  # schema owner
```

The bundled `docker-compose.yml` does this automatically: the `db-roles`
service runs the script on every `up`, and the app and worker connect as
`engram_app`. Set `APP_DB_PASSWORD` and `DB_PASSWORD` outside development.

If `DATABASE_URL` points at a superuser, Engram still works, but tenant
isolation then relies only on the application's `owner_id` filters.

Migrations 003-008 update existing rows under the original owner policy, so
the migration role should be a superuser (as with the default Postgres
image's `POSTGRES_USER`). Migration 009 and later work with a non-superuser
table owner as well.

## Metrics Endpoint

`/metrics` (Prometheus) is unauthenticated. Per-tenant gauges are labelled
with a one-way hash of the owner ID, not the ID itself, but they still reveal
tenant count and sizes. Do not expose `/metrics` publicly; restrict it at the
proxy or network level to your scraper.

## API Key Security

- Keys are SHA-256 hashed before storage. Plaintext keys are never stored or logged.
- Key lookup queries filter `WHERE revoked_at IS NULL` to reject revoked keys.
- Revoking a key clears its cached auth result, so it stops working immediately.
- The raw key appears only in the `Authorization: Bearer <key>` header over HTTPS.
- Key hash comparison is performed in the database (constant-time at the DB level).

## Input Sanitization

- All SQL uses parameterized queries (`$1`, `$2`, ...). No string concatenation.
- Dynamic column names in ORDER BY and vector search are derived from a hardcoded allowlist (`AXES`, `_VALID_SORTS`), never from user input.
- The `tenant_connection` context manager validates the owner_id as a UUID before using it in a SET statement.
- Pydantic validates all request bodies. Invalid payloads are rejected before reaching application logic.

## Rate Limiting

- **Application layer**: Per-key sliding-window rate limiter. Default 100 writes/min, 500 reads/min. Configurable per key via `rate_limit_writes` and `rate_limit_reads` columns.
- **Production**: Add a second layer at the reverse proxy (nginx/Cloudflare) for IP-based rate limiting.

## Vector Reversal Risk

Embedding vectors are derived from memory content. Research has shown that embeddings can be approximately reversed to reconstruct original text. Therefore:

- **Vectors are PII.** Treat them with the same protections as the content itself.
- **Encrypt at rest.** Use filesystem-level or cloud-managed encryption for the PostgreSQL data directory.
- **Include in deletion.** When a memory is permanently purged, delete its vectors too.
- **Do not expose vectors via API.** The API returns scores, not raw vectors.

## Error Handling

- Error responses never include stack traces, SQL queries, or database details.
- All errors return a standard schema with a `correlation_id` for internal tracing.
- The generic 500 handler logs the full exception server-side but returns only "An unexpected error occurred" to the client.

## HTTPS

- **Production must reject HTTP.** Configure TLS termination at the reverse proxy.
- Do not redirect HTTP to HTTPS — reject it. Redirects can leak data in the initial plaintext request.

## Logging

- Auth failures are logged with correlation_id and key hash (never the raw key).
- Write operations are logged with node_id and operation type.
- Memory content is never logged (PII).
- All logs include correlation_id and owner_id via structlog processors.

## Dependency Audit

Run `pip audit` before every release:

```bash
pip install pip-audit
pip-audit -r requirements.txt
```

Fix all critical and high vulnerabilities before shipping.

## Security Checklist

- [ ] Application connects as non-superuser role
- [ ] `sslmode=require` in DATABASE_URL
- [ ] TLS termination at reverse proxy, HTTP rejected
- [ ] CORS deny-all by default
- [ ] `pip audit` passes with no critical/high findings
- [ ] API key rotation process documented
- [ ] Backup encryption enabled
- [ ] Vector data included in deletion workflows

## Responsible Disclosure

If you find a security vulnerability, please report it privately. Do not open a public issue. Contact the maintainers directly.
