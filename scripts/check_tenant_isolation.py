"""End-to-end check of tenant isolation (migration 009) against real Postgres.

Destructive: point it only at an empty, throwaway database. It needs three
connection strings to that database:

  CHECK_OWNER_DSN  a NON-superuser role that owns the database (runs migrations)
                   and has CREATEROLE (it creates the app role)
  CHECK_APP_DSN    a NON-superuser, NOBYPASSRLS role (the app); created by the
                   script via scripts/create_app_role.sql with password "app"
  CHECK_SUPER_DSN  a superuser, used only to inspect results

The vector and pgcrypto extensions must already exist in the database.
It applies migrations 001-008, seeds pre-tenant data, applies 009, then
checks the backfill and every isolation rule through the API, as the app
role. Embeddings are stubbed; no network access is needed.

    CHECK_OWNER_DSN=... CHECK_APP_DSN=... CHECK_SUPER_DSN=... \
      python scripts/check_tenant_isolation.py
"""
import asyncio
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import uuid

import asyncpg
import httpx

OWNER_DSN = os.environ["CHECK_OWNER_DSN"]
APP_DSN = os.environ["CHECK_APP_DSN"]
SUPER_DSN = os.environ["CHECK_SUPER_DSN"]

os.environ["DATABASE_URL"] = APP_DSN
os.environ["ENGRAM_MIGRATION_DATABASE_URL"] = OWNER_DSN
os.environ["OPENROUTER_API_KEY"] = "x"
os.environ["ENGRAM_ADMIN_SECRET"] = "admin-test"
os.environ["REDIS_URL"] = "redis://127.0.0.1:1/0"  # unreachable: cache disabled

from engram.config import settings  # noqa: E402
from engram.migrations import runner  # noqa: E402
from engram.services import embedding, read, write  # noqa: E402

DIM = settings.engram_embedding_dimensions
AXES = ["temporal", "emotional", "semantic", "sensory", "action", "procedural"]


def _vec(text):
    h = hashlib.sha256(text.split(": ", 1)[-1].encode()).digest()
    return [((h[i % 32] / 255.0) - 0.5) for i in range(DIM)]


async def fake_embed(content):
    return {a: _vec(content) for a in AXES}


async def fake_salience(_v):
    return 0.5


for mod in (read, write, embedding):
    if hasattr(mod, "embed_six_dimensions"):
        mod.embed_six_dimensions = fake_embed
write.compute_salience = fake_salience

FAILS = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not cond:
        FAILS.append(name)


def vec_literal(text):
    return "[" + ",".join(f"{x:.4f}" for x in _vec(text)) + "]"


async def seed_legacy(a_id, b_id):
    """Pre-009 data: two owners, two memories and one edge each."""
    conn = await asyncpg.connect(OWNER_DSN)
    try:
        for oid, label in ((a_id, "legacy-a"), (b_id, "legacy-b")):
            await conn.execute("INSERT INTO owners (id, label) VALUES ($1, $2)", oid, label)
            await conn.execute(f"SET app.owner_id = '{oid}'")
            ids = []
            for i in range(2):
                nid = uuid.uuid4()
                ids.append(nid)
                text = f"legacy memory {label} {i}"
                v = vec_literal(text)
                await conn.execute(
                    "INSERT INTO memory_nodes (id, owner_id, content, content_hash, source_type, "
                    "embedding_model, embedding_dimensions, vec_temporal, vec_emotional, "
                    "vec_semantic, vec_sensory, vec_action, vec_procedural) VALUES "
                    f"($1, $2, $3, $4, 'observation', 'm', {DIM}, "
                    f"'{v}', '{v}', '{v}', '{v}', '{v}', '{v}')",
                    nid, oid, text, hashlib.sha256(text.encode()).hexdigest(),
                )
            await conn.execute(
                "INSERT INTO edges (id, owner_id, source_id, target_id, edge_type, axis, weight) "
                "VALUES (gen_random_uuid(), $1, $2, $3, 'associative', 'semantic', 0.5)",
                oid, ids[0], ids[1],
            )
            await conn.execute("RESET app.owner_id")
    finally:
        await conn.close()


async def main():
    # --- 1. Migrations 001-008, app role, legacy data -----------------------
    real_dir = runner.MIGRATIONS_DIR
    tmp = tempfile.mkdtemp()
    for f in sorted(os.listdir(real_dir)):
        if f.endswith(".sql") and f < "009":
            shutil.copy(os.path.join(real_dir, f), tmp)
    runner.MIGRATIONS_DIR = tmp
    # 003-008 evaluate the old policy while backfilling, which errors for a
    # non-superuser owner unless app.owner_id is set. Pre-existing; 009
    # doesn't need this (checked below, after removing the setting).
    su0 = await asyncpg.connect(SUPER_DSN)
    owner_role = await su0.fetchval(
        "SELECT pg_get_userbyid(datdba) FROM pg_database WHERE datname = current_database()"
    )
    await su0.execute(
        f"ALTER ROLE {owner_role} SET app.owner_id = '00000000-0000-0000-0000-000000000000'"
    )
    try:
        await runner.run_migrations()
    finally:
        await su0.execute(f"ALTER ROLE {owner_role} RESET app.owner_id")
        await su0.close()
    subprocess.run(
        ["psql", OWNER_DSN, "-q", "-v", "ON_ERROR_STOP=1",
         "-v", "app_password=app", "-f", "scripts/create_app_role.sql"],
        check=True, capture_output=True,
    )
    a_id, b_id = uuid.uuid4(), uuid.uuid4()
    await seed_legacy(a_id, b_id)

    # --- 2. Migration 009 as the non-superuser owner -----------------------
    runner.MIGRATIONS_DIR = real_dir
    await runner.run_migrations()
    su = await asyncpg.connect(SUPER_DSN)
    r = await su.fetchrow(
        "SELECT (SELECT count(*) FROM tenants) t, "
        "(SELECT count(*) FROM owners WHERE tenant_id = id) o, "
        "(SELECT count(*) FROM memory_nodes WHERE tenant_id IS NULL) n_null, "
        "(SELECT count(*) FROM memory_nodes n JOIN owners o ON o.id = n.owner_id "
        "  WHERE n.tenant_id = o.tenant_id) n_ok, "
        "(SELECT count(*) FROM edges e JOIN owners o ON o.id = e.owner_id "
        "  WHERE e.tenant_id = o.tenant_id) e_ok, "
        "(SELECT relforcerowsecurity FROM pg_class WHERE relname = 'memory_nodes') forced, "
        "(SELECT count(*) FROM pg_policies WHERE tablename = 'memory_nodes' AND cmd = 'ALL') all_pol"
    )
    check("009 backfill: one tenant per owner", r["t"] == 2 and r["o"] == 2, dict(r))
    check("009 backfill: node and edge tenants match owners",
          r["n_null"] == 0 and r["n_ok"] == 4 and r["e_ok"] == 2)
    check("009 leaves FORCE RLS on, no FOR ALL policy", r["forced"] and r["all_pol"] == 0)
    app_can = await su.fetchval(
        "SELECT has_table_privilege('engram_app', 'derivations', 'INSERT') "
        "AND has_table_privilege('engram_app', 'tenants', 'SELECT')"
    )
    check("app role has grants on new tables", app_can)

    # --- 3. API as engram_app ----------------------------------------------
    from engram.core.db import Principal, set_principal, tenant_connection
    from engram.main import app

    admin = {"X-Admin-Secret": "admin-test"}
    async with app.router.lifespan_context(app):
        db = app.state.db
        async with db.acquire() as c:
            s = await c.fetchval("select rolsuper or rolbypassrls from pg_roles where rolname=current_user")
        check("app connects without superuser/bypassrls", s is False)

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as cl:
            async def post(path, body, h):
                return await cl.post(path, json=body, headers=h)

            # Legacy owner A keeps working in its own tenant
            ka = (await post("/v1/admin/provision", {"owner_id": str(a_id)}, admin)).json()["data"]
            check("existing owner keeps own tenant", ka["tenant_id"] == str(a_id), ka.get("tenant_id"))
            ha = {"Authorization": f"Bearer {ka['api_key']}"}
            ra = (await post("/v1/recall", {"cue": "legacy memory legacy-a 0"}, ha)).json()
            check("legacy owner recalls own memories after 009", "legacy-a" in str(ra) and "legacy-b" not in str(ra))

            # Tenant T with owners U1, U2 and an aggregating owner S
            t_id, t2_id = uuid.uuid4(), uuid.uuid4()
            for t in (t_id, t2_id):
                r = await post("/v1/admin/tenants", {"tenant_id": str(t)}, admin)
                check("create tenant", r.status_code == 201, r.text[:100])
            u1, u2, s_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
            keys = {}
            for oid in (u1, u2, s_id):
                d = (await post("/v1/admin/provision", {"owner_id": str(oid), "tenant_id": str(t_id)}, admin)).json()["data"]
                keys[oid] = {"Authorization": f"Bearer {d['api_key']}"}
            r = await post("/v1/admin/provision", {"owner_id": str(u1), "tenant_id": str(t2_id)}, admin)
            check("provision into a second tenant refused", r.status_code == 409, str(r.status_code))
            r = await post("/v1/admin/provision", {"owner_id": str(uuid.uuid4()), "tenant_id": str(uuid.uuid4())}, admin)
            check("provision into unknown tenant refused", r.status_code == 404, str(r.status_code))
            sk = (await post("/v1/admin/keys", {"owner_id": str(s_id), "scope": "tenant"}, admin)).json()["data"]
            hs = {"Authorization": f"Bearer {sk['api_key']}"}
            check("tenant-scoped key created", sk["scope"] == "tenant")

            r1 = await post("/v1/memories", {"content": "U1 likes gardening", "source_type": "observation"}, keys[u1])
            r2 = await post("/v1/memories", {"content": "U2 likes cooking", "source_type": "observation"}, keys[u2])
            check("users write", r1.status_code == 201 and r2.status_code == 201)
            u1_node = uuid.UUID(r1.json()["data"]["id"])

            # Owner-scoped keys can't read across owners
            r = await post("/v1/recall", {"cue": "U1 likes gardening", "all_owners": True}, keys[u2])
            check("owner key: all_owners refused", r.status_code == 403, str(r.status_code))
            r = await post("/v1/recall", {"cue": "U1 likes gardening", "owner_ids": [str(u1)]}, keys[u2])
            check("owner key: owner_ids refused", r.status_code == 403, str(r.status_code))
            r = (await post("/v1/recall", {"cue": "U1 likes gardening"}, keys[u2])).json()
            check("U2 can't recall U1", "gardening" not in str(r))

            # Tenant key reads the tenant, nothing outside it
            set_principal(None)
            async with tenant_connection(db, u1) as c:
                before = await c.fetchval("select access_count from memory_nodes where id=$1", u1_node)
            r = (await post("/v1/recall", {"cue": "U1 likes gardening", "all_owners": True, "top_k": 10}, hs)).json()
            mems = r["data"]["memories"]
            owners_seen = {m["owner_id"] for m in mems}
            check("tenant key: all_owners sees U1 and U2", {str(u1), str(u2)} <= owners_seen, str(owners_seen))
            check("tenant key: nothing from other tenants", str(a_id) not in owners_seen and "legacy" not in str(mems))
            check("results ranked by score", [m["score"] for m in mems] == sorted([m["score"] for m in mems], reverse=True))
            async with tenant_connection(db, u1) as c:
                after = await c.fetchval("select access_count from memory_nodes where id=$1", u1_node)
            check("tenant recall leaves other owners' rows unchanged", before == after, f"{before}->{after}")
            r = await post("/v1/recall", {"cue": "x", "owner_ids": [str(a_id)]}, hs)
            check("tenant key: owner from another tenant refused", r.status_code == 400, str(r.status_code))

            # Tenant key writes only as its own owner (direct DB, as the app role)
            set_principal(Principal(owner_id=s_id, tenant_id=t_id, scope="tenant"))
            async with tenant_connection(db, u1) as c:
                seen = await c.fetchval("select count(*) from memory_nodes where owner_id=$1", u1)
                upd = await c.execute("update memory_nodes set content='hacked' where owner_id=$1", u1)
                dele = await c.execute("delete from memory_nodes where owner_id=$1", u1)
                try:
                    await c.execute(
                        "insert into memory_nodes (id, owner_id, content, content_hash, source_type, "
                        "embedding_model, embedding_dimensions, vec_temporal, vec_emotional, vec_semantic, "
                        "vec_sensory, vec_action, vec_procedural) select gen_random_uuid(), owner_id, 'x', "
                        "md5(random()::text) || md5(random()::text), source_type, embedding_model, "
                        "embedding_dimensions, vec_temporal, vec_emotional, vec_semantic, vec_sensory, "
                        "vec_action, vec_procedural from memory_nodes where id=$1", u1_node)
                    ins_ok = True
                except asyncpg.InsufficientPrivilegeError:
                    ins_ok = False
            check("tenant key can read U1's rows", seen == 1)
            check("tenant key UPDATE on U1's rows affects 0", upd == "UPDATE 0", upd)
            check("tenant key DELETE on U1's rows affects 0", dele == "DELETE 0", dele)
            check("tenant key INSERT as U1 refused", ins_ok is False)
            set_principal(Principal(owner_id=u2, tenant_id=t_id, scope="owner"))
            try:
                async with tenant_connection(db, u1):
                    pass
                check("owner key can't open a connection for another owner", False)
            except PermissionError:
                check("owner key can't open a connection for another owner", True)
            set_principal(None)

            # Provenance
            r = await post("/v1/memories", {"content": "Both users like food", "source_type": "observation",
                                            "derived_from_owners": [str(u1), str(u2)]}, hs)
            check("tenant key writes derived memory with provenance", r.status_code == 201, r.text[:120])
            derived = r.json()["data"]["id"]
            r = await post("/v1/memories", {"content": "cross tenant", "source_type": "observation",
                                            "derived_from_owners": [str(a_id)]}, hs)
            check("provenance outside tenant refused, nothing written", r.status_code == 400, str(r.status_code))
            r = await post("/v1/memories", {"content": "owner key provenance", "source_type": "observation",
                                            "derived_from_owners": [str(u1)]}, keys[u2])
            check("owner key provenance refused", r.status_code == 403, str(r.status_code))
            n = await su.fetchval("select count(*) from memory_nodes where content = 'cross tenant'")
            check("refused provenance write left no memory", n == 0)

            # Edges can't cross owners (trigger), even for a tenant-scoped key
            async with tenant_connection(db, s_id) as c:
                try:
                    await c.execute(
                        "insert into edges (id, owner_id, source_id, target_id, edge_type, axis) "
                        "values (gen_random_uuid(), $1, $2, $3, 'associative', 'semantic')",
                        s_id, uuid.UUID(derived), u1_node)
                    check("edge to another owner's node refused", False)
                except asyncpg.RaiseError:
                    check("edge to another owner's node refused", True)

            # Move
            r = await post(f"/v1/admin/owners/{u2}/move", {"tenant_id": str(t2_id)}, admin)
            check("move refused while derived data links owner", r.status_code == 409, r.text[:120])
            r = await post(f"/v1/admin/owners/{a_id}/move", {"tenant_id": str(t_id)}, admin)
            d = r.json().get("data", {})
            check("move legacy owner into tenant", r.status_code == 200 and d.get("nodes") == 2 and d.get("edges") == 1, r.text[:200])
            row = await su.fetchrow(
                "select (select count(*) from memory_nodes where owner_id=$1 and tenant_id<>$2) n, "
                "(select count(*) from edges where owner_id=$1 and tenant_id<>$2) e, "
                "(select tenant_id from owners where id=$1) t", a_id, t_id)
            check("moved owner's rows all in new tenant", row["n"] == 0 and row["e"] == 0 and row["t"] == t_id)
            ra = (await post("/v1/recall", {"cue": "legacy memory legacy-a 0"}, ha)).json()
            check("moved owner's existing key still works", "legacy-a" in str(ra))
            r = (await post("/v1/recall", {"cue": "legacy memory legacy-a 0", "all_owners": True}, hs)).json()
            check("tenant key now sees moved owner", str(a_id) in {m["owner_id"] for m in r["data"]["memories"]})
            r = await post(f"/v1/admin/owners/{a_id}/move", {"tenant_id": str(t_id)}, admin)
            check("move to same tenant is a no-op", r.json()["data"]["moved"] is False)

            # Delete
            r = await cl.delete(f"/v1/admin/owners/{u1}", headers=admin)
            d = r.json().get("data", {})
            check("delete owner", r.status_code == 200 and d.get("deleted_nodes") == 1, r.text[:200])
            check("delete reports affected derived node", d.get("affected_derived_nodes") == [derived], str(d))
            row = await su.fetchrow(
                "select (select count(*) from memory_nodes where owner_id=$1) n, "
                "(select count(*) from api_keys where owner_id=$1) k, "
                "(select count(*) from owners where id=$1) o, "
                "(select count(*) from derivations where source_owner_id=$1) d_src, "
                "(select count(*) from derivations where derived_node_id=$2) d_left, "
                "(select count(*) from memory_nodes where id=$2) derived", u1, uuid.UUID(derived))
            check("deleted owner leaves no rows", row["n"] == 0 and row["k"] == 0 and row["o"] == 0 and row["d_src"] == 0, dict(row))
            check("derived node kept, other provenance kept", row["derived"] == 1 and row["d_left"] == 1, dict(row))
            r = await post("/v1/recall", {"cue": "x"}, keys[u1])
            check("deleted owner's key rejected", r.status_code == 401, str(r.status_code))

            # Hard delete by node, as the app role (RLS applies)
            r = await post("/v1/memories", {"content": "S note", "source_type": "observation"}, hs)
            s_note = uuid.UUID(r.json()["data"]["id"])
            set_principal(None)
            async with tenant_connection(db, s_id) as c:
                await c.execute(
                    "insert into edges (id, owner_id, source_id, target_id, edge_type, axis) "
                    "values (gen_random_uuid(), $1, $2, $3, 'associative', 'semantic')",
                    s_id, uuid.UUID(derived), s_note)
            u2_node = uuid.UUID(r2.json()["data"]["id"])
            r = await cl.delete(f"/v1/memories/{derived}?hard=true", headers=keys[u2])
            check("hard delete of another owner's node is 404", r.status_code == 404, str(r.status_code))
            r = await cl.delete(f"/v1/memories/{u2_node}?hard=true", headers=hs)
            check("tenant key can't hard-delete another owner's node", r.status_code == 404, str(r.status_code))
            r = await post(f"/v1/admin/owners/{s_id}/freeze", {}, admin)
            check("freeze owner", r.status_code == 200, r.text[:100])
            r = await cl.delete(f"/v1/memories/{derived}?hard=true", headers=hs)
            d = r.json().get("data", {})
            check("hard delete on a frozen owner",
                  r.status_code == 200 and d.get("deleted_nodes") == 1
                  and d.get("deleted_edges") == 1 and d.get("deleted_derivations") == 1, r.text[:200])
            await post(f"/v1/admin/owners/{s_id}/unfreeze", {}, admin)
            row = await su.fetchrow(
                "select (select count(*) from memory_nodes where id=$1) n, "
                "(select count(*) from edges where source_id=$1 or target_id=$1) e, "
                "(select count(*) from derivations where derived_node_id=$1) d, "
                "(select count(*) from memory_nodes where id=$2) kept_note, "
                "(select count(*) from memory_nodes where id=$3) kept_u2",
                uuid.UUID(derived), s_note, u2_node)
            check("hard delete leaves no node, edge or provenance rows",
                  row["n"] == 0 and row["e"] == 0 and row["d"] == 0, dict(row))
            check("hard delete leaves other nodes", row["kept_note"] == 1 and row["kept_u2"] == 1, dict(row))

        # --- 4. Worker paths and fail-closed --------------------------------
        set_principal(None)
        from engram.scheduler.worker import _get_all_owner_ids
        from engram.services import dreamer
        owners = await _get_all_owner_ids(db)
        check("worker lists owners", {a_id, u2, s_id} <= set(owners))
        settings.engram_flag_activation_decay = True
        async with tenant_connection(db, a_id) as c:
            await c.execute("update memory_nodes set last_accessed = now() - interval '3 days' where owner_id=$1", a_id)
        n = await dreamer.decay_activations(db, a_id)
        check("worker job (no request) runs on moved owner", n == 2, f"decayed={n}")
        async with db.acquire() as c:
            n = await c.fetchval("select count(*) from memory_nodes")
        check("no session settings -> no rows", n == 0, f"rows={n}")
        try:
            async with tenant_connection(db, uuid.uuid4()):
                pass
            check("unknown owner refused", False)
        except LookupError:
            check("unknown owner refused", True)
    await su.close()
    print("\nFAILED:" if FAILS else "\nALL PASSED", FAILS)
    sys.exit(1 if FAILS else 0)


asyncio.run(main())
