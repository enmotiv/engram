-- 009: Tenants.
--
-- A tenant groups owners. Isolation rules, enforced by row-level security:
--   * Nothing is visible outside the session's tenant.
--   * Reads: a connection sees its own owner's rows; a connection opened
--     for a tenant-scoped key may also read other owners in the same tenant.
--   * Writes (INSERT/UPDATE/DELETE): only the session's own owner's rows,
--     for every key, tenant-scoped keys included.
--
-- Backfill: every existing owner gets a tenant of its own (tenant id = owner
-- id), so behaviour is unchanged until owners are grouped.
--
-- Session settings (set by the application from the authenticated key only):
--   app.owner_id   owner the connection acts as
--   app.tenant_id  that owner's tenant
--   app.key_scope  'owner' (default) or 'tenant'
--   app.move_from_tenant  set only by the admin "move owner" operation

-- Run the backfill under the table owner even if it isn't a superuser:
-- FORCE would otherwise apply the (unset) session policy to it.
ALTER TABLE memory_nodes NO FORCE ROW LEVEL SECURITY;
ALTER TABLE edges NO FORCE ROW LEVEL SECURITY;

-- Session setting as uuid; NULL when unset or empty (never errors).
CREATE OR REPLACE FUNCTION engram_setting_uuid(name text) RETURNS uuid
LANGUAGE sql STABLE AS $$
  SELECT NULLIF(current_setting(name, true), '')::uuid
$$;

-- Tenants
CREATE TABLE IF NOT EXISTS tenants (
  id         UUID PRIMARY KEY,
  label      VARCHAR(255) NOT NULL DEFAULT '',
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

ALTER TABLE owners ADD COLUMN IF NOT EXISTS tenant_id UUID REFERENCES tenants(id);
INSERT INTO tenants (id, label)
  SELECT id, label FROM owners WHERE tenant_id IS NULL
  ON CONFLICT (id) DO NOTHING;
UPDATE owners SET tenant_id = id WHERE tenant_id IS NULL;
ALTER TABLE owners ALTER COLUMN tenant_id SET NOT NULL;
CREATE INDEX IF NOT EXISTS idx_owners_tenant ON owners(tenant_id);

-- Key scope
ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS scope VARCHAR(10) NOT NULL DEFAULT 'owner';
ALTER TABLE api_keys DROP CONSTRAINT IF EXISTS api_keys_scope_check;
ALTER TABLE api_keys ADD CONSTRAINT api_keys_scope_check CHECK (scope IN ('owner', 'tenant'));

-- tenant_id on data rows (denormalised so policies need no joins)
ALTER TABLE memory_nodes ADD COLUMN IF NOT EXISTS tenant_id UUID;
UPDATE memory_nodes n SET tenant_id = o.tenant_id
  FROM owners o WHERE o.id = n.owner_id AND n.tenant_id IS NULL;
ALTER TABLE memory_nodes ALTER COLUMN tenant_id SET NOT NULL;
CREATE INDEX IF NOT EXISTS idx_nodes_tenant_owner ON memory_nodes(tenant_id, owner_id);

ALTER TABLE edges ADD COLUMN IF NOT EXISTS tenant_id UUID;
UPDATE edges e SET tenant_id = o.tenant_id
  FROM owners o WHERE o.id = e.owner_id AND e.tenant_id IS NULL;
ALTER TABLE edges ALTER COLUMN tenant_id SET NOT NULL;
CREATE INDEX IF NOT EXISTS idx_edges_tenant_owner ON edges(tenant_id, owner_id);

-- Provenance: which owners a derived node was built from. Engram records it
-- and answers "which nodes were derived from owner X"; it doesn't interpret it.
CREATE TABLE IF NOT EXISTS derivations (
  derived_node_id UUID NOT NULL REFERENCES memory_nodes(id) ON DELETE CASCADE,
  owner_id        UUID NOT NULL REFERENCES owners(id),
  source_owner_id UUID NOT NULL REFERENCES owners(id) ON DELETE CASCADE,
  tenant_id       UUID NOT NULL,
  created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  PRIMARY KEY (derived_node_id, source_owner_id)
);
CREATE INDEX IF NOT EXISTS idx_derivations_source ON derivations(source_owner_id);
CREATE INDEX IF NOT EXISTS idx_derivations_owner ON derivations(owner_id);

-- Row tenant must always equal the owner's tenant. Fills it in when omitted.
CREATE OR REPLACE FUNCTION engram_row_tenant() RETURNS trigger
LANGUAGE plpgsql AS $$
DECLARE
  owner_tenant uuid;
BEGIN
  SELECT tenant_id INTO owner_tenant FROM owners WHERE id = NEW.owner_id;
  IF owner_tenant IS NULL THEN
    RAISE EXCEPTION 'owner % does not exist', NEW.owner_id;
  END IF;
  IF NEW.tenant_id IS NULL THEN
    NEW.tenant_id := owner_tenant;
  ELSIF NEW.tenant_id <> owner_tenant THEN
    RAISE EXCEPTION 'row tenant does not match its owner''s tenant';
  END IF;
  RETURN NEW;
END $$;

DROP TRIGGER IF EXISTS trg_nodes_tenant ON memory_nodes;
CREATE TRIGGER trg_nodes_tenant BEFORE INSERT OR UPDATE OF owner_id, tenant_id
  ON memory_nodes FOR EACH ROW EXECUTE FUNCTION engram_row_tenant();

-- Edges: tenant check, plus both endpoints must belong to the edge's owner.
CREATE OR REPLACE FUNCTION engram_edge_guard() RETURNS trigger
LANGUAGE plpgsql AS $$
DECLARE
  owned integer;
BEGIN
  SELECT count(*) INTO owned FROM memory_nodes
   WHERE id IN (NEW.source_id, NEW.target_id) AND owner_id = NEW.owner_id;
  IF owned < (CASE WHEN NEW.source_id = NEW.target_id THEN 1 ELSE 2 END) THEN
    RAISE EXCEPTION 'edge endpoints must belong to the edge owner';
  END IF;
  RETURN NEW;
END $$;

DROP TRIGGER IF EXISTS trg_edges_tenant ON edges;
CREATE TRIGGER trg_edges_tenant BEFORE INSERT OR UPDATE OF owner_id, tenant_id
  ON edges FOR EACH ROW EXECUTE FUNCTION engram_row_tenant();
DROP TRIGGER IF EXISTS trg_edges_endpoints ON edges;
CREATE TRIGGER trg_edges_endpoints BEFORE INSERT OR UPDATE OF owner_id, source_id, target_id
  ON edges FOR EACH ROW EXECUTE FUNCTION engram_edge_guard();

-- Derivations: the derived node must belong to the row's owner, and the
-- source owner must be in the same tenant.
CREATE OR REPLACE FUNCTION engram_derivation_guard() RETURNS trigger
LANGUAGE plpgsql AS $$
DECLARE
  node_owner uuid;
  node_tenant uuid;
  source_tenant uuid;
BEGIN
  SELECT owner_id, tenant_id INTO node_owner, node_tenant
    FROM memory_nodes WHERE id = NEW.derived_node_id;
  IF node_owner IS NULL OR node_owner <> NEW.owner_id THEN
    RAISE EXCEPTION 'derived node must belong to the derivation owner';
  END IF;
  SELECT tenant_id INTO source_tenant FROM owners WHERE id = NEW.source_owner_id;
  IF source_tenant IS NULL OR source_tenant <> node_tenant THEN
    RAISE EXCEPTION 'source owner must be in the derived node''s tenant';
  END IF;
  NEW.tenant_id := node_tenant;
  RETURN NEW;
END $$;

DROP TRIGGER IF EXISTS trg_derivations_guard ON derivations;
CREATE TRIGGER trg_derivations_guard BEFORE INSERT OR UPDATE
  ON derivations FOR EACH ROW EXECUTE FUNCTION engram_derivation_guard();

-- Policies, one per command. No FOR ALL policy, so a read rule can never
-- widen a write.
DROP POLICY IF EXISTS owner_nodes ON memory_nodes;
DROP POLICY IF EXISTS owner_edges ON edges;

DO $$
DECLARE
  t text;
BEGIN
  FOREACH t IN ARRAY ARRAY['memory_nodes', 'edges'] LOOP
    EXECUTE format('DROP POLICY IF EXISTS %1$s_read ON %1$s', t);
    EXECUTE format('DROP POLICY IF EXISTS %1$s_move_read ON %1$s', t);
    EXECUTE format('DROP POLICY IF EXISTS %1$s_insert ON %1$s', t);
    EXECUTE format('DROP POLICY IF EXISTS %1$s_update ON %1$s', t);
    EXECUTE format('DROP POLICY IF EXISTS %1$s_move ON %1$s', t);
    EXECUTE format('DROP POLICY IF EXISTS %1$s_delete ON %1$s', t);

    EXECUTE format($p$
      CREATE POLICY %1$s_read ON %1$s FOR SELECT USING (
        tenant_id = engram_setting_uuid('app.tenant_id')
        AND (owner_id = engram_setting_uuid('app.owner_id')
             OR current_setting('app.key_scope', true) = 'tenant'))
    $p$, t);
    EXECUTE format($p$
      CREATE POLICY %1$s_insert ON %1$s FOR INSERT WITH CHECK (
        tenant_id = engram_setting_uuid('app.tenant_id')
        AND owner_id = engram_setting_uuid('app.owner_id'))
    $p$, t);
    EXECUTE format($p$
      CREATE POLICY %1$s_update ON %1$s FOR UPDATE
      USING (tenant_id = engram_setting_uuid('app.tenant_id')
             AND owner_id = engram_setting_uuid('app.owner_id'))
      WITH CHECK (tenant_id = engram_setting_uuid('app.tenant_id')
                  AND owner_id = engram_setting_uuid('app.owner_id'))
    $p$, t);
    EXECUTE format($p$
      CREATE POLICY %1$s_delete ON %1$s FOR DELETE USING (
        tenant_id = engram_setting_uuid('app.tenant_id')
        AND owner_id = engram_setting_uuid('app.owner_id'))
    $p$, t);
    -- Admin "move owner": lets the owner's own rows in the old tenant be
    -- read and rewritten into the session's (new) tenant.
    EXECUTE format($p$
      CREATE POLICY %1$s_move_read ON %1$s FOR SELECT USING (
        owner_id = engram_setting_uuid('app.owner_id')
        AND tenant_id = engram_setting_uuid('app.move_from_tenant'))
    $p$, t);
    EXECUTE format($p$
      CREATE POLICY %1$s_move ON %1$s FOR UPDATE
      USING (owner_id = engram_setting_uuid('app.owner_id')
             AND tenant_id = engram_setting_uuid('app.move_from_tenant'))
      WITH CHECK (tenant_id = engram_setting_uuid('app.tenant_id')
                  AND owner_id = engram_setting_uuid('app.owner_id'))
    $p$, t);
  END LOOP;
END $$;

-- Derivations: readable by the derived node's owner, by the source owner
-- (it's their own provenance), and by tenant-scoped connections.
ALTER TABLE derivations ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS derivations_read ON derivations;
DROP POLICY IF EXISTS derivations_move_read ON derivations;
DROP POLICY IF EXISTS derivations_insert ON derivations;
DROP POLICY IF EXISTS derivations_update ON derivations;
DROP POLICY IF EXISTS derivations_move ON derivations;
DROP POLICY IF EXISTS derivations_delete ON derivations;
CREATE POLICY derivations_read ON derivations FOR SELECT USING (
  tenant_id = engram_setting_uuid('app.tenant_id')
  AND (owner_id = engram_setting_uuid('app.owner_id')
       OR source_owner_id = engram_setting_uuid('app.owner_id')
       OR current_setting('app.key_scope', true) = 'tenant'));
CREATE POLICY derivations_insert ON derivations FOR INSERT WITH CHECK (
  tenant_id = engram_setting_uuid('app.tenant_id')
  AND owner_id = engram_setting_uuid('app.owner_id'));
CREATE POLICY derivations_update ON derivations FOR UPDATE
  USING (tenant_id = engram_setting_uuid('app.tenant_id')
         AND owner_id = engram_setting_uuid('app.owner_id'))
  WITH CHECK (tenant_id = engram_setting_uuid('app.tenant_id')
              AND owner_id = engram_setting_uuid('app.owner_id'));
CREATE POLICY derivations_delete ON derivations FOR DELETE USING (
  tenant_id = engram_setting_uuid('app.tenant_id')
  AND owner_id = engram_setting_uuid('app.owner_id'));
CREATE POLICY derivations_move_read ON derivations FOR SELECT USING (
  owner_id = engram_setting_uuid('app.owner_id')
  AND tenant_id = engram_setting_uuid('app.move_from_tenant'));
CREATE POLICY derivations_move ON derivations FOR UPDATE
  USING (owner_id = engram_setting_uuid('app.owner_id')
         AND tenant_id = engram_setting_uuid('app.move_from_tenant'))
  WITH CHECK (tenant_id = engram_setting_uuid('app.tenant_id')
              AND owner_id = engram_setting_uuid('app.owner_id'));

ALTER TABLE memory_nodes FORCE ROW LEVEL SECURITY;
ALTER TABLE edges FORCE ROW LEVEL SECURITY;
ALTER TABLE derivations FORCE ROW LEVEL SECURITY;
