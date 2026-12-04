-- Migration 005: intentionally empty.
--
-- Metadata lookups (PATCH /v1/memories/by-meta/{key}/{value}) filter on
-- owner_id first, so no index is required. Deployments that look memories up
-- by a metadata key at high volume can add an expression index for that key:
--
--   CREATE INDEX IF NOT EXISTS idx_nodes_meta_<key>
--     ON memory_nodes ((metadata->>'<key>'))
--     WHERE metadata->>'<key>' IS NOT NULL;

SELECT 1;
