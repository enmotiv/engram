-- Migration 008: backfill metadata_type from legacy metadata->>'type'.
--
-- Memories written before migration 007 (or by clients that only set
-- metadata.type) have no metadata_type column value, so type-filtered recall,
-- which pre-filters on the column, never found them. Idempotent.

UPDATE memory_nodes
SET metadata_type = LEFT(metadata->>'type', 50)
WHERE metadata_type IS NULL
  AND jsonb_typeof(metadata->'type') = 'string';
