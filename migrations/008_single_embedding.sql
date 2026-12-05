-- Single embedding mode: memories can carry one vector instead of six.
--
-- In single mode (ENGRAM_EMBEDDING_MODE=single, the default) the one
-- embedding is stored in vec_semantic and the other five axis columns stay
-- empty. HNSW indexes skip empty rows, so single mode keeps one vector index
-- in use instead of six. Six axis deployments are unaffected: every row they
-- write still fills all six columns.
--
-- Dropping NOT NULL changes the catalog only; no table rewrite. The short
-- lock is bounded so a busy table fails the migration instead of queueing
-- behind long transactions.
SET LOCAL lock_timeout = '5s';

ALTER TABLE memory_nodes
    ALTER COLUMN vec_temporal   DROP NOT NULL,
    ALTER COLUMN vec_emotional  DROP NOT NULL,
    ALTER COLUMN vec_sensory    DROP NOT NULL,
    ALTER COLUMN vec_action     DROP NOT NULL,
    ALTER COLUMN vec_procedural DROP NOT NULL;
