-- Frozen owners: background jobs (classification, decay, dedup, pruning)
-- skip them, so their memories and edges stay exactly as they are. Use it
-- to keep an owner's data as an archive. Freezing does not revoke keys or
-- block reads; revoke the owner's keys separately to stop new writes.
ALTER TABLE owners ADD COLUMN IF NOT EXISTS frozen_at TIMESTAMPTZ;
