-- Non-superuser application role. Superusers and BYPASSRLS roles skip
-- row-level security, so the app must not connect as the schema owner.
-- Idempotent. Run as the schema owner. Expects psql variable app_password:
--   psql -v app_password='...' -f app-role.sql

SELECT format('CREATE ROLE engram_app LOGIN NOSUPERUSER NOBYPASSRLS PASSWORD %L',
              :'app_password')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'engram_app')
\gexec

GRANT USAGE ON SCHEMA public TO engram_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO engram_app;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO engram_app;

-- Tables and sequences created later by the schema owner (migrations).
ALTER DEFAULT PRIVILEGES IN SCHEMA public
  GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO engram_app;
ALTER DEFAULT PRIVILEGES IN SCHEMA public
  GRANT USAGE, SELECT ON SEQUENCES TO engram_app;
