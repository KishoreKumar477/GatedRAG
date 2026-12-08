CREATE EXTENSION IF NOT EXISTS vector;

-- Create a restricted application role that CANNOT bypass RLS
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_catalog.pg_roles WHERE rolname = 'rag_app_user') THEN
        CREATE ROLE rag_app_user LOGIN PASSWORD 'rag_app_password';
    END IF;
END
$$;

CREATE TABLE IF NOT EXISTS document_chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id TEXT NOT NULL,
    source_doc_id TEXT NOT NULL,
    access_level INT NOT NULL DEFAULT 1, -- 1=Public/Intern, 2=Employee, 3=Manager, 4=Executive
    section_header TEXT,
    content TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding vector(768) NOT NULL,
    -- Generated tsvector combining section header (weight A) and body text (weight B)
    content_tsv tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(section_header, '')), 'A') ||
        setweight(to_tsvector('english', coalesce(content, '')), 'B')
    ) STORED,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Indexes for dense HNSW vector search, sparse GIN keyword search, and tenancy
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON document_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS idx_chunks_tsv_gin
    ON document_chunks USING gin (content_tsv);

CREATE INDEX IF NOT EXISTS idx_chunks_tenant_access
    ON document_chunks (tenant_id, access_level);

-- Grant table privileges to the non-superuser app role
GRANT USAGE ON SCHEMA public TO rag_app_user;
GRANT SELECT, INSERT, UPDATE, DELETE ON document_chunks TO rag_app_user;

-- Enable and FORCE Row-Level Security (RLS)
ALTER TABLE document_chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE document_chunks FORCE ROW LEVEL SECURITY;

-- Policy: Deny-by-default unless current_setting('app.tenant_id') matches row tenant_id
-- AND current_setting('app.user_role')::int >= row access_level
DROP POLICY IF EXISTS tenant_and_role_isolation ON document_chunks;
CREATE POLICY tenant_and_role_isolation ON document_chunks
    AS PERMISSIVE
    FOR ALL
    TO rag_app_user
    USING (
        tenant_id = current_setting('app.tenant_id', true)
        AND access_level <= COALESCE(NULLIF(current_setting('app.user_role', true), '')::int, 0)
    )
    WITH CHECK (
        tenant_id = current_setting('app.tenant_id', true)
    );