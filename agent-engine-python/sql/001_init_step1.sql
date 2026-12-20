-- =============================================================================
-- agent-engine-python Step 1 初始化建表脚本 (PostgreSQL 16)
-- 目标数据库：agent_engine
-- 依赖扩展：pgvector (>= 0.8.0)、pg_trgm
-- 覆盖范围：Step 1.1（生产级企业知识库） + Step 1.2（AI 智能客服与业务工具闭环）
--
-- 执行方式（psql 示例）：
--   psql -U postgres -d agent_engine -f 001_init_step1.sql
--
-- 注意：若默认 Embedding 模型维度不是 1024（例如 768 或 1536），
--       请在首次执行前修改 kb_child_chunks.embedding 的 VECTOR(1024) 维度。
-- =============================================================================

BEGIN;

-- -----------------------------------------------------------------------------
-- 0. 扩展与通用触发器函数
-- -----------------------------------------------------------------------------
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE OR REPLACE FUNCTION set_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- =============================================================================
-- Step 1.1：生产级企业知识库（4 张表）
-- =============================================================================

-- -----------------------------------------------------------------------------
-- 1. knowledge_bases：知识库元信息表
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS knowledge_bases (
    id              VARCHAR(64)  PRIMARY KEY,                   -- kb_<ULID>
    tenant_id       VARCHAR(64)  NOT NULL,
    code            VARCHAR(64)  NOT NULL,                      -- 租户内可读标识，如 policy_01
    name            VARCHAR(128) NOT NULL,                      -- 展示名称（不要求唯一）
    description     TEXT         NOT NULL DEFAULT '',
    embedding_model VARCHAR(128) NOT NULL,
    embedding_dim   INT          NOT NULL,                      -- 创建时与系统全局维度硬校验
    chunk_config    JSONB        NOT NULL DEFAULT '{}'::jsonb,  -- 父/子切片大小与重叠度等配置
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_knowledge_bases_tenant_code UNIQUE (tenant_id, code)
);

CREATE INDEX IF NOT EXISTS idx_knowledge_bases_tenant_created
    ON knowledge_bases (tenant_id, created_at DESC);

DROP TRIGGER IF EXISTS trg_knowledge_bases_updated_at ON knowledge_bases;
CREATE TRIGGER trg_knowledge_bases_updated_at
    BEFORE UPDATE ON knowledge_bases
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

COMMENT ON TABLE knowledge_bases IS '知识库元信息表';

-- -----------------------------------------------------------------------------
-- 2. kb_documents：文档主表
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS kb_documents (
    id              VARCHAR(64)  PRIMARY KEY,                   -- doc_<ULID>
    tenant_id       VARCHAR(64)  NOT NULL,
    kb_id           VARCHAR(64)  NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
    title           VARCHAR(255) NOT NULL,
    file_name       VARCHAR(255) NOT NULL,
    file_type       VARCHAR(32)  NOT NULL,                      -- pdf / docx / md / txt
    file_size       BIGINT       NOT NULL DEFAULT 0,
    file_hash       VARCHAR(64)  NOT NULL,                      -- SHA-256
    storage_uri     TEXT         NOT NULL DEFAULT '',
    page_count      INT,
    status          VARCHAR(32)  NOT NULL DEFAULT 'pending',    -- pending / parsing / ready / failed
    error_message   TEXT,
    metadata        JSONB        NOT NULL DEFAULT '{}'::jsonb,
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    CONSTRAINT ck_kb_documents_status
        CHECK (status IN ('pending', 'parsing', 'ready', 'failed'))
);

-- 防并发重复上传同一文档，同时允许解析失败的文档直接重传
CREATE UNIQUE INDEX IF NOT EXISTS uq_kb_docs_active_hash
    ON kb_documents (tenant_id, kb_id, file_hash)
    WHERE status <> 'failed';

CREATE INDEX IF NOT EXISTS idx_kb_documents_tenant_kb_created
    ON kb_documents (tenant_id, kb_id, created_at DESC);

DROP TRIGGER IF EXISTS trg_kb_documents_updated_at ON kb_documents;
CREATE TRIGGER trg_kb_documents_updated_at
    BEFORE UPDATE ON kb_documents
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

COMMENT ON TABLE kb_documents IS '知识库文档主表';

-- -----------------------------------------------------------------------------
-- 3. kb_parent_chunks：父切片表（命中后喂给大模型的完整上下文段落）
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS kb_parent_chunks (
    id              VARCHAR(64)  PRIMARY KEY,                   -- pchunk_<ULID>
    tenant_id       VARCHAR(64)  NOT NULL,
    kb_id           VARCHAR(64)  NOT NULL,
    doc_id          VARCHAR(64)  NOT NULL REFERENCES kb_documents(id) ON DELETE CASCADE,
    chunk_index     INT          NOT NULL,
    page_start      INT,                                        -- 起始页码（1-based）
    page_end        INT,                                        -- 结束页码（单页时等于 page_start）
    section_title   VARCHAR(255),
    content         TEXT         NOT NULL,
    token_count     INT,
    metadata        JSONB        NOT NULL DEFAULT '{}'::jsonb,
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_kb_parent_chunks_tenant_doc_idx
    ON kb_parent_chunks (tenant_id, doc_id, chunk_index);

COMMENT ON TABLE kb_parent_chunks IS '知识库父切片表';

-- -----------------------------------------------------------------------------
-- 4. kb_child_chunks：子切片与混合检索表（向量 + 全文同表双路召回）
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS kb_child_chunks (
    id              VARCHAR(64)  PRIMARY KEY,                   -- chunk_<ULID>
    tenant_id       VARCHAR(64)  NOT NULL,
    kb_id           VARCHAR(64)  NOT NULL,
    doc_id          VARCHAR(64)  NOT NULL,                      -- 冗余查询列；级联删除仅走 parent_id 单链
    parent_id       VARCHAR(64)  NOT NULL REFERENCES kb_parent_chunks(id) ON DELETE CASCADE,
    chunk_index     INT          NOT NULL,
    page_start      INT,
    page_end        INT,
    content         TEXT         NOT NULL,
    embedding       VECTOR(1024) NOT NULL,                      -- 首次建表前按所选 Embedding 模型维度确认
    fts_vector      TSVECTOR     NOT NULL,                      -- Python 侧 jieba 分词后写入 simple tsvector
    metadata        JSONB        NOT NULL DEFAULT '{}'::jsonb,
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

-- 向量检索 HNSW 索引（多租户查询事务内需执行 SET LOCAL hnsw.iterative_scan = relaxed_order;）
CREATE INDEX IF NOT EXISTS idx_kb_child_chunks_embedding_hnsw
    ON kb_child_chunks USING hnsw (embedding vector_cosine_ops);

-- 原生全文检索 GIN 索引
CREATE INDEX IF NOT EXISTS idx_kb_child_chunks_fts_gin
    ON kb_child_chunks USING gin (fts_vector);

-- 订单号/型号/报错码子串精确匹配兜底索引
CREATE INDEX IF NOT EXISTS idx_kb_child_chunks_content_trgm
    ON kb_child_chunks USING gin (content gin_trgm_ops);

CREATE INDEX IF NOT EXISTS idx_kb_child_chunks_tenant_kb
    ON kb_child_chunks (tenant_id, kb_id);

CREATE INDEX IF NOT EXISTS idx_kb_child_chunks_parent_id
    ON kb_child_chunks (parent_id);

CREATE INDEX IF NOT EXISTS idx_kb_child_chunks_doc_id
    ON kb_child_chunks (doc_id);

COMMENT ON TABLE kb_child_chunks IS '知识库子切片与混合检索表';

-- =============================================================================
-- Step 1.2：AI 智能客服、业务工具与技能闭环（4 张表）
-- =============================================================================

-- -----------------------------------------------------------------------------
-- 5. registered_tools：工具注册表
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS registered_tools (
    id                VARCHAR(64)  PRIMARY KEY,                 -- tool_<ULID>
    tenant_id         VARCHAR(64)  NOT NULL,
    client_id         VARCHAR(128) NOT NULL,                    -- 绑定接入方应用名（如 demo-java）
    tool_type         VARCHAR(32)  NOT NULL DEFAULT 'java_callback', -- java_callback / builtin / mcp
    name              VARCHAR(128) NOT NULL,
    description       TEXT         NOT NULL,
    callback_url      TEXT,
    risk_level        VARCHAR(16)  NOT NULL DEFAULT 'low',      -- low / medium / high
    parameters_schema JSONB        NOT NULL DEFAULT '{}'::jsonb,
    enabled           BOOLEAN      NOT NULL DEFAULT TRUE,
    last_synced_at    TIMESTAMPTZ,
    created_at        TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at        TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_registered_tools_tenant_name UNIQUE (tenant_id, name),
    CONSTRAINT ck_registered_tools_type
        CHECK (tool_type IN ('java_callback', 'builtin', 'mcp')),
    CONSTRAINT ck_registered_tools_risk
        CHECK (risk_level IN ('low', 'medium', 'high'))
);

CREATE INDEX IF NOT EXISTS idx_registered_tools_tenant_client
    ON registered_tools (tenant_id, client_id, enabled);

DROP TRIGGER IF EXISTS trg_registered_tools_updated_at ON registered_tools;
CREATE TRIGGER trg_registered_tools_updated_at
    BEFORE UPDATE ON registered_tools
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

COMMENT ON TABLE registered_tools IS '工具注册表（Java 回调工具与内置工具）';

-- -----------------------------------------------------------------------------
-- 6. skills：业务技能与 SOP 定义表
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS skills (
    id               VARCHAR(64)  PRIMARY KEY,                  -- skill_<ULID>
    tenant_id        VARCHAR(64)  NOT NULL,
    code             VARCHAR(64)  NOT NULL,                     -- 租户内可读标识，如 after_sales
    name             VARCHAR(128) NOT NULL,                     -- 展示名称（不要求唯一）
    description      TEXT         NOT NULL,                     -- 供意图路由与渐进加载判定
    sop_prompt       TEXT         NOT NULL,                     -- 命中后注入的业务 SOP 文本
    bound_tool_names JSONB        NOT NULL DEFAULT '[]'::jsonb,
    default_kb_ids   JSONB        NOT NULL DEFAULT '[]'::jsonb,
    version          INT          NOT NULL DEFAULT 1,
    enabled          BOOLEAN      NOT NULL DEFAULT TRUE,
    created_at       TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at       TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_skills_tenant_code UNIQUE (tenant_id, code)
);

CREATE INDEX IF NOT EXISTS idx_skills_tenant_enabled
    ON skills (tenant_id, enabled);

DROP TRIGGER IF EXISTS trg_skills_updated_at ON skills;
CREATE TRIGGER trg_skills_updated_at
    BEFORE UPDATE ON skills
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

COMMENT ON TABLE skills IS '业务技能与渐进加载 SOP 定义表';

-- -----------------------------------------------------------------------------
-- 7. agent_runs：运行实例与用量审计主表
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS agent_runs (
    id            VARCHAR(64)  PRIMARY KEY,                     -- run_<ULID>
    tenant_id     VARCHAR(64)  NOT NULL,
    user_id       VARCHAR(64),
    session_id    VARCHAR(64)  NOT NULL,
    trace_id      VARCHAR(64),                                  -- OpenTelemetry trace_id
    query         TEXT         NOT NULL,
    final_answer  TEXT,
    status        VARCHAR(32)  NOT NULL DEFAULT 'running',      -- running / awaiting_approval / completed / cancelled / failed
    loaded_skills JSONB        NOT NULL DEFAULT '[]'::jsonb,
    citations     JSONB        NOT NULL DEFAULT '[]'::jsonb,
    usage         JSONB        NOT NULL DEFAULT '{}'::jsonb,    -- prompt_tokens / completion_tokens / total_tokens / latency_ms
    error_code    INT,                                          -- 五位分段错误码
    error_message TEXT,
    extra_context JSONB        NOT NULL DEFAULT '{}'::jsonb,
    created_at    TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at    TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    finished_at   TIMESTAMPTZ,
    CONSTRAINT ck_agent_runs_status
        CHECK (status IN ('running', 'awaiting_approval', 'completed', 'cancelled', 'failed'))
);

CREATE INDEX IF NOT EXISTS idx_agent_runs_tenant_session_created
    ON agent_runs (tenant_id, session_id, created_at ASC);

CREATE INDEX IF NOT EXISTS idx_agent_runs_tenant_trace
    ON agent_runs (tenant_id, trace_id);

CREATE INDEX IF NOT EXISTS idx_agent_runs_tenant_status
    ON agent_runs (tenant_id, status);

DROP TRIGGER IF EXISTS trg_agent_runs_updated_at ON agent_runs;
CREATE TRIGGER trg_agent_runs_updated_at
    BEFORE UPDATE ON agent_runs
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

COMMENT ON TABLE agent_runs IS 'Agent 运行实例、溯源与用量审计主表';

-- -----------------------------------------------------------------------------
-- 8. tool_invocations：工具调用记录表（预留审批字段以便平滑演进）
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS tool_invocations (
    id                 VARCHAR(64)  PRIMARY KEY,                -- call_<ULID>
    tenant_id          VARCHAR(64)  NOT NULL,
    run_id             VARCHAR(64)  NOT NULL REFERENCES agent_runs(id) ON DELETE CASCADE,
    session_id         VARCHAR(64)  NOT NULL,
    tool_name          VARCHAR(128) NOT NULL,
    tool_type          VARCHAR(32)  NOT NULL,
    risk_level         VARCHAR(16)  NOT NULL DEFAULT 'low',
    arguments          JSONB        NOT NULL DEFAULT '{}'::jsonb,
    modified_arguments JSONB,
    status             VARCHAR(32)  NOT NULL DEFAULT 'running', -- pending_approval / approved / rejected / running / succeeded / failed
    approval_comment   TEXT,
    approved_by        VARCHAR(64),
    expires_at         TIMESTAMPTZ,
    result_summary     JSONB,
    latency_ms         INT,
    error_message      TEXT,
    created_at         TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at         TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    CONSTRAINT ck_tool_invocations_status
        CHECK (status IN ('pending_approval', 'approved', 'rejected', 'running', 'succeeded', 'failed'))
);

CREATE INDEX IF NOT EXISTS idx_tool_invocations_tenant_run
    ON tool_invocations (tenant_id, run_id, created_at ASC);

CREATE INDEX IF NOT EXISTS idx_tool_invocations_tenant_status
    ON tool_invocations (tenant_id, status);

DROP TRIGGER IF EXISTS trg_tool_invocations_updated_at ON tool_invocations;
CREATE TRIGGER trg_tool_invocations_updated_at
    BEFORE UPDATE ON tool_invocations
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

COMMENT ON TABLE tool_invocations IS '工具调用审计与审批记录表';

COMMIT;
