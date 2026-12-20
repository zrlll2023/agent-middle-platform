from typing import Any

from psycopg.types.json import Jsonb

from app.core.database import get_db_connection
from app.core.ids import new_id
from app.rag.chunker import ParentChunkData


def _rows_to_dicts(rows: list[Any]) -> list[dict[str, Any]]:
    """把数据库游标返回的行列表转成普通 Python 字典列表，便于上层统一读写字段。"""
    result: list[dict[str, Any]] = []
    for row in rows:
        result.append(dict(row))
    return result


def _build_or_tsquery(segmented_text: str) -> str:
    """把空格分隔的关键词串转成 PostgreSQL 的 OR 全文查询表达式。

    例如输入 "ord-20261219 退货 政策"，输出 "'ord-20261219' | '退货' | '政策'"。
    用单引号包住每个词，可以防止连字符 '-' 被 PG 误当成减号/排除语法。
    """
    quoted_tokens: list[str] = []
    seen: set[str] = set()

    for raw in segmented_text.split():
        cleaned = raw.replace("'", "").strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        quoted_tokens.append(f"'{cleaned}'")
        # 最多取前 32 个词，避免超长问题拼出过大的 tsquery
        if len(quoted_tokens) >= 32:
            break

    return " | ".join(quoted_tokens)


async def create_knowledge_base(
    *,
    tenant_id: str,
    code: str,
    name: str,
    description: str,
    embedding_model: str,
    embedding_dim: int,
    chunk_config: dict[str, Any],
) -> dict[str, Any]:
    """在 knowledge_bases 表插入一条知识库记录并返回刚写入的完整行。"""
    kb_id = new_id("kb")
    sql = """
        INSERT INTO knowledge_bases (
            id, tenant_id, code, name, description,
            embedding_model, embedding_dim, chunk_config
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING *
    """
    # async with 相当于 Java 的 try-with-resources，离开代码块自动归还数据库连接和关闭游标
    async with get_db_connection() as conn:
        async with conn.cursor() as cur:
            # Jsonb(...) 用于告诉 psycopg 驱动把 Python 字典按 PostgreSQL JSONB 类型写入
            await cur.execute(
                sql,
                (
                    kb_id,
                    tenant_id,
                    code,
                    name,
                    description,
                    embedding_model,
                    embedding_dim,
                    Jsonb(chunk_config),
                ),
            )
            row = await cur.fetchone()
        await conn.commit()

    return dict(row) if row is not None else {}


async def list_knowledge_bases(tenant_id: str) -> list[dict[str, Any]]:
    """按创建时间倒序查询当前租户下的全部知识库。"""
    sql = """
        SELECT * FROM knowledge_bases
        WHERE tenant_id = %s
        ORDER BY created_at DESC
    """
    async with get_db_connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(sql, (tenant_id,))
            rows = await cur.fetchall()
    return _rows_to_dicts(rows)


async def get_knowledge_base(tenant_id: str, kb_id_or_code: str) -> dict[str, Any] | None:
    """按知识库 ID 或租户内可读编码（code）查询单条知识库记录，查不到返回 None。"""
    sql = """
        SELECT * FROM knowledge_bases
        WHERE tenant_id = %s AND (id = %s OR code = %s)
        LIMIT 1
    """
    async with get_db_connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(sql, (tenant_id, kb_id_or_code, kb_id_or_code))
            row = await cur.fetchone()
    return dict(row) if row is not None else None


async def resolve_kb_ids(tenant_id: str, identifiers: list[str]) -> list[str]:
    """把调用方传入的知识库 ID 或 code 列表，统一转换成当前租户下真实存在的 kb_id 列表。"""
    if not identifiers:
        return []

    sql = """
        SELECT id FROM knowledge_bases
        WHERE tenant_id = %s AND (id = ANY(%s) OR code = ANY(%s))
    """
    async with get_db_connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(sql, (tenant_id, identifiers, identifiers))
            rows = await cur.fetchall()

    kb_ids: list[str] = []
    for row in rows:
        kb_ids.append(str(row["id"]))
    return kb_ids


async def delete_knowledge_base(tenant_id: str, kb_id: str) -> bool:
    """按租户与 kb_id 级联删除知识库，返回是否真的删到了记录。"""
    sql = "DELETE FROM knowledge_bases WHERE tenant_id = %s AND id = %s"
    async with get_db_connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(sql, (tenant_id, kb_id))
            deleted = cur.rowcount > 0
        await conn.commit()
    return deleted


async def create_document(
    *,
    tenant_id: str,
    kb_id: str,
    title: str,
    file_name: str,
    file_type: str,
    file_size: int,
    file_hash: str,
    storage_uri: str,
    status: str = "parsing",
) -> dict[str, Any]:
    """在 kb_documents 表中插入一条文档主记录并返回完整行。"""
    doc_id = new_id("doc")
    sql = """
        INSERT INTO kb_documents (
            id, tenant_id, kb_id, title, file_name, file_type,
            file_size, file_hash, storage_uri, status
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING *
    """
    async with get_db_connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                sql,
                (
                    doc_id,
                    tenant_id,
                    kb_id,
                    title,
                    file_name,
                    file_type,
                    file_size,
                    file_hash,
                    storage_uri,
                    status,
                ),
            )
            row = await cur.fetchone()
        await conn.commit()

    return dict(row) if row is not None else {}


async def find_active_document_by_hash(
    tenant_id: str, kb_id: str, file_hash: str
) -> dict[str, Any] | None:
    """查询同一知识库内是否已有相同 Hash 且未失败的文档，用于阻止重复上传。"""
    sql = """
        SELECT * FROM kb_documents
        WHERE tenant_id = %s AND kb_id = %s AND file_hash = %s AND status <> 'failed'
        LIMIT 1
    """
    async with get_db_connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(sql, (tenant_id, kb_id, file_hash))
            row = await cur.fetchone()
    return dict(row) if row is not None else None


async def list_documents(tenant_id: str, kb_id: str | None = None) -> list[dict[str, Any]]:
    """查询当前租户下的文档列表，如果传入了 kb_id 则只查该知识库下的文档。"""
    if kb_id:
        sql = """
            SELECT * FROM kb_documents
            WHERE tenant_id = %s AND kb_id = %s
            ORDER BY created_at DESC
        """
        params: tuple[Any, ...] = (tenant_id, kb_id)
    else:
        sql = """
            SELECT * FROM kb_documents
            WHERE tenant_id = %s
            ORDER BY created_at DESC
        """
        params = (tenant_id,)

    async with get_db_connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(sql, params)
            rows = await cur.fetchall()
    return _rows_to_dicts(rows)


async def get_document(tenant_id: str, doc_id: str) -> dict[str, Any] | None:
    """按租户与 doc_id 查询单条文档记录。"""
    sql = "SELECT * FROM kb_documents WHERE tenant_id = %s AND id = %s LIMIT 1"
    async with get_db_connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(sql, (tenant_id, doc_id))
            row = await cur.fetchone()
    return dict(row) if row is not None else None


async def mark_document_parsing(tenant_id: str, doc_id: str) -> None:
    """把处于 pending 状态的文档切换为 parsing，供后台任务正式开始解析前调用。"""
    sql = """
        UPDATE kb_documents
        SET status = 'parsing', error_message = NULL, updated_at = NOW()
        WHERE tenant_id = %s AND id = %s
    """
    async with get_db_connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(sql, (tenant_id, doc_id))
        await conn.commit()


async def mark_document_failed(tenant_id: str, doc_id: str, error_message: str) -> None:
    """把解析或向量化失败的文档更新为 failed 状态，并截断保存前 1000 字错误信息。"""
    sql = """
        UPDATE kb_documents
        SET status = 'failed', error_message = %s, updated_at = NOW()
        WHERE tenant_id = %s AND id = %s
    """
    async with get_db_connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(sql, (error_message[:1000], tenant_id, doc_id))
        await conn.commit()


async def delete_document(tenant_id: str, doc_id: str) -> dict[str, Any] | None:
    """删除文档主记录（外键会自动级联删除父子切片），并返回被删记录供清理本地文件。"""
    sql = "DELETE FROM kb_documents WHERE tenant_id = %s AND id = %s RETURNING *"
    async with get_db_connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(sql, (tenant_id, doc_id))
            row = await cur.fetchone()
        await conn.commit()
    return dict(row) if row is not None else None


async def save_chunks_and_mark_ready(
    *,
    tenant_id: str,
    kb_id: str,
    doc_id: str,
    page_count: int,
    parents: list[ParentChunkData],
    child_embeddings: list[list[float]],
) -> dict[str, Any]:
    """在一个数据库事务内原子写入父切片、子切片（向量+全文索引）并把文档状态改为 ready。

    如果写入过程任何一步出错，整个事务会自动回滚，不会在库里留下残缺切片。
    """
    parent_sql = """
        INSERT INTO kb_parent_chunks (
            id, tenant_id, kb_id, doc_id, chunk_index,
            page_start, page_end, content
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
    """
    child_sql = """
        INSERT INTO kb_child_chunks (
            id, tenant_id, kb_id, doc_id, parent_id, chunk_index,
            page_start, page_end, content, embedding, fts_vector
        )
        VALUES (
            %s, %s, %s, %s, %s, %s,
            %s, %s, %s, %s, to_tsvector('simple', %s)
        )
    """
    update_doc_sql = """
        UPDATE kb_documents
        SET status = 'ready', page_count = %s, error_message = NULL, updated_at = NOW()
        WHERE tenant_id = %s AND id = %s
        RETURNING *
    """

    # 1. 为每个父切片和子切片生成唯一 ID，并把扁平的向量列表按顺序配对到对应子切片
    parent_rows: list[tuple[Any, ...]] = []
    child_rows: list[tuple[Any, ...]] = []
    vec_cursor = 0

    for parent in parents:
        parent_id = new_id("pchunk")
        parent_rows.append(
            (
                parent_id,
                tenant_id,
                kb_id,
                doc_id,
                parent.chunk_index,
                parent.page_start,
                parent.page_end,
                parent.content,
            )
        )
        for child in parent.children:
            child_rows.append(
                (
                    new_id("chunk"),
                    tenant_id,
                    kb_id,
                    doc_id,
                    parent_id,
                    child.chunk_index,
                    child.page_start,
                    child.page_end,
                    child.content,
                    child_embeddings[vec_cursor],
                    child.fts_text,
                )
            )
            vec_cursor += 1

    # 2. 开启显式事务（async with conn.transaction() 正常结束自动提交，抛异常自动回滚）
    async with get_db_connection() as conn:
        async with conn.transaction():
            async with conn.cursor() as cur:
                if parent_rows:
                    await cur.executemany(parent_sql, parent_rows)
                if child_rows:
                    await cur.executemany(child_sql, child_rows)
                await cur.execute(update_doc_sql, (page_count, tenant_id, doc_id))
                doc_row = await cur.fetchone()

    return dict(doc_row) if doc_row is not None else {}


async def search_vector_chunks(
    *,
    tenant_id: str,
    query_embedding: list[float],
    kb_ids: list[str] | None,
    limit: int,
) -> list[dict[str, Any]]:
    """按租户与可选知识库范围执行 pgvector 向量余弦相似度检索，返回最相似的 Top-N 子切片。

    关键规范：必须在显式事务内先执行 SET LOCAL hnsw.iterative_scan = relaxed_order，
    防止带 tenant_id 过滤条件时 HNSW 索引提前截断导致漏召回，且不污染连接池里的其他连接。
    """
    # 1. 根据是否限定 kb_ids 准备对应的查询 SQL 与参数元组
    if kb_ids:
        sql = """
            SELECT id, parent_id, doc_id, kb_id, page_start, page_end,
                   1 - (embedding <=> %s::vector) AS cosine_score
            FROM kb_child_chunks
            WHERE tenant_id = %s AND kb_id = ANY(%s)
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """
        params: tuple[Any, ...] = (query_embedding, tenant_id, kb_ids, query_embedding, limit)
    else:
        sql = """
            SELECT id, parent_id, doc_id, kb_id, page_start, page_end,
                   1 - (embedding <=> %s::vector) AS cosine_score
            FROM kb_child_chunks
            WHERE tenant_id = %s
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """
        params = (query_embedding, tenant_id, query_embedding, limit)

    # 2. 在事务内开启迭代扫描并执行向量检索
    async with get_db_connection() as conn:
        async with conn.transaction():
            async with conn.cursor() as cur:
                await cur.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
                await cur.execute(sql, params)
                rows = await cur.fetchall()
    return _rows_to_dicts(rows)


async def search_fts_chunks(
    *,
    tenant_id: str,
    segmented_query: str,
    kb_ids: list[str] | None,
    limit: int,
) -> list[dict[str, Any]]:
    """使用 PostgreSQL 原生 tsvector 全文检索召回关键词精确匹配的子切片。"""
    # 1. 把分词后的关键词拼成安全的 PG OR 查询语句；如果没有有效词直接返回空列表
    tsquery_expr = _build_or_tsquery(segmented_query)
    if not tsquery_expr:
        return []

    # 2. 按是否限定 kb_ids 执行全文检索并按 ts_rank_cd 相关性降序返回
    if kb_ids:
        sql = """
            SELECT id, parent_id, doc_id, kb_id, page_start, page_end,
                   ts_rank_cd(fts_vector, to_tsquery('simple', %s)) AS fts_score
            FROM kb_child_chunks
            WHERE tenant_id = %s
              AND kb_id = ANY(%s)
              AND fts_vector @@ to_tsquery('simple', %s)
            ORDER BY fts_score DESC
            LIMIT %s
        """
        params: tuple[Any, ...] = (tsquery_expr, tenant_id, kb_ids, tsquery_expr, limit)
    else:
        sql = """
            SELECT id, parent_id, doc_id, kb_id, page_start, page_end,
                   ts_rank_cd(fts_vector, to_tsquery('simple', %s)) AS fts_score
            FROM kb_child_chunks
            WHERE tenant_id = %s
              AND fts_vector @@ to_tsquery('simple', %s)
            ORDER BY fts_score DESC
            LIMIT %s
        """
        params = (tsquery_expr, tenant_id, tsquery_expr, limit)

    async with get_db_connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(sql, params)
            rows = await cur.fetchall()
    return _rows_to_dicts(rows)


async def search_trgm_chunks(
    *,
    tenant_id: str,
    exact_terms: list[str],
    kb_ids: list[str] | None,
    limit: int,
) -> list[dict[str, Any]]:
    """使用 PostgreSQL pg_trgm 索引对局部型号/订单号/报错码执行子串精确兜底检索。

    适用场景：文档里是 ERR_PAY_40128，但用户只搜半截 40128 时，tsvector 整词匹配会漏召回，
    此时通过 content ILIKE ANY(...) 命中 gin_trgm_ops 索引，毫秒级捞回精确片段。
    """
    if not exact_terms:
        return []

    # 1. 把每个精确词转成安全转义后的 %词% 匹配模式（转义 % 和 _ 防止被当成 SQL 通配符）
    like_patterns: list[str] = []
    primary_term = ""
    for term in exact_terms:
        escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        like_patterns.append(f"%{escaped}%")
        if len(term) > len(primary_term):
            primary_term = term

    # 2. 按是否限定 kb_ids 执行 ILIKE 兜底查询，按三元组相似度降序返回
    if kb_ids:
        sql = """
            SELECT id, parent_id, doc_id, kb_id, page_start, page_end,
                   GREATEST(similarity(content, %s), 0.1) AS trgm_score
            FROM kb_child_chunks
            WHERE tenant_id = %s
              AND kb_id = ANY(%s)
              AND content ILIKE ANY(%s)
            ORDER BY trgm_score DESC
            LIMIT %s
        """
        params: tuple[Any, ...] = (primary_term, tenant_id, kb_ids, like_patterns, limit)
    else:
        sql = """
            SELECT id, parent_id, doc_id, kb_id, page_start, page_end,
                   GREATEST(similarity(content, %s), 0.1) AS trgm_score
            FROM kb_child_chunks
            WHERE tenant_id = %s
              AND content ILIKE ANY(%s)
            ORDER BY trgm_score DESC
            LIMIT %s
        """
        params = (primary_term, tenant_id, like_patterns, limit)

    async with get_db_connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(sql, params)
            rows = await cur.fetchall()
    return _rows_to_dicts(rows)


async def get_parent_chunks_by_ids(
    tenant_id: str, parent_ids: list[str]
) -> dict[str, dict[str, Any]]:
    """按 parent_id 列表批量回表查询父切片全文及文档标题，返回 {parent_id: 行数据} 字典。"""
    if not parent_ids:
        return {}

    sql = """
        SELECT p.id, p.doc_id, p.kb_id, p.page_start, p.page_end, p.content, d.title
        FROM kb_parent_chunks p
        JOIN kb_documents d ON d.id = p.doc_id
        WHERE p.tenant_id = %s AND p.id = ANY(%s)
    """
    async with get_db_connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(sql, (tenant_id, parent_ids))
            rows = await cur.fetchall()

    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        result[str(row["id"])] = dict(row)
    return result
