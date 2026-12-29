# -*- coding: utf-8 -*-
"""知识库索引核心：ChromaDB 向量索引 + SQLite/FTS5 BM25 索引 + RRF 混合检索 + 元数据与上下文管理。"""
import contextlib
import json
import logging
import math
import os
import sqlite3
import threading
import time
from pathlib import Path

import kb_config as cfg
import kb_parse as kp
from kb_embed import Embedder, free_gpu_mib

cfg.ensure_env()

logger = logging.getLogger("kb.core")

_LOCK = threading.RLock()
_EMBEDDER_LOCK = threading.RLock()
_CHROMA_LOCK = threading.RLock()

_chroma_client = None
_chroma_col = None
_embedder = None
_embedder_threads = 8
_batch_gpu_allowed = False      # 默认 False：前台 Pi search 永远纯 CPU；仅离线批量建库脚本显式开启
_last_gpu_vram_check_ts = 0.0


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(cfg.DB_PATH), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 30000")
    return conn


def init_db():
    cfg.ensure_env()
    with _LOCK:
        conn = get_conn()
        try:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS files (
                    doc_key TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL,
                    rel_path TEXT NOT NULL,
                    local_path TEXT NOT NULL,
                    g_path TEXT NOT NULL DEFAULT '',
                    category TEXT NOT NULL,
                    title TEXT NOT NULL,
                    source_url TEXT NOT NULL DEFAULT '',
                    license TEXT NOT NULL DEFAULT '',
                    origin TEXT NOT NULL DEFAULT 'local',
                    mtime REAL NOT NULL DEFAULT 0,
                    size INTEGER NOT NULL DEFAULT 0,
                    indexed_sha256 TEXT NOT NULL DEFAULT '',
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    indexed_at REAL NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'ok',
                    warning TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_files_source ON files(source_id);
                CREATE INDEX IF NOT EXISTS idx_files_cat ON files(category);

                CREATE TABLE IF NOT EXISTS chunks (
                    rid INTEGER PRIMARY KEY AUTOINCREMENT,
                    chunk_id TEXT UNIQUE NOT NULL,
                    doc_key TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    chunk_idx INTEGER NOT NULL,
                    heading TEXT NOT NULL DEFAULT '',
                    locator TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL,
                    FOREIGN KEY(doc_key) REFERENCES files(doc_key) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_key, chunk_idx);
                CREATE INDEX IF NOT EXISTS idx_chunks_cat ON chunks(category);

                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    fts_text,
                    heading_fts,
                    tokenize='unicode61'
                );

                CREATE TABLE IF NOT EXISTS meta_kv (
                    k TEXT PRIMARY KEY,
                    v TEXT NOT NULL
                );
                """
            )
            conn.commit()
        finally:
            conn.close()


def get_meta(key: str, default=None):
    init_db()
    conn = get_conn()
    try:
        row = conn.execute("SELECT v FROM meta_kv WHERE k=?", (key,)).fetchone()
        return json.loads(row["v"]) if row else default
    finally:
        conn.close()


def set_meta(key: str, value):
    init_db()
    conn = get_conn()
    try:
        conn.execute("INSERT OR REPLACE INTO meta_kv(k, v) VALUES(?, ?)", (key, json.dumps(value, ensure_ascii=False)))
        conn.commit()
    finally:
        conn.close()


def get_collection():
    global _chroma_client, _chroma_col
    with _CHROMA_LOCK:
        if _chroma_col is None:
            import chromadb
            from chromadb.config import Settings
            _chroma_client = chromadb.PersistentClient(
                path=str(cfg.VECTOR_DIR),
                settings=Settings(anonymized_telemetry=False, is_persistent=True),
            )
            _chroma_col = _chroma_client.get_or_create_collection(
                name="kb_chunks",
                metadata={"hnsw:space": "cosine"},
            )
        return _chroma_col


def set_batch_gpu(enabled: bool = True, threads: int | None = None):
    """仅由离线批量建库脚本调用：声明本进程允许在满足显存闸门时使用 GPU 嵌入。

    不在 MCP 前台服务中调用此函数，保证日常问答检索始终纯 CPU、不与 Qwen4 争显卡。
    """
    global _batch_gpu_allowed, _embedder_threads, _last_gpu_vram_check_ts
    _batch_gpu_allowed = bool(enabled)
    if threads is not None:
        _embedder_threads = threads
    _last_gpu_vram_check_ts = 0.0  # 下次 get_embedder 立即重新评估显存


def get_embedder(threads: int | None = None) -> Embedder:
    global _embedder, _embedder_threads, _last_gpu_vram_check_ts
    with _EMBEDDER_LOCK:
        if threads is not None:
            _embedder_threads = threads
        now = time.time()
        # 仅在批量建库 GPU 模式下按 20 秒节流检查一次空闲显存（或刚切换开关时立即检查）
        if _batch_gpu_allowed and (now - _last_gpu_vram_check_ts >= 20.0):
            _last_gpu_vram_check_ts = now
            fm = free_gpu_mib()
            can_gpu = (fm >= cfg.EMBED_GPU_MIN_FREE_MIB)
            if can_gpu and (_embedder is None or _embedder.gpu_layers == 0):
                # 若已有纯 CPU 嵌入进程在跑则先关闭，切到 GPU
                if _embedder is not None:
                    _embedder.close()
                    _embedder = None
                _embedder = Embedder(threads=_embedder_threads, gpu_layers=cfg.EMBED_GPU_LAYERS)
                logger.info("批量建库启用 GPU 嵌入（当前空闲显存 %d MiB >= 阈值 %d MiB）", fm, cfg.EMBED_GPU_MIN_FREE_MIB)
            elif (not can_gpu) and _embedder is not None and _embedder.gpu_layers > 0:
                # 显存变紧（例如用户启动了 Qwen4），主动把嵌入切回纯 CPU，让出显存
                _embedder.close()
                _embedder = Embedder(threads=_embedder_threads, gpu_layers=0)
                logger.warning("空闲显存降至 %d MiB（< %d MiB），嵌入已自动切回纯 CPU", fm, cfg.EMBED_GPU_MIN_FREE_MIB)
        if _embedder is None:
            _embedder = Embedder(threads=_embedder_threads, gpu_layers=0)
        return _embedder


def fit_text_bytes(text: str, max_bytes: int) -> str:
    """按 UTF-8 字节上限安全截断字符串，不切断多字节汉字，末尾加省略号。"""
    b = text.encode("utf-8")
    if len(b) <= max_bytes:
        return text
    if max_bytes <= 12:
        return b[:max_bytes].decode("utf-8", errors="ignore")
    cut = b[:max_bytes - 4]
    s = cut.decode("utf-8", errors="ignore")
    return s.rstrip() + " …"


def _extract_focus_snippet(text: str, query: str, budget_bytes: int) -> str:
    """在块内寻找查询词命中位置，截取最相关的一段（兼顾原文上下文），严格不超过 budget_bytes。"""
    if len(text.encode("utf-8")) <= budget_bytes:
        return text
    # 预算按中文字符数估算：约 3 字节/字，留余量给纯中文最坏情况
    max_chars = max(120, int(budget_bytes * 0.30))
    # 用查询中的多字词/英文词定位最有代表性的命中点
    tokens = [t for t in kp.tokenize_for_fts(query) if len(t) >= 2]
    best_pos = -1
    best_count = -1
    # 投票法：统计每个候选位置附近窗口命中的不同查询词种类数，选出信息最密集的位置
    lowered = text.lower()
    cand_positions = []
    for t in tokens[:16]:
        tl = t.lower()
        p = lowered.find(tl)
        while p != -1 and len(cand_positions) < 40:
            cand_positions.append((p, tl))
            p = lowered.find(tl, p + len(tl))
    for pos, _ in cand_positions:
        win_start = max(0, pos - 150)
        win_end = min(len(text), pos + 300)
        distinct = len({tl for p2, tl in cand_positions if win_start <= p2 <= win_end})
        if distinct > best_count:
            best_count = distinct
            best_pos = pos
    if best_pos < 0 or best_pos <= max_chars // 2:
        return fit_text_bytes(text[:max_chars + 200], budget_bytes)
    start = max(0, best_pos - int(max_chars * 0.3))
    # 回退到换行/句号位置避免从词中间开始
    nl = text.rfind("\n", max(0, start - 80), start + 1)
    if nl != -1:
        start = nl + 1
    seg = text[start:start + max_chars + 200]
    prefix = "…" if start > 0 else ""
    return fit_text_bytes(prefix + seg, budget_bytes)


def _delete_doc_records(conn: sqlite3.Connection, doc_key: str):
    """删除指定文档在 SQLite chunks、FTS5 和 ChromaDB 中的所有旧块。"""
    rows = conn.execute("SELECT rid FROM chunks WHERE doc_key=?", (doc_key,)).fetchall()
    rids = [r["rid"] for r in rows]
    for s in range(0, len(rids), 500):
        sub = rids[s:s + 500]
        placeholders = ",".join("?" * len(sub))
        conn.execute(f"DELETE FROM chunks_fts WHERE rowid IN ({placeholders})", sub)
    conn.execute("DELETE FROM chunks WHERE doc_key=?", (doc_key,))
    with _CHROMA_LOCK:
        col = get_collection()
        try:
            col.delete(where={"doc_key": doc_key})
        except Exception as e:
            logger.warning("Chroma 删除旧块告警 doc_key=%s: %s", doc_key, e)


def _build_source_url(rel_path: str, default_url: str, url_template: str, extra: dict | None = None) -> str:
    if url_template:
        info = {"rel": rel_path, "stem": Path(rel_path).stem, "name": Path(rel_path).name}
        if extra:
            info.update(extra)
        try:
            # URL 中的中文/空格做安全转义
            from urllib.parse import quote
            safe_info = {k: quote(str(v), safe="/@.") for k, v in info.items()}
            return url_template.format(**safe_info)
        except Exception:
            return url_template
    return default_url


def sync_directory(
    source_id: str,
    base_dir: str | Path,
    category: str,
    default_source_url: str = "",
    license_name: str = "",
    origin: str = "local",
    include_code: bool = False,
    url_template: str = "",
    url_extra: dict | None = None,
    g_root_dir: str | Path | None = None,
    prune: bool = True,
    rel_prefix_filter=None,
    progress_cb=None,
) -> dict:
    """扫描本地目录并与索引同步（增量：内容 SHA-256 未变的文件直接跳过，零重复嵌入）。

    注意：base_dir 必须是本地可快速读取的目录（通常为本地镜像路径），
    绝不在同步盘离线时以云端目录为依据删除索引。
    """
    if category not in cfg.CATEGORIES:
        raise ValueError(f"未知分类: {category}，可选: {list(cfg.CATEGORIES)}")
    init_db()
    t0 = time.time()
    base = Path(base_dir)
    result = {
        "source_id": source_id, "category": category, "added": 0, "updated": 0,
        "unchanged": 0, "empty": 0, "removed": 0, "errors": 0, "error_details": [],
        "chunks_total": 0, "elapsed_s": 0.0,
    }
    if not base.exists() or not base.is_dir():
        result["errors"] += 1
        result["error_details"].append(f"目录不存在: {base}")
        result["elapsed_s"] = round(time.time() - t0, 2)
        return result

    embedder = get_embedder()
    seen_doc_keys = set()

    # 外层扫描与嵌入阶段不加全局锁，确保后台建库时前台 search 仍可正常查询（SQLite WAL 读写分离）
    with contextlib.nullcontext():
        candidates = list(kp.iter_candidate_files(base, include_code=include_code, rel_prefix_filter=rel_prefix_filter))
        for p, rel in candidates:
            doc_key = kp.make_doc_key(source_id, rel)
            seen_doc_keys.add(doc_key)
            try:
                st = p.stat()
                sha = kp.file_sha256(p)
            except OSError as e:
                result["errors"] += 1
                result["error_details"].append(f"{rel}: 读取失败 {e}")
                continue

            conn = get_conn()
            try:
                old = conn.execute("SELECT indexed_sha256, chunk_count FROM files WHERE doc_key=?", (doc_key,)).fetchone()
                if old and old["indexed_sha256"] == sha:
                    result["unchanged"] += 1
                    continue
            finally:
                conn.close()

            is_new = old is None
            try:
                chunks, warning = kp.parse_and_chunk(p, rel, include_code=include_code)
                # 过滤过短碎片
                chunks = [c for c in chunks if len(c["text"].strip()) >= 20]
                embed_texts = [(f"{c['heading']}\n" if c["heading"] else "") + c["text"] for c in chunks]
                vectors = embedder.embed(embed_texts, is_query=False, batch_size=16) if embed_texts else []

                g_path_str = ""
                if g_root_dir:
                    g_path_str = str(Path(g_root_dir) / rel)
                furl = _build_source_url(rel, default_source_url, url_template, url_extra)

                conn = get_conn()
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    _delete_doc_records(conn, doc_key)
                    title = p.stem
                    # 支持来源目录附带 _kb_titles.json（相对路径 -> 真实标题，如论文英文原题）
                    title_map = getattr(sync_directory, "_title_cache", {}).get(str(base))
                    if title_map is None:
                        tj = base / "_kb_titles.json"
                        try:
                            title_map = json.loads(tj.read_text(encoding="utf-8")) if tj.is_file() else {}
                        except Exception:
                            title_map = {}
                        if not hasattr(sync_directory, "_title_cache"):
                            sync_directory._title_cache = {}
                        sync_directory._title_cache[str(base)] = title_map
                    title = title_map.get(rel, title)
                    conn.execute(
                        """INSERT OR REPLACE INTO files
                           (doc_key, source_id, rel_path, local_path, g_path, category, title, source_url, license, origin,
                            mtime, size, indexed_sha256, chunk_count, indexed_at, status, warning)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (doc_key, source_id, rel, str(p.resolve()), g_path_str, category, title, furl, license_name, origin,
                         st.st_mtime, st.st_size, sha, len(chunks), time.time(), "ok" if chunks else "empty", warning or ""),
                    )

                    ch_ids, ch_embs, ch_docs, ch_metas = [], [], [], []
                    for idx, (c, vec) in enumerate(zip(chunks, vectors)):
                        cid = f"{doc_key}_{idx}"
                        cur = conn.execute(
                            "INSERT INTO chunks(chunk_id, doc_key, source_id, category, chunk_idx, heading, locator, text) VALUES(?,?,?,?,?,?,?,?)",
                            (cid, doc_key, source_id, category, idx, c["heading"], c["locator"], c["text"]),
                        )
                        rid = cur.lastrowid
                        fts_text = " ".join(kp.tokenize_for_fts(c["text"]))
                        heading_fts = " ".join(kp.tokenize_for_fts(c["heading"]))
                        conn.execute("INSERT INTO chunks_fts(rowid, fts_text, heading_fts) VALUES(?,?,?)", (rid, fts_text, heading_fts))
                        ch_ids.append(cid)
                        ch_embs.append(vec)
                        ch_docs.append(c["text"])
                        ch_metas.append({
                            "doc_key": doc_key, "chunk_idx": int(idx),
                            "category": category, "source_id": source_id,
                        })

                    if ch_ids:
                        with _CHROMA_LOCK:
                            col = get_collection()
                            for s in range(0, len(ch_ids), 128):
                                col.upsert(
                                    ids=ch_ids[s:s + 128],
                                    embeddings=ch_embs[s:s + 128],
                                    documents=ch_docs[s:s + 128],
                                    metadatas=ch_metas[s:s + 128],
                                )
                    conn.commit()
                except Exception:
                    conn.rollback()
                    raise
                finally:
                    conn.close()

                if chunks:
                    if is_new:
                        result["added"] += 1
                    else:
                        result["updated"] += 1
                    result["chunks_total"] += len(chunks)
                else:
                    result["empty"] += 1
                if progress_cb:
                    progress_cb(source_id, rel, len(chunks), result)
                done_cnt = result["added"] + result["updated"]
                if done_cnt % 10 == 0:
                    logger.info("索引进度 [%s] 已完成 %d 个文件（累计块 +%d，当前 %s）", source_id, done_cnt, result["chunks_total"], rel)
            except Exception as e:
                result["errors"] += 1
                result["error_details"].append(f"{rel}: {e}")
                logger.exception("索引文件失败 %s", p)
                # 出错时不删除旧的有效索引（保护已有可用数据）

        # 清理已消失文件（仅在本地目录存在且 prune=True 时执行）
        if prune:
            conn = get_conn()
            try:
                rows = conn.execute("SELECT doc_key, rel_path FROM files WHERE source_id=?", (source_id,)).fetchall()
                stale = [r["doc_key"] for r in rows if r["doc_key"] not in seen_doc_keys]
                if stale:
                    conn.execute("BEGIN")
                    for dk in stale:
                        _delete_doc_records(conn, dk)
                    for dk in stale:
                        conn.execute("DELETE FROM files WHERE doc_key=?", (dk,))
                    conn.commit()
                    result["removed"] = len(stale)
            except Exception:
                conn.rollback()
                logger.exception("清理失效文件失败 source_id=%s", source_id)
            finally:
                conn.close()

    result["elapsed_s"] = round(time.time() - t0, 2)
    return result


def _cos_sim_query_for_ids(chunk_ids: list[str], query_vec: list[float]) -> dict[str, float]:
    """为 BM25 命中但不在向量 TopN 里的候选补算余弦相似度（用于统一相关性门槛）。"""
    if not chunk_ids:
        return {}
    out = {}
    import numpy as np
    qv = np.asarray(query_vec, dtype=np.float32)
    with _CHROMA_LOCK:
        col = get_collection()
        res = col.get(ids=chunk_ids[:40], include=["embeddings"])
    ids = res.get("ids") or []
    embs = res.get("embeddings")
    if embs is None:
        return out
    for cid, emb in zip(ids, embs):
        arr = np.asarray(emb, dtype=np.float32)
        denom = float(np.linalg.norm(arr) * np.linalg.norm(qv))
        if denom > 0:
            out[cid] = float(np.dot(arr, qv) / denom)
    return out


def search_index(query: str, category: str = "", top_k: int = 6, mode: str = "hybrid") -> dict:
    """混合检索（向量 + BM25，RRF 融合），返回候选与统计信息供上层格式化。"""
    query = (query or "").strip()
    if not query:
        raise ValueError("查询内容不能为空")
    top_k = max(1, min(int(top_k or 6), 12))
    mode = (mode or "hybrid").lower()
    if mode not in ("hybrid", "vector", "keyword"):
        mode = "hybrid"
    if category and category not in cfg.CATEGORIES:
        raise ValueError(f"未知分类 {category}，可用分类: {list(cfg.CATEGORIES)}，或留空跨全部检索")

    n_cand = max(top_k * 6, 36)
    n_cand = min(n_cand, 80)
    where_filter = {"category": category} if category else None

    vec_ranks: dict[str, int] = {}
    vec_sims: dict[str, float] = {}
    bm_ranks: dict[str, int] = {}
    bm_scores: dict[str, float] = {}

    qv = None
    if mode in ("hybrid", "vector"):
        qv = get_embedder().embed([query], is_query=True, batch_size=1)[0]
        with _CHROMA_LOCK:
            col = get_collection()
            qres = col.query(
                query_embeddings=[qv],
                n_results=n_cand,
                where=where_filter,
                include=["distances"],
            )
        ids_list = qres.get("ids") or [[]]
        dists_list = qres.get("distances") or [[]]
        for rank, (cid, dist) in enumerate(zip(ids_list[0], dists_list[0]), 1):
            vec_ranks[cid] = rank
            vec_sims[cid] = 1.0 - float(dist)  # cosine 空间下 cos_sim = 1 - distance

    if mode in ("hybrid", "keyword"):
        fts_q = kp.build_fts_query(query)
        if fts_q:
            conn = get_conn()
            try:
                if category:
                    rows = conn.execute(
                        """SELECT c.chunk_id AS cid, bm25(chunks_fts, 1.0, 2.5) AS bm
                           FROM chunks_fts JOIN chunks c ON c.rid = chunks_fts.rowid
                           WHERE chunks_fts MATCH ? AND c.category = ?
                           ORDER BY bm ASC LIMIT ?""",
                        (fts_q, category, n_cand),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """SELECT c.chunk_id AS cid, bm25(chunks_fts, 1.0, 2.5) AS bm
                           FROM chunks_fts JOIN chunks c ON c.rid = chunks_fts.rowid
                           WHERE chunks_fts MATCH ?
                           ORDER BY bm ASC LIMIT ?""",
                        (fts_q, n_cand),
                    ).fetchall()
                for rank, r in enumerate(rows, 1):
                    bm_ranks[r["cid"]] = rank
                    bm_scores[r["cid"]] = float(r["bm"])
            finally:
                conn.close()

    # RRF 融合（k=60 标准常数）
    all_cids = set(vec_ranks) | set(bm_ranks)
    rrf: dict[str, float] = {}
    for cid in all_cids:
        s = 0.0
        if cid in vec_ranks:
            s += 1.0 / (60.0 + vec_ranks[cid])
        if cid in bm_ranks:
            # 关键词精确命中略加权（解决参数名/文件名/报错串精确查找需求）
            s += 1.15 / (60.0 + bm_ranks[cid])
        rrf[cid] = s

    # 补齐 BM25 候选的余弦相似度，便于做统一相关性过滤
    need_sim = [cid for cid in bm_ranks if cid not in vec_sims]
    if qv is not None and need_sim:
        vec_sims.update(_cos_sim_query_for_ids(need_sim, qv))

    ordered = sorted(all_cids, key=lambda c: rrf.get(c, 0.0), reverse=True)

    # 从 SQLite 批量取候选详情（查询次数最少）
    meta_map = {}
    if ordered:
        conn = get_conn()
        try:
            sub = ordered[:top_k * 4]
            for s in range(0, len(sub), 200):
                batch = sub[s:s + 200]
                ph = ",".join("?" * len(batch))
                rows = conn.execute(
                    f"""SELECT c.chunk_id, c.doc_key, c.category, c.chunk_idx, c.heading, c.locator, c.text,
                               f.rel_path, f.local_path, f.g_path, f.title, f.source_url, f.license, f.origin
                        FROM chunks c JOIN files f ON f.doc_key = c.doc_key
                        WHERE c.chunk_id IN ({ph})""",
                    batch,
                ).fetchall()
                for r in rows:
                    meta_map[r["chunk_id"]] = dict(r)
        finally:
            conn.close()

    # 相关性门槛与相邻重复块抑制
    # 说明：阈值基于本机 Qwen3-Embedding-0.6B 实测分布校准（向量余弦相似度 + BM25 双通道判定）
    min_cos_semantic = 0.36   # 纯向量语义相关的最低余弦相似度（无关主题实测多低于 0.30）
    min_cos_lexical = 0.24    # 有 BM25 关键词命中兜底时允许的最低余弦相似度（解决专有名词/新术语语义分略低）

    chosen = []
    stats_debug = {
        "vec_candidates": len(vec_ranks), "bm25_candidates": len(bm_ranks),
        "best_vec_sim": round(max(vec_sims.values()), 4) if vec_sims else None,
        "top_bm25": round(min(bm_scores.values()), 3) if bm_scores else None,
    }

    for cid in ordered:
        if cid not in meta_map:
            continue
        sim = vec_sims.get(cid, 0.0)
        in_bm = cid in bm_ranks
        if mode == "vector":
            relevant = sim >= min_cos_semantic
        elif mode == "keyword":
            relevant = in_bm and (sim >= min_cos_lexical or bm_scores[cid] < -3.0)
        else:
            relevant = (sim >= min_cos_semantic) or (in_bm and sim >= min_cos_lexical)
        if not relevant:
            continue

        m = meta_map[cid]
        # 相邻重复块抑制：同一文件且块号相邻（重叠内容多），只保留分数更高的一块
        duplicate = False
        for prev in chosen:
            if prev["doc_key"] == m["doc_key"] and abs(prev["chunk_idx"] - m["chunk_idx"]) <= 1:
                duplicate = True
                break
        if duplicate:
            continue

        chosen.append({
            **m,
            "cos_sim": round(sim, 4),
            "bm25": round(bm_scores[cid], 3) if cid in bm_scores else None,
            "vec_rank": vec_ranks.get(cid),
            "bm_rank": bm_ranks.get(cid),
            "rrf": round(rrf.get(cid, 0.0), 5),
        })
        if len(chosen) >= top_k:
            break

    return {"query": query, "mode": mode, "category": category, "hits": chosen, "debug": stats_debug}


def get_context_blocks(
    chunk_id: str = "",
    doc_key: str = "",
    chunk_idx: int = -1,
    before: int = 1,
    after: int = 2,
) -> dict:
    """按块号回读相邻上下文。只查已入库的文档块（不直接读任意磁盘路径），保证安全与速度。

    优先保证中心块及近邻块完整不截断；若超出单次输出预算则减少较远邻居而非截断中心块。
    """
    init_db()
    conn = get_conn()
    try:
        target = None
        if chunk_id:
            r = conn.execute("SELECT * FROM chunks WHERE chunk_id=?", (chunk_id.strip(),)).fetchone()
            if r:
                target = dict(r)
        if target is None and doc_key:
            dk = doc_key.strip()
            rows = conn.execute(
                "SELECT chunk_id, doc_key FROM chunks WHERE doc_key=? ORDER BY chunk_idx LIMIT 1", (dk,)
            ).fetchone()
            if rows is None:
                # 支持传 doc_key 前缀（方便模型简写）
                rows = conn.execute(
                    "SELECT chunk_id, doc_key FROM chunks WHERE doc_key LIKE ? ORDER BY chunk_idx LIMIT 1", (dk + "%",)
                ).fetchone()
            if rows is not None:
                if chunk_idx < 0:
                    chunk_idx = 0
                r = conn.execute(
                    "SELECT * FROM chunks WHERE doc_key=? AND chunk_idx=?",
                    (rows["doc_key"], chunk_idx),
                ).fetchone()
                if r:
                    target = dict(r)
        if target is None:
            return {"found": False, "message": "未找到对应的已入库块。请确认 chunk_id 来自最近一次 search 结果，或检查 doc_key 与 chunk_idx。"}

        dk = target["doc_key"]
        lo = max(0, target["chunk_idx"] - max(0, min(int(before), 6)))
        hi = target["chunk_idx"] + max(0, min(int(after), 8))
        rows = conn.execute(
            "SELECT * FROM chunks WHERE doc_key=? AND chunk_idx BETWEEN ? AND ? ORDER BY chunk_idx ASC",
            (dk, lo, hi),
        ).fetchall()
        frow = conn.execute(
            "SELECT local_path, g_path, title, source_url, license, rel_path FROM files WHERE doc_key=?",
            (dk,),
        ).fetchone()
        finfo = dict(frow) if frow else {}

        # 中心向外选择完整块（优先近邻，再考虑较远的）
        by_idx = {r["chunk_idx"]: dict(r) for r in rows}
        chosen_idxs = [target["chunk_idx"]]
        neighbors = []
        for d in range(1, max(before, after) + 2):
            if d <= before:
                neighbors.append(target["chunk_idx"] - d)
            if d <= after:
                neighbors.append(target["chunk_idx"] + d)

        def block_bytes(idx: int) -> int:
            r = by_idx[idx]
            return len((f"--- 块 {idx + 1} | {r['locator']} | 标题路径: {r['heading']}\n{r['text']}\n").encode("utf-8"))

        budget = cfg.MCP_MAX_OUTPUT_BYTES - 900
        used = block_bytes(target["chunk_idx"])
        for idx in neighbors:
            if idx not in by_idx:
                continue
            b = block_bytes(idx)
            if used + b <= budget:
                chosen_idxs.append(idx)
                used += b

        chosen_set = set(chosen_idxs)
        ordered_blocks = [by_idx[i] for i in sorted(chosen_set) if i in by_idx]
        max_idx = max(by_idx.keys()) if by_idx else target["chunk_idx"]
        min_idx = min(by_idx.keys()) if by_idx else target["chunk_idx"]
        return {
            "found": True,
            "doc_key": dk,
            "info": finfo,
            "blocks": ordered_blocks,
            "selected_range": [ordered_blocks[0]["chunk_idx"], ordered_blocks[-1]["chunk_idx"]] if ordered_blocks else [0, 0],
            "window_range": [lo, hi],
            "document_chunk_range": [min_idx, max_idx],
        }
    finally:
        conn.close()


def get_stats() -> dict:
    init_db()
    conn = get_conn()
    try:
        cats = {}
        for row in conn.execute(
            "SELECT category, COUNT(*) AS files, COALESCE(SUM(chunk_count),0) AS chunks, COALESCE(SUM(size),0) AS bytes FROM files GROUP BY category"
        ).fetchall():
            cats[row["category"]] = {"files": row["files"], "chunks": row["chunks"], "bytes": row["bytes"]}
        sources = {}
        for row in conn.execute(
            "SELECT source_id, category, origin, COUNT(*) AS files, COALESCE(SUM(chunk_count),0) AS chunks FROM files GROUP BY source_id ORDER BY category, source_id"
        ).fetchall():
            sources[row["source_id"]] = {
                "category": row["category"], "origin": row["origin"],
                "files": row["files"], "chunks": row["chunks"],
            }
        total_files = conn.execute("SELECT COUNT(*) AS n FROM files").fetchone()["n"]
        total_chunks = conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()["n"]
        warnings_cnt = conn.execute("SELECT COUNT(*) AS n FROM files WHERE warning != ''").fetchone()["n"]
    finally:
        conn.close()

    db_bytes = cfg.DB_PATH.stat().st_size if cfg.DB_PATH.exists() else 0
    vec_bytes = 0
    if cfg.VECTOR_DIR.exists():
        for r, _, fs in os.walk(cfg.VECTOR_DIR):
            for fn in fs:
                try:
                    vec_bytes += (Path(r) / fn).stat().st_size
                except OSError:
                    pass
    return {
        "total_files": total_files,
        "total_chunks": total_chunks,
        "categories": cats,
        "sources": sources,
        "warnings_files": warnings_cnt,
        "sqlite_mb": round(db_bytes / 1024 / 1024, 2),
        "chroma_mb": round(vec_bytes / 1024 / 1024, 2),
        "g_online": cfg.g_drive_online(),
        "last_refresh": get_meta("last_local_refresh"),
    }
