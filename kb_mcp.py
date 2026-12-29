# -*- coding: utf-8 -*-
"""本地知识库 MCP 服务（stdio 模式，供 Pi 1.11.0 全局调用）。

工具列表（Pi 中显示为 mcp__knowledge_base__<工具名>）：
- search         混合检索（向量 + BM25），返回带出处的原文片段
- context        按 chunk_id / doc_key 回读相邻块完整原文
- categories     查看知识库分类、规模、更新状态与使用提示
- refresh_local  手动触发本地增量扫描更新

红线：
- stdout 只承载 MCP JSON-RPC 帧，所有日志只写 <KB_HOME>\\logs\\kb_server.log。
- 后台自动更新只处理：已配置的本地来源增量扫描 + 已批准网上来源的每周更新。
- 未经用户确认的新网上来源绝不下载（只记录到 <KB_HOME>\\suggested_sources.md）。
"""
import sys
import threading
import time
import traceback
from pathlib import Path

_APP_DIR = str(Path(__file__).resolve().parent)
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

import kb_config as cfg
cfg.ensure_env()

import logging

_LOG_HANDLER = logging.FileHandler(cfg.LOGS_DIR / "kb_server.log", encoding="utf-8")
_LOG_HANDLER.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
logging.basicConfig(level=logging.INFO, handlers=[_LOG_HANDLER])
logger = logging.getLogger("kb.mcp")

import kb_core as core
import kb_collect as coll
from mcp.server.mcpserver import MCPServer

_INSTRUCTIONS = (
    "分类技术/个人知识库（用户口头称“云端知识库”或“AI-Knowledge 知识库”均指本服务；原件归档在 <原件根目录>（云端同步），"
    "索引与检索在本地完成）。当问题涉及本库覆盖的主题（Pi/llama.cpp/MCP/Qwen/LLM/RAG/Agent、C++/Python/算法、"
    "Git/PowerShell、ROS2/具身智能与相关论文、personal 个人资料）的具体参数、规范、公式或论文细节，且不确定或需要出处时，"
    "主动调用 search 检索（不必等用户点名“查知识库”）；用户提到“知识库/云端知识库/资料里/文档里”时必查。"
    "纯闲聊、翻译改写、纯写改代码、当前工作区文件读写、实时新闻天气股价不要调用。"
    "命中片段不完整时用 context 回读相邻块；回答引用知识库内容时附上原始链接或文件路径与页码/章节。"
    "若 search 明确返回未检索到相关内容，如实说明知识库未收录，再用自身知识回答并说明区别，绝不编造知识库出处。"
)

server = MCPServer(
    name="knowledge_base",
    title="本地知识库 (Knowledge Base)",
    description="本地分类混合检索知识库（向量+关键词，带文件路径、页码/章节和原始链接）",
    instructions=_INSTRUCTIONS,
    version="1.0.0",
    log_level="ERROR",
)

_REFRESH_LOCK = threading.Lock()  # 非阻塞占用标志，避免多个刷新任务并发跑


def _fmt_kb(n: int) -> str:
    return f"{n / 1024 / 1024:.2f} MB" if n >= 1024 * 1024 else f"{n / 1024:.1f} KB"


@server.tool(
    name="search",
    description=(
        "在分类知识库（用户也称“云端知识库”“AI-Knowledge 知识库”；原件云同步在 <原件根目录>，检索在本地完成）"
        "做向量语义+BM25 关键词混合检索，返回带页码/章节、文件路径、原始 URL 和 chunk_id 的真实原文片段。\n"
        "【何时主动调用（不必等用户点名查知识库）】\n"
        "1. 涉及已收录主题的具体事实/参数/命令行开关/配置规范/公式/论文方法或实验数据，且你不完全确定或需要给真实出处时："
        "先 search 再答，不凭记忆编造参数。覆盖主题：Pi/llama.cpp/MCP/Qwen/LLM/RAG/Agent/深度学习与AI论文(ai-llm)、C++/Python/算法(programming)、"
        "Git/PowerShell(software-engineering)、ROS2/VLA/具身智能(robotics)、用户个人资料(personal)。\n"
        "2. 用户提到“知识库”“云端知识库”“AI-Knowledge”“资料里/文档里/论文里”“我存的资料”，或问“收录过某内容吗”时：必查。\n"
        "3. 涉及用户个人笔记/个人规划等可能放在 personal 的内容：先 category='personal' 查，未命中再跨库查一次。\n"
        "【何时不要调用】纯闲聊、翻译、润色、算术、不涉及规范核实的纯代码写改、当前工作区文件读写（用 read/grep 或 work_find）、实时新闻/天气/股价。\n"
        "【参数】query 填自然语言问题或英文术语/命令/参数名（中英文均可）；category 拿不准就留空跨全部检索（可选 ai-llm/programming/software-engineering/robotics/personal）；"
        "top_k 默认 6（1~12）；mode 默认 hybrid，精确查参数/报错用 keyword，宽泛概念用 vector。首次未命中换英文术语重试 1 次即可；片段不全用 context(chunk_id=...) 展开。"
    ),
    structured_output=False,
)
def search(query: str, category: str = "", top_k: int = 6, mode: str = "hybrid") -> str:
    try:
        res = core.search_index(query, category=category or "", top_k=top_k, mode=mode or "hybrid")
    except ValueError as e:
        return f"参数有误：{e}"

    hits = res["hits"]
    scope = f"{category}（{cfg.CATEGORIES[category]}）" if category else "全部分类"
    if not hits:
        return (
            f"未在知识库检索到达到相关性门槛的内容。\n查询：{query}\n范围：{scope} | 模式：{res['mode']}\n"
            "建议：1) 换用英文术语、命令名或参数名再搜一次（mode 可改 keyword 精确查参数/报错）；"
            "2) 若指定了 category，可留空跨全部重试；3) 确认未收录时请如实告知用户知识库暂无此资料，不要编造出处。"
        )

    lines = [
        f"知识库命中 {len(hits)} 条（查询：{query}｜范围：{scope}｜模式：{res['mode']}）。",
        "引用时请标注对应出处；如需更完整上下文，调用 context(chunk_id=...) 传入对应 id。",
        "",
    ]
    used_bytes = sum(len((ln + "\n").encode("utf-8")) for ln in lines)
    budget_total = cfg.MCP_MAX_OUTPUT_BYTES - 300

    for i, h in enumerate(hits, 1):
        crumb = h["heading"] if h["heading"] and h["heading"] != h["title"] else ""
        pos_line = f"定位: {h['locator']}" + (f"｜章节: {crumb}" if crumb else "")
        path_line = f"文件: {h['g_path'] or h['local_path']}"
        url_line = f"原始链接: {h['source_url']}" if h["source_url"] else "原始链接: （本地来源，无网络链接）"
        score_bits = [f"向量余弦={h['cos_sim']:.3f}"]
        if h["bm_rank"]:
            score_bits.append(f"关键词排名#{h['bm_rank']}")
        meta_block = (
            f"[{i}] chunk_id={h['chunk_id']}｜分类={h['category']}｜《{h['title']}》\n"
            f"{pos_line}\n{path_line}\n{url_line}\n相关度: {'，'.join(score_bits)}\n内容: "
        )
        header_bytes = len(meta_block.encode("utf-8")) + 4  # 空行余量
        remaining = budget_total - used_bytes - header_bytes
        if remaining < 450:
            left = len(hits) - i + 1
            lines.append(f"（另有 {left} 条命中未展开以控制在单次长度上限内；可缩小 category 或减小 top_k 后重试。）")
            break
        # 每条片段按剩余预算与块均分预算双重限制
        snippet_budget = min(2300, max(500, remaining))
        snippet = core._extract_focus_snippet(h["text"], query, snippet_budget)
        item_text = meta_block + snippet + "\n\n"
        b = len(item_text.encode("utf-8"))
        if used_bytes + b > budget_total:
            # 进一步压缩本条正文确保放得下
            snippet = core.fit_text_bytes(snippet, max(300, snippet_budget - (used_bytes + b - budget_total) - 20))
            item_text = meta_block + snippet + "\n\n"
            b = len(item_text.encode("utf-8"))
        if used_bytes + b > budget_total:
            break
        lines.append(item_text)
        used_bytes += b

    return "".join(lines).rstrip()


@server.tool(
    name="context",
    description=(
        "回读知识库中已入库文档的相邻完整块原文。适用时机：仅在 search 命中后片段被截断、上下文不完整，或用户追问某条检索结果的完整段落时使用；"
        "尚未做 search 或手头没有 chunk_id/doc_key 时不要盲调（先去 search）。"
        "优先传 search 结果里的 chunk_id；也可传 doc_key + chunk_idx（chunk_idx 从 0 开始）翻页浏览同一文档。"
        "before/after 控制前后各取多少块（默认 before=1, after=2）。返回按原文顺序排列的完整块，附云端原件路径与原始链接。"
    ),
    structured_output=False,
)
def context(chunk_id: str = "", doc_key: str = "", chunk_idx: int = -1, before: int = 1, after: int = 2) -> str:
    if not chunk_id and not doc_key:
        return "请至少提供 chunk_id 或 doc_key（来自 search 结果）。"
    try:
        res = core.get_context_blocks(
            chunk_id=chunk_id or "", doc_key=doc_key or "", chunk_idx=int(chunk_idx),
            before=int(before), after=int(after),
        )
    except ValueError:
        return "参数类型有误：before / after / chunk_idx 需为整数。"
    if not res["found"]:
        return res["message"]

    info = res["info"]
    lo, hi = res["selected_range"]
    dmin, dmax = res["document_chunk_range"]
    lines = [
        f"《{info.get('title', '')}》 上下文回读（本次返回块号区间: {lo}..{hi}；同窗口相邻块序号跨度: {dmin}..{dmax}）",
    ]
    if info.get("g_path"):
        lines.append(f"云端原件: {info['g_path']}")
    if info.get("local_path") and info.get("local_path") != info.get("g_path"):
        lines.append(f"备用路径: {info['local_path']}")
    lines += [
        f"原始链接: {info.get('source_url') or '（本地来源）'}",
        "",
    ]
    for b in res["blocks"]:
        crumb = b["heading"] if b["heading"] else ""
        lines.append(f"--- 块 {b['chunk_idx']}（chunk_id={b['chunk_id']}）｜{b['locator']}" + (f"｜{crumb}" if crumb else "") + " ---")
        lines.append(b["text"])
        lines.append("")
    out = "\n".join(lines).rstrip()
    return core.fit_text_bytes(out, cfg.MCP_MAX_OUTPUT_BYTES)


@server.tool(
    name="categories",
    description=(
        "查看知识库的分类体系、各分类已收录文件数与文本块数、索引体积、云端原件同步状态与自动更新情况。"
        "适用时机：不确定某个主题是否已收录进知识库、准备限定 category 检索前想确认覆盖范围，或用户问“知识库里有什么/收录了多少/云端资料同步了吗”时调用。"
    ),
    structured_output=False,
)
def categories() -> str:
    st = core.get_stats()
    lines = [
        "本地分类知识库概览（向量库 ChromaDB + FTS5 关键词索引，混合检索）：",
        f"总规模：{st['total_files']} 个文件 / {st['total_chunks']} 个索引块｜向量库 {_fmt_kb(int(st['chroma_mb']*1024*1024))}｜SQLite 索引 {_fmt_kb(int(st['sqlite_mb']*1024*1024))}",
        "",
        "分类列表（search 时把分类 id 填入 category 即可限定范围）：",
    ]
    for cid, desc in cfg.CATEGORIES.items():
        c = st["categories"].get(cid)
        if c:
            lines.append(f"- {cid}：{desc}｜已收录 {c['files']} 文件 / {c['chunks']} 块 / 原件 {_fmt_kb(c['bytes'])}")
        else:
            lines.append(f"- {cid}：{desc}｜暂未收录文件")
    lines += [
        "",
        f"云端原始资料目录状态：{'在线可用（原件仅存于云端；本地只存索引与向量库）' if st['g_online'] else '当前离线（同步盘未运行；云端原件暂不可直接读取，本地已建索引与检索不受影响）'}",
        f"个人资料放入位置：<原件根目录>\\personal\\（放入后调用 refresh_local 即可增量入库）",
    ]
    last_ref = st.get("last_refresh")
    if last_ref:
        lines.append(f"最近一次本地增量扫描：{last_ref.get('time_str', '未知')}，新增 {last_ref.get('added', 0)}、更新 {last_ref.get('updated', 0)}、跳过未变 {last_ref.get('unchanged', 0)}、错误 {last_ref.get('errors', 0)}")
    lines.append(f"后台自动更新线程状态：{'运行中' if _REFRESH_LOCK.locked() else '空闲'}（随 Pi 启动自动做本地增量扫描，已批准网上来源每 7 天检查一次更新）")
    return "\n".join(lines)


@server.tool(
    name="refresh_local",
    description=(
        "手动触发本地增量扫描入库（按 SHA-256 只处理新增/修改文件，不下载网上新资料）。"
        "适用时机：仅当用户刚往 <原件根目录>\\personal 放入了新文件或改动了本地资料并要求“更新进知识库/刷新知识库”时调用。"
        "日常只是查资料时不要调用，直接调用 search 检索现有索引即可。"
    ),
    structured_output=False,
)
def refresh_local(category: str = "") -> str:
    if category and category not in cfg.CATEGORIES:
        return f"未知分类 {category}。可选: {', '.join(cfg.CATEGORIES)} 或留空。"
    if not _REFRESH_LOCK.acquire(blocking=False):
        return "后台自动更新正在进行中。已有索引可正常调用 search 检索，请稍后再调用 refresh_local 查看结果。"
    try:
        summary = coll.run_local_refresh(only_category=category or "", trigger="manual")
        lines = [
            f"本地增量刷新完成（耗时 {summary['elapsed_s']} 秒）：新增 {summary['added']}、更新 {summary['updated']}、"
            f"未变化跳过 {summary['unchanged']}、移除失效 {summary['removed']}、错误 {summary['errors']}。"
        ]
        for s in summary["sources"]:
            if s.get("added") or s.get("updated") or s.get("removed") or s.get("errors"):
                lines.append(f"- {s['source_id']} ({s['category']}): +{s['added']} ~{s['updated']} -{s['removed']} 错{s['errors']} (块+{s.get('chunks_total', 0)})")
        if summary.get("notes"):
            lines.extend(f"备注：{n}" for n in summary["notes"][:5])
        return "\n".join(lines)
    except Exception as e:
        logger.error("手动刷新失败: %s\n%s", e, traceback.format_exc())
        return f"本地刷新出现异常：{e}（已有索引仍可用于检索，详细错误见 <KB_HOME>\\logs\\kb_server.log）"
    finally:
        _REFRESH_LOCK.release()


def _auto_refresh_worker():
    """随 Pi 启动的后台自动更新（模式 A）：延迟 10 秒执行，不阻塞 MCP 握手与首轮对话。"""
    time.sleep(10)
    # 1) 本地来源增量扫描（轻量 SHA-256 对比，未变化不启动嵌入模型）
    if _REFRESH_LOCK.acquire(blocking=False):
        try:
            summary = coll.run_local_refresh(trigger="pi_startup_auto")
            logger.info("Pi 启动自动本地增量刷新完成: added=%s updated=%s unchanged=%s errors=%s elapsed=%ss",
                        summary["added"], summary["updated"], summary["unchanged"],
                        summary["errors"], summary["elapsed_s"])
        except Exception as e:
            logger.error("启动本地自动刷新失败: %s\n%s", e, traceback.format_exc())
        finally:
            _REFRESH_LOCK.release()

    # 2) 已批准网上来源每周更新检查（只检查 manifest 中 approved_download=True 的来源；新来源绝不下载）
    try:
        last_ok = core.get_meta("last_online_check_ok_ts", 0) or 0
        last_try = core.get_meta("last_online_check_try_ts", 0) or 0
        now = time.time()
        due_regular = (now - float(last_ok)) >= cfg.ONLINE_CHECK_INTERVAL_SECONDS
        due_retry = (now - float(last_try)) >= 24 * 3600
        if due_regular and due_retry:
            core.set_meta("last_online_check_try_ts", now)
            if _REFRESH_LOCK.acquire(blocking=False):
                try:
                    res = coll.check_and_update_online(trigger="pi_startup_weekly")
                    core.set_meta("last_online_check_ok_ts", time.time())
                    logger.info("每周网上来源检查完成: %s", res.get("summary"))
                finally:
                    _REFRESH_LOCK.release()
    except Exception as e:
        logger.error("启动网上来源每周检查失败（不影响本地知识库使用）: %s\n%s", e, traceback.format_exc())


def main():
    init_ok = True
    try:
        core.init_db()
    except Exception as e:
        logger.error("初始化数据库失败: %s", e)
        init_ok = False
    # 守护线程：主进程退出时自动随解释器终止，不阻碍 Pi 关闭 stdio MCP
    t = threading.Thread(target=_auto_refresh_worker, name="kb-auto-refresh", daemon=True)
    t.start()
    logger.info("knowledge_base MCP 服务启动 (stdio), init_db=%s", init_ok)
    try:
        server.run("stdio")
    finally:
        # 尝试优雅关闭嵌入子进程（若尚未拉起则不做任何初始化开销）
        try:
            if core._embedder is not None:
                core._embedder.close()
        except Exception:
            pass
        logger.info("knowledge_base MCP 服务退出")


if __name__ == "__main__":
    main()
