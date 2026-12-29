# -*- coding: utf-8 -*-
"""知识库全局配置：运行目录、缓存、日志与向量库位置全部由环境变量决定。

本文件不写死任何机器路径。所有机器相关位置都可以用环境变量覆盖：
KB_HOME、KB_CLOUD_ROOT、KB_EMBED_MODEL、KB_LLAMA_SERVER、KB_OFFLINE_OCR_SCRIPT、KB_HTTP_PROXY。
未设置时一律落在用户主目录下，便于在不同机器上开箱运行。
"""
import os
import sys
from pathlib import Path

# 运行根目录（索引、缓存、日志、向量库都放在这里）
KB_HOME = Path(os.environ.get("KB_HOME", Path.home() / "kb-runtime")).resolve()


def _env_path(name: str) -> Path:
    """读取路径型环境变量；未设置时返回一个必然不存在的占位路径，便于报错时定位。"""
    value = os.environ.get(name, "").strip()
    return Path(value) if value else KB_HOME / f"__unset_{name}__"


APP_DIR = KB_HOME / "app"
CONFIG_DIR = KB_HOME / "config"
VECTOR_DIR = KB_HOME / "vector_db"
SOURCES_DIR = KB_HOME / "sources"       # 临时/兼容目录（原件只存云端根目录，此处仅作离线兜底与下载暂存，入库上云后即清理）
STAGING_DIR = KB_HOME / "staging"       # 下载暂存（校验完整后原子替换到 SOURCES_DIR）
TEMP_DIR = KB_HOME / "temp"
LOGS_DIR = KB_HOME / "logs"
CACHE_DIR = KB_HOME / "cache"
HF_CACHE_DIR = KB_HOME / "hf_cache"

DB_PATH = KB_HOME / "kb_meta.sqlite3"
MANIFEST_PATH = CONFIG_DIR / "kb_sources.json"
UPDATE_STATE_PATH = CONFIG_DIR / "update_state.json"
SUGGESTED_SOURCES_PATH = KB_HOME / "suggested_sources.md"

# 云端原件根目录（保存分类后的原始资料副本；可用 KB_CLOUD_ROOT 指向任意同步盘或本地目录）
# 变量名与 g_drive_online() 沿用历史命名，语义是「原件根目录」而非特定网盘
G_DRIVE_ROOT = Path(os.environ.get("KB_CLOUD_ROOT", Path.home() / "AI-Knowledge")).resolve()

# 本地嵌入模型与 llama-server 引擎（只读引用，绝不复制进原件根目录；需用环境变量指定）
EMBED_MODEL_PATH = _env_path("KB_EMBED_MODEL")
LLAMA_SERVER_EXE = _env_path("KB_LLAMA_SERVER")
EMBED_DIM = 1024
EMBED_CTX = 4096
# Qwen3-Embedding 官方指令格式：仅查询端加 Instruct 前缀，文档端不加
QUERY_PREFIX = "Instruct: Given a search query, retrieve relevant passages that answer the query\nQuery: "

# 纯内存离线 OCR 模块（只读按路径加载，不修改原文件；模型 .onnx 也不进原件根目录；需用环境变量指定）
OFFLINE_OCR_SCRIPT = _env_path("KB_OFFLINE_OCR_SCRIPT")
MAX_OCR_PAGES_PER_PDF = 30

# 联网代理（访问外网走 KB_HTTP_PROXY 指定的代理；访问 127.0.0.1 必须绕过代理）。留空表示直连。
HTTP_PROXY = os.environ.get("KB_HTTP_PROXY", "").strip()
ARXIV_API_NS = "http://www.w3.org/2005/Atom"
ARXIV_NS = "http://arxiv.org/schemas/atom"

# 原始资料总量硬上限（字节）：50 GB（用户在扩容选择中确认由 5 GB 提升至 50 GB）
RAW_SIZE_LIMIT_BYTES = 50 * 1024 * 1024 * 1024
# 大批量离线建库允许 GPU 嵌入的参数与显存闸门（前台日常 search 仍默认 gpu_layers=0 纯 CPU）
EMBED_GPU_LAYERS = 99
EMBED_GPU_MIN_FREE_MIB = 2500  # nvidia-smi 可用显存 >= 2500 MiB 才启用/保持 GPU 嵌入，不足自动切回纯 CPU
# 已收录网上来源自动检查更新间隔（秒）：每周
ONLINE_CHECK_INTERVAL_SECONDS = 7 * 24 * 3600

# 单次 MCP 工具文本输出字节上限（Pi 会在 20KB 处截断中间，控制在 ~9.2KB 安全线内）
MCP_MAX_OUTPUT_BYTES = 9200

# 分类体系
CATEGORIES = {
    "ai-llm": "AI/大模型/Agent/RAG/MCP/本地推理部署与AI论文",
    "programming": "编程语言与算法（C++、Python 等）",
    "software-engineering": "软件工程与开发工具（Git、PowerShell、版本控制）",
    "robotics": "机器人与具身智能（ROS2、VLA/机器人论文）",
    "personal": "用户个人资料（放入 AI-Knowledge\\personal 或通过指定路径添加）",
}

# 默认允许索引的文档扩展名（.code 扩展名仅在来源显式开启 include_code 时启用）
DOC_EXTS = {
    ".md", ".markdown", ".mdx", ".txt", ".rst", ".adoc", ".asc",
    ".html", ".htm", ".pdf", ".docx", ".pptx", ".xlsx", ".epub", ".ipynb",
}
CODE_EXTS = {".cpp", ".cc", ".cxx", ".hpp", ".h", ".py"}

# 敏感文件名过滤（只扫文件名特征，避免把密钥/令牌类文件写进向量库）
SENSITIVE_NAME_RE_KEYWORDS = (
    "apikey", "api_key", "secret", "credential", "password", "passwd",
    "id_rsa", "id_ed25519", "privatekey", "private_key", ".pem", ".p12", ".pfx", "密钥",
)

MAX_SINGLE_FILE_BYTES = 150 * 1024 * 1024  # 单文件超过 150MB 不自动解析（防止超大扫描件卡死）


def ensure_env():
    """初始化目录与进程环境变量，确保任何依赖（chromadb/onnxruntime/urllib）都只写运行根目录。"""
    for d in (APP_DIR, CONFIG_DIR, VECTOR_DIR, SOURCES_DIR, STAGING_DIR, TEMP_DIR, LOGS_DIR, CACHE_DIR, HF_CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(TEMP_DIR)
    os.environ["TMP"] = str(TEMP_DIR)
    os.environ["TMPDIR"] = str(TEMP_DIR)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)
    os.environ["XDG_CACHE_HOME"] = str(CACHE_DIR)
    os.environ["ANONYMIZED_TELEMETRY"] = "FALSE"
    os.environ["CHROMA_ANONYMIZED_TELEMETRY"] = "FALSE"
    os.environ["POSTHOG_DISABLED"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    # 不设置全局 HTTP_PROXY/HTTPS_PROXY，避免本地回环请求被代理拦截；外网请求在代码里显式指定代理


def g_drive_online() -> bool:
    """只读判断原件根目录当前是否可用（同步盘未挂载时直接返回 False，不误判文件被删除）。"""
    try:
        return G_DRIVE_ROOT.exists()
    except OSError:
        return False
