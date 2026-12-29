# -*- coding: utf-8 -*-
"""首批精品资料清单、网上收集（GitHub 精选目录 + arXiv 论文）、安全镜像到云端原件根目录与本地增量同步。

原则：
1. 网上新来源必须先经用户确认（manifest 中 approved_download=True）才会下载；未确认只列清单。
2. GitHub 不拉 .git 历史：用 commit SHA + git/trees 精确预算目标文件，优先拉 codeload tar.gz 单连接压缩包在内存中只提取目标文本/代码
   （避免三千多个 raw 单文件请求触发代理 Backend.max_conn 503 限流；非目标图片/其他目录绝不落盘），个别未命中项回退逐文件兜底。
3. 同名/受管目录保护：写入原件根目录 <category>\<id> 时，仅在该目录带 .kb_managed_source
   标记时才覆盖/清理其中的受管文件，绝不动用户自己放进来的其他文件。
4. 原始资料总量硬上限（cfg.RAW_SIZE_LIMIT_BYTES，当前为 50 GB）；嵌入模型/ONNX/权重永不写入原件根目录。
"""
import concurrent.futures
import io
import json
import logging
import os
import random
import re
import shutil
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import kb_config as cfg
import kb_core as core
import kb_parse as kp

logger = logging.getLogger("kb.collect")

HTTP_PROXY = cfg.HTTP_PROXY
MANAGED_MARKER = ".kb_managed_source"

# arXiv 论文清单（标题已用 arXiv 官方 API 核对；arxiv_id 不带版本号）
ARXIV_AI_LLM = [
    ("1706.03762", "Attention Is All You Need"),
    ("1810.04805", "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"),
    ("2005.14165", "Language Models are Few-Shot Learners (GPT-3)"),
    ("2309.16609", "Qwen Technical Report"),
    ("2407.10671", "Qwen2 Technical Report"),
    ("2412.15115", "Qwen2.5 Technical Report"),
    ("2505.09388", "Qwen3 Technical Report"),
    ("2407.21783", "The Llama 3 Herd of Models"),
    ("2312.00752", "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"),
    ("2005.11401", "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (RAG)"),
    ("2312.10997", "Retrieval-Augmented Generation for Large Language Models: A Survey"),
    ("2310.11511", "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection"),
    ("2210.03629", "ReAct: Synergizing Reasoning and Acting in Language Models"),
    ("2201.11903", "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models"),
    ("2308.11432", "A Survey on Large Language Model based Autonomous Agents"),
    ("2106.09685", "LoRA: Low-Rank Adaptation of Large Language Models"),
    ("2305.14314", "QLoRA: Efficient Finetuning of Quantized LLMs"),
    ("2402.03300", "DeepSeekMath: Pushing the Limits of Mathematical Reasoning (GRPO)"),
    ("2501.12948", "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning"),
    ("2211.10438", "SmoothQuant: Accurate and Efficient Post-Training Quantization for LLMs"),
    ("2306.00978", "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration"),
    ("2211.17192", "Fast Inference from Transformers via Speculative Decoding"),
    ("2205.14135", "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"),
    ("2307.08691", "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning"),
]

ARXIV_ROBOTICS = [
    ("2303.03378", "PaLM-E: An Embodied Multimodal Language Model"),
    ("2306.11706", "RoboCat: A Self-Improving Generalist Agent for Robotic Manipulation"),
    ("2406.09246", "OpenVLA: An Open-Source Vision-Language-Action Model"),
]


def default_sources() -> list[dict]:
    """首批候选来源完整清单（含已核实的许可、分支、体积估算与分类）。"""
    s = [
        {
            "id": "pi-local-docs", "name": "Pi Coding Agent 官方文档（本机安装版，版本完全对齐）",
            "type": "local_pi_docs", "category": "ai-llm",
            "origin_dir": os.environ.get("KB_PI_DOCS_DIR", ""),
            "package_json": os.environ.get("KB_PI_PACKAGE_JSON", ""),
            "license": "MIT", "origin": "local",
            "source_url": "https://github.com/earendil-works/pi",
            "approx_mb": 2.93, "priority": 1, "approved_download": True,
            "note": "本机已有官方文档（含 mcp/skills/configuration/llama-cpp），无需联网下载；需用环境变量 KB_PI_DOCS_DIR / KB_PI_PACKAGE_JSON 指定本机安装位置，未设置时该来源自动跳过。",
        },
        {
            "id": "llama-cpp-docs", "name": "llama.cpp 官方文档 docs/（Qwen4 推理/量化/MoE/CUDA/嵌入参数）",
            "type": "github_tree", "category": "ai-llm",
            "repo": "ggml-org/llama.cpp", "branch": "master", "profile": "llama_cpp",
            "license": "MIT", "license_url": "https://github.com/ggml-org/llama.cpp/blob/master/LICENSE",
            "source_url": "https://github.com/ggml-org/llama.cpp/tree/master/docs",
            "approx_mb": 0.62, "priority": 1, "approved_download": False, "include_code": False, "max_mb": 20,
            "note": "只拉 docs/ 文本（约 56 个 md，0.62MB），不拉全库 git 历史（约 566MB）和模型/二进制。",
        },
        {
            "id": "mcp-spec", "name": "Model Context Protocol 官方规范与文档（MCP 开发必读）",
            "type": "github_tree", "category": "ai-llm",
            "repo": "modelcontextprotocol/modelcontextprotocol", "branch": "main", "profile": "mcp_spec",
            "license": "规范新部分 Apache-2.0；非规范文档 CC-BY-4.0（MIT→Apache-2.0 过渡期，以仓库 LICENSE 为准）",
            "license_url": "https://github.com/modelcontextprotocol/modelcontextprotocol/blob/main/LICENSE",
            "source_url": "https://modelcontextprotocol.io/",
            "approx_mb": 7.55, "priority": 1, "approved_download": False, "include_code": False, "max_mb": 30,
            "note": "docs/ 与 specification/ 下的 md（369 个文件约 7.55MB），已核实 LICENSE 原文。",
        },
        {
            "id": "qwen3-docs", "name": "Qwen3 官方仓库 README 与文档",
            "type": "github_tree", "category": "ai-llm",
            "repo": "QwenLM/Qwen3", "branch": "main", "profile": "qwen3",
            "license": "官方公开仓库文档（模型权重 Apache-2.0；仓库未单列独立文档 LICENSE，个人本地检索使用）",
            "source_url": "https://github.com/QwenLM/Qwen3",
            "approx_mb": 0.26, "priority": 2, "approved_download": False, "include_code": False, "max_mb": 10,
            "note": "根 README 与 docs/ 文本（约 31 个文件 0.26MB）。",
        },
        {
            "id": "qwen3-embedding-readme", "name": "Qwen3-Embedding 官方模型卡 README（嵌入检索参数/指令用法）",
            "type": "github_tree", "category": "ai-llm",
            "repo": "QwenLM/Qwen3-Embedding", "branch": "main", "profile": "qwen3_embedding",
            "license": "官方公开仓库文档（模型权重 Apache-2.0；仓库未单列独立 LICENSE，个人本地检索使用）",
            "source_url": "https://github.com/QwenLM/Qwen3-Embedding",
            "approx_mb": 0.04, "priority": 2, "approved_download": False, "include_code": False, "max_mb": 5,
            "note": "只拉根目录 README.md 等少量 md（0.04MB），不拉模型权重。",
        },
        {
            "id": "genai-beginners", "name": "微软《Generative AI for Beginners》核心 21 课（英文原版 + 简体中文 zh-CN）",
            "type": "github_tree", "category": "ai-llm",
            "repo": "microsoft/generative-ai-for-beginners", "branch": "main", "profile": "genai_beginners",
            "license": "MIT", "license_url": "https://github.com/microsoft/generative-ai-for-beginners/blob/main/LICENSE",
            "source_url": "https://github.com/microsoft/generative-ai-for-beginners",
            "approx_mb": 1.5, "priority": 2, "approved_download": False, "include_code": False, "max_mb": 25,
            "note": "只取编号课节目的 .md（英文原课 + translations/zh-CN/ 中文翻译，排除 .agents/skills 模板）；绝不整包下载该仓库（含大量图片媒体）。中文目录已实测确认为根目录 translations/zh-CN/。",
        },
        {
            "id": "ai-agents-beginners", "name": "微软《AI Agents for Beginners》课程（英文 + 简体中文 zh-CN）",
            "type": "github_tree", "category": "ai-llm",
            "repo": "microsoft/ai-agents-for-beginners", "branch": "main", "profile": "ai_agents_beginners",
            "license": "MIT", "license_url": "https://github.com/microsoft/ai-agents-for-beginners/blob/main/LICENSE",
            "source_url": "https://github.com/microsoft/ai-agents-for-beginners",
            "approx_mb": 0.9, "priority": 2, "approved_download": False, "include_code": False, "max_mb": 25,
            "note": "编号课节目录 .md 英文与 zh-CN 翻译（已排除 .agents/skills 模板文件）。",
        },
        {
            "id": "d2l-zh", "name": "《动手学深度学习》中文版核心章节（不含附录与图片）",
            "type": "github_tree", "category": "ai-llm",
            "repo": "d2l-ai/d2l-zh", "branch": "master", "profile": "d2l_zh",
            "license": "正文 CC BY-NC-SA 4.0（代码 Apache-2.0；GitHub 仓库级标注 Apache-2.0，个人非商业学习检索使用）",
            "license_url": "https://github.com/d2l-ai/d2l-zh",
            "source_url": "https://zh.d2l.ai/",
            "approx_mb": 2.63, "priority": 2, "approved_download": False, "include_code": False, "max_mb": 20,
            "note": "chapter_* 核心章节 .md/.rst（剔除 chapter_appendix 附录，不下载图片），约 178 个文件 2.63MB。",
        },
        {
            "id": "arxiv-ai-llm", "name": "arXiv 经典论文 24 篇（Transformer/LLM 报告/RAG/Agent/LoRA/量化/FlashAttention/推理加速）",
            "type": "arxiv_pack", "category": "ai-llm",
            "papers": [{"id": i, "title": t} for i, t in ARXIV_AI_LLM],
            "license": "arXiv 开放获取论文（具体许可逐篇从 arXiv 官方 API 的 license 字段提取记录；仅限个人本地学习检索，不再分发）",
            "source_url": "https://arxiv.org/",
            "approx_mb": 120, "priority": 2, "approved_download": False, "include_code": False, "max_mb": 800,
            "note": "27 篇中的 24 篇 LLM 方向（另外 3 篇具身智能归入 robotics）。PDF 归档原样保存，按页码提取文字，页码与原件一一对应；下载间隔 3 秒遵守 arXiv 礼貌限速。",
        },
        {
            "id": "cpp-core-guidelines", "name": "C++ Core Guidelines（C++ 核心指南英文权威版）",
            "type": "github_tree", "category": "programming",
            "repo": "isocpp/CppCoreGuidelines", "branch": "master", "profile": "cpp_core_guidelines",
            "license": "Standard C++ Foundation 自定义许可（允许个人或内部业务使用、复制与修改；以仓库 LICENSE 原文为准）",
            "license_url": "https://github.com/isocpp/CppCoreGuidelines/blob/master/LICENSE",
            "source_url": "https://github.com/isocpp/CppCoreGuidelines",
            "approx_mb": 0.83, "priority": 2, "approved_download": False, "include_code": False, "max_mb": 10,
            "note": "7 个 md 文件（主体 CppCoreGuidelines.md），约 0.83MB。已核实非 MIT 而是 C++ 基金会自定义许可。",
        },
        {
            "id": "cpython-doc", "name": "Python 官方文档 Doc/（语言参考、标准库、教程、扩展与 C API；剔除 whatsnew 更新日志）",
            "type": "github_tree", "category": "programming",
            "repo": "python/cpython", "branch": "main", "profile": "cpython_doc",
            "license": "PSF License", "license_url": "https://github.com/python/cpython/blob/main/LICENSE",
            "source_url": "https://docs.python.org/3/",
            "approx_mb": 10.0, "priority": 2, "approved_download": False, "include_code": False, "max_mb": 25,
            "note": "Doc/ 下 .rst/.txt，排除 Doc/whatsnew/ 版本更新流水账以降低检索噪声（全 Doc 约 13MB，剔除后约 9~10MB）。",
        },
        {
            "id": "thealgorithms-cpp", "name": "TheAlgorithms/C-Plus-Plus 算法库（DIRECTORY 索引 + 非测试 C++ 算法实现源码）",
            "type": "github_tree", "category": "programming",
            "repo": "TheAlgorithms/C-Plus-Plus", "branch": "master", "profile": "thealgorithms_cpp",
            "license": "MIT", "license_url": "https://github.com/TheAlgorithms/C-Plus-Plus/blob/master/LICENSE",
            "source_url": "https://github.com/TheAlgorithms/C-Plus-Plus",
            "approx_mb": 1.9, "priority": 3, "approved_download": False, "include_code": True, "max_mb": 15,
            "note": "适合 C++ 初学者阅读的小算法实现：非测试 .cpp/.h/.hpp 约 369 个共 1.82MB（源码已开启小块入库）+ 索引 md。",
        },
        {
            "id": "git-docs", "name": "Git 官方命令与内部原理文档 Documentation/（剔除 RelNotes 发版流水）",
            "type": "github_tree", "category": "software-engineering",
            "repo": "git/git", "branch": "master", "profile": "git_docs",
            "license": "GPL-2.0（仓库 COPYING 明确 GPL v2）", "license_url": "https://github.com/git/git/blob/master/COPYING",
            "source_url": "https://git-scm.com/doc",
            "approx_mb": 4.2, "priority": 2, "approved_download": False, "include_code": False, "max_mb": 20,
            "note": "Documentation/ 下 .txt（排除 RelNotes/ 版本更新说明与 howto 零散条目），约 4MB。COPYING 已核实为 GPL v2。",
        },
        {
            "id": "progit2-zh", "name": "《Pro Git》第 2 版中文版完整书稿（Asciidoc 源码）",
            "type": "github_tree", "category": "software-engineering",
            "repo": "progit/progit2-zh", "branch": "master", "profile": "progit2_zh",
            "license": "CC BY-NC-SA 3.0（非商业个人学习检索使用）", "license_url": "https://github.com/progit/progit2-zh/blob/master/LICENSE.asc",
            "source_url": "https://github.com/progit/progit2-zh",
            "approx_mb": 0.81, "priority": 2, "approved_download": False, "include_code": False, "max_mb": 10,
            "note": "book/ 下 .asc 书稿源文件（96 个约 0.81MB），只收中文版避免中英重复。LICENSE.asc 原文已核实 CC BY-NC-SA 3.0。",
        },
        {
            "id": "powershell-docs", "name": "Microsoft PowerShell 官方概念与参考文档（PowerShell 7 日常排错与脚本）",
            "type": "github_tree", "category": "software-engineering",
            "repo": "MicrosoftDocs/PowerShell-Docs", "branch": "main", "profile": "powershell_docs",
            "license": "CC BY 4.0（LICENSE.md 原文已核实 Attribution 4.0 International）",
            "license_url": "https://github.com/MicrosoftDocs/PowerShell-Docs/blob/main/LICENSE.md",
            "source_url": "https://learn.microsoft.com/powershell/",
            "approx_mb": 4.16, "priority": 3, "approved_download": False, "include_code": False, "max_mb": 20,
            "note": "reference/docs-conceptual/ 下 md（638 文件约 4.16MB）+ Core About 主题（若存在）。",
        },
        {
            "id": "ros2-docs", "name": "ROS 2 官方文档（rolling 分支 source/，节点/话题/服务/Action/生命周期/TF2）",
            "type": "github_tree", "category": "robotics",
            "repo": "ros2/ros2_documentation", "branch": "rolling", "profile": "ros2_docs",
            "license": "CC-BY-4.0", "license_url": "https://github.com/ros2/ros2_documentation/blob/rolling/LICENSE",
            "source_url": "https://docs.ros.org/en/rolling/",
            "approx_mb": 4.95, "priority": 2, "approved_download": False, "include_code": False, "max_mb": 20,
            "note": "source/ 下 .rst 文档（333 文件约 4.95MB），默认分支实测为 rolling（非 main）。",
        },
        {
            "id": "arxiv-robotics", "name": "具身智能经典论文 3 篇（PaLM-E / RoboCat / OpenVLA）",
            "type": "arxiv_pack", "category": "robotics",
            "papers": [{"id": i, "title": t} for i, t in ARXIV_ROBOTICS],
            "license": "arXiv 开放获取论文（逐篇记录 arXiv 官方 API license 字段；仅限个人本地学习检索）",
            "source_url": "https://arxiv.org/",
            "approx_mb": 45, "priority": 3, "approved_download": False, "include_code": False, "max_mb": 300,
            "note": "标题均经 arXiv API 核对（纠正了网传 2306.11706=RT-2 的错误对应，实为 RoboCat）。",
        },
    ]
    for item in s:
        item["slug"] = item["id"]
    return s


def source_local_dir(src: dict) -> Path:
    return cfg.SOURCES_DIR / src["category"] / src["id"]


def source_g_dir(src: dict) -> Path:
    return cfg.G_DRIVE_ROOT / src["category"] / src["id"]


def load_manifest() -> list[dict]:
    if not cfg.MANIFEST_PATH.is_file():
        data = default_sources()
        save_manifest(data)
        return data
    try:
        obj = json.loads(cfg.MANIFEST_PATH.read_text(encoding="utf-8"))
        return obj.get("sources", [])
    except Exception as e:
        logger.error("读取来源清单失败: %s", e)
        return []


def save_manifest(sources: list[dict]):
    cfg.MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = cfg.MANIFEST_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"version": 1, "updated_at": datetime.now().isoformat(), "sources": sources}, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, cfg.MANIFEST_PATH)


def profile_filter(profile: str, rel: str, include_code: bool = False, spec: dict | None = None) -> bool:
    """各 GitHub 来源的精确文件筛选规则（输入 rel 为正斜杠相对路径，已排除隐藏目录）。

    spec 为可选来源配置字典：当 profile == "custom" 时按声明式字段过滤（dirs/exts/root_files/exclude_substrings），
    注意代码扩展名（.py/.cpp 等）仍需来源 include_code=True 才会进入最终索引（与 iter_candidate_files 一致）。
    """
    low = rel.lower()
    ext = Path(rel).suffix.lower()
    # 根目录许可证/ COPYING 文件始终附带保留（不参与正文检索，因为无扩展名或 LICENSE.md 体积小）
    parts = rel.split("/")
    if len(parts) == 1 and (low.startswith("license") or low.startswith("copying") or low in {"notice", "notice.md"}):
        return True

    if profile == "custom" and isinstance(spec, dict):
        # 兼容两种调用约定：传入整个来源字典时过滤规则在嵌套 spec["spec"] 下；直接传过滤字典时规则就在顶层
        s_filter = spec["spec"] if isinstance(spec.get("spec"), dict) else spec
        for ex in (s_filter.get("exclude_substrings") or []):
            if ex.lower() in low:
                return False
        exts = {e.lower() if str(e).startswith(".") else "." + str(e).lower()
                for e in (s_filter.get("exts") or [".md"])}
        if ext not in exts:
            return False
        if ext in cfg.CODE_EXTS and not include_code:
            return False
        if "/" not in rel:
            return bool(s_filter.get("root_files", True))
        dirs = [str(d).rstrip("/") for d in (s_filter.get("dirs") or [])]
        if not dirs or "*" in dirs:
            return True
        return any(rel.startswith(d + "/") for d in dirs)

    if profile == "llama_cpp":
        return rel.startswith("docs/") and ext in {".md", ".txt"}
    if profile == "mcp_spec":
        return (rel.startswith("docs/") or rel.startswith("specification/") or rel.startswith("seps/")) and ext in {".md", ".mdx"}
    if profile == "qwen3":
        return ("/" not in rel and ext == ".md") or (rel.startswith("docs/") and ext in {".md", ".txt"})
    if profile == "qwen3_embedding":
        return "/" not in rel and ext == ".md"
    if profile == "genai_beginners":
        if ext != ".md":
            return False
        # 排除 .agents / skills 模板（隐藏组件已全局过滤，再显式排除 skills 模板目录）
        if "/skills/" in "/" + low + "/" and low.startswith("translations/"):
            return False
        if re.match(r"^\d{2}-[^/]+/", rel):
            return "/translations/" not in rel
        if rel.startswith("translations/zh-CN/"):
            sub = rel[len("translations/zh-CN/"):]
            return bool(re.match(r"^\d{2}-[^/]+/", sub))
        return False
    if profile == "ai_agents_beginners":
        if ext != ".md":
            return False
        if re.match(r"^\d{2}-[^/]+/", rel):
            return "/translations/" not in rel
        if rel.startswith("translations/zh-CN/"):
            sub = rel[len("translations/zh-CN/"):]
            return bool(re.match(r"^\d{2}-[^/]+/", sub))
        return False
    if profile == "d2l_zh":
        if ext not in {".md", ".rst"}:
            return False
        return (rel.startswith("chapter_") and not rel.startswith("chapter_appendix")) or rel == "README.md"
    if profile == "cpp_core_guidelines":
        return ext == ".md"
    if profile == "cpython_doc":
        return rel.startswith("Doc/") and not rel.startswith("Doc/whatsnew/") and ext in {".rst", ".txt"}
    if profile == "thealgorithms_cpp":
        if ext == ".md":
            return True
        if include_code and ext in {".cpp", ".h", ".hpp", ".cc"}:
            # 排除测试文件与测试目录，只留干净的算法实现
            stem_l = Path(rel).stem.lower()
            if "/test" in "/" + low or stem_l.endswith("_test") or stem_l.startswith("test_") or ".test." in low:
                return False
            return True
        return False
    if profile == "git_docs":
        return (rel.startswith("Documentation/") and not rel.startswith(("Documentation/RelNotes/", "Documentation/howto/"))
                and ext in {".txt", ".adoc", ".asc"}) or rel == "COPYING"
    if profile == "progit2_zh":
        return (rel.startswith("book/") and ext in {".asc", ".adoc"}) or low.startswith("license")
    if profile == "powershell_docs":
        if ext != ".md":
            return False
        if rel.startswith("reference/docs-conceptual/"):
            return True
        if rel.startswith("reference/Microsoft.PowerShell.Core/About/"):
            return True
        return low in {"readme.md", "license.md"}
    if profile == "ros2_docs":
        return rel.startswith("source/") and ext in {".rst", ".md", ".txt"}
    return False


# ---------------- 网络层（显式代理 + 超时 + 退避重试） ----------------

def _http_get_bytes(url: str, timeout: int = 40, max_bytes: int = 50 * 1024 * 1024, headers: dict | None = None) -> bytes:
    hdrs = {"User-Agent": "local-kb/1.0 (personal offline RAG indexing)"}
    if headers:
        hdrs.update(headers)
    proxy_handler = urllib.request.ProxyHandler({"http": HTTP_PROXY, "https": HTTP_PROXY})
    opener = urllib.request.build_opener(proxy_handler)

    last_err = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers=hdrs)
            with opener.open(req, timeout=timeout) as resp:
                chunks = []
                total = 0
                while True:
                    b = resp.read(256 * 1024)
                    if not b:
                        break
                    total += len(b)
                    if total > max_bytes:
                        raise ValueError(f"响应超过单文件上限 {max_bytes} 字节: {url}")
                    chunks.append(b)
                return b"".join(chunks)
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code == 404:
                raise
            # 429 或 5xx（含代理 503 Backend.max_conn）退避重试
            code = e.code
            if code not in (429, 500, 502, 503, 504):
                raise
        except Exception as e:
            last_err = e
            # 超过体积上限属于确定性的硬约束拒绝，重试只会反复浪费数百 MB 流量，立即抛出
            if "超过单文件上限" in str(e):
                raise
        wait_s = (2 ** attempt) * 2.0 + random.uniform(0.5, 1.5)
        logger.info("请求失败稍后重试 (%d/4) wait=%.1fs url=%s err=%s", attempt + 1, wait_s, url, last_err)
        time.sleep(wait_s)
    raise RuntimeError(f"请求多次失败: {url} -> {last_err}")


def _github_json(url: str):
    raw = _http_get_bytes(url, timeout=40, max_bytes=40 * 1024 * 1024,
                          headers={"Accept": "application/vnd.github+json"})
    return json.loads(raw.decode("utf-8"))


# 云端虚拟盘（如 DriveFS）上逐个 stat 数千个云端文件极慢（实测单次全量扫描约 84 秒）。
# 因此体积上限统计采用“定期全量基准（15 分钟 TTL）+ 本次新下载字节实时增量累加”：
# 既不放松 50GB 硬上限（新下载的每个字节都会立即计入，绝不会少算导致超限），又避免每下一个文件白等 84 秒。
_BYTES_SCAN_TTL_S = 900.0
_bytes_scan_cache = {"valid": False, "ts": 0.0, "base_bytes": 0}
_bytes_added_since_scan = 0
PAUSE_FLAG_FILE = cfg.CONFIG_DIR / "PAUSE_BUILD.flag"


def _scan_sources_bytes_uncached() -> int:
    """真实遍历云端受管目录与本地未镜像暂存，计算当前受管原件总字节数（慢，仅在 TTL 到期时调用）。"""
    total = 0
    counted_g_sources = set()
    if cfg.g_drive_online() and cfg.G_DRIVE_ROOT.exists():
        try:
            for cat_dir in cfg.G_DRIVE_ROOT.iterdir():
                if not cat_dir.is_dir() or cat_dir.name == "personal" or cat_dir.name.startswith("."):
                    continue
                for src_dir in cat_dir.iterdir():
                    if src_dir.is_dir() and (src_dir / MANAGED_MARKER).is_file():
                        counted_g_sources.add(src_dir.name)
                        for r, _, fs in os.walk(src_dir):
                            for fn in fs:
                                try:
                                    total += (Path(r) / fn).stat().st_size
                                except OSError:
                                    pass
        except OSError:
            pass
    base = cfg.SOURCES_DIR
    if base.exists():
        for r, _, fs in os.walk(base):
            try:
                rel_parts = Path(r).relative_to(base).parts
                sid = rel_parts[1] if len(rel_parts) >= 2 else (rel_parts[0] if rel_parts else "")
            except ValueError:
                sid = ""
            if sid and sid in counted_g_sources:
                continue  # 已在云端统计过该来源，跳过本地副本防重复计算
            for fn in fs:
                try:
                    total += (Path(r) / fn).stat().st_size
                except OSError:
                    pass
    return total


def _total_sources_bytes_on_disk() -> int:
    """返回受管原件估算总字节数：15 分钟内复用全量扫描基准 + 期间新增下载字节，超期才重新扫描云端。"""
    global _bytes_added_since_scan
    now = time.time()
    c = _bytes_scan_cache
    if (not c["valid"]) or (now - c["ts"] > _BYTES_SCAN_TTL_S):
        c["base_bytes"] = _scan_sources_bytes_uncached()
        c["ts"] = now
        c["valid"] = True
        _bytes_added_since_scan = 0
    return int(c["base_bytes"] + _bytes_added_since_scan)


def _record_new_source_bytes(n: int) -> None:
    """每新落盘一个原件文件，立即把字节数累加到体积上限计数器（防 TTL 窗口内少算）。"""
    global _bytes_added_since_scan
    _bytes_added_since_scan += int(n)


def _wait_if_pause_requested(progress_label: str = "") -> None:
    """若存在 PAUSE_BUILD.flag（游戏模式），在下载循环内挂起等待（不下载不占资源），删除标记后自动继续。"""
    if not PAUSE_FLAG_FILE.is_file():
        return
    logger.info("检测到游戏模式暂停标记 %s，暂停下载 %s", PAUSE_FLAG_FILE, progress_label)
    while PAUSE_FLAG_FILE.is_file():
        time.sleep(15)


# ----------------云端安全镜像（只写带受管标记的目录，绝不动其他文件） ----------------

def mirror_to_g(src: dict, local_dir: Path) -> tuple[bool, str]:
    """把本地来源原件镜像到原件根目录 <cat>\\<id>。

    安全约束：目标子目录若已存在且没有 .kb_managed_source 标记，拒绝写入（防止覆盖用户同名文件夹）。
    """
    if not cfg.g_drive_online():
        return False, "云端当前离线，原件暂存本地镜像；待云端恢复后自动同步到 AI-Knowledge"

    gdir = source_g_dir(src)
    try:
        if gdir.exists() and not (gdir / MANAGED_MARKER).is_file():
            return False, f"云端目标目录 {gdir} 已存在且非本系统创建（无受管标记），为避免覆盖未写入"
        gdir.mkdir(parents=True, exist_ok=True)
        (gdir / MANAGED_MARKER).write_text(f"managed by kb_collect\nsource_id={src['id']}\n", encoding="utf-8")

        # 收集本地要镜像的文件（排除隐藏文件与 json 辅助元数据可保留 _kb_titles.json）
        local_files = {}
        for r, _, fs in os.walk(local_dir):
            for fn in fs:
                p = Path(r) / fn
                if fn == MANAGED_MARKER:
                    continue
                rel = p.relative_to(local_dir).as_posix()
                if any(part.startswith(".") for part in rel.split("/")):
                    continue
                local_files[rel] = p

        # 空目录硬保护：本地一个文件都没有时绝不执行清理，防止误删云端已有原件
        if not local_files:
            return False, "本地目录为空（无文件），为保护云端已有原件拒绝执行全量镜像"

        # 只清理受管目录内已不在本地快照中的文件（不碰目录外任何文件）
        for r, _, fs in os.walk(gdir):
            for fn in fs:
                p = Path(r) / fn
                if fn == MANAGED_MARKER:
                    continue
                rel = p.relative_to(gdir).as_posix()
                if rel not in local_files and not any(part.startswith(".") for part in rel.split("/")):
                    try:
                        p.unlink()
                    except OSError as e:
                        logger.warning("清理云端旧镜像文件失败 %s: %s", p, e)

        copied = 0
        for rel, p in local_files.items():
            dst = gdir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            need = True
            if dst.exists():
                try:
                    need = (dst.stat().st_size != p.stat().st_size)
                except OSError:
                    need = True
            if need:
                shutil.copy2(str(p), str(dst))
                copied += 1
        return True, f"已镜像至 {gdir}（本次写入/更新 {copied} 个文件，共 {len(local_files)} 个）"
    except Exception as e:
        logger.exception("云端镜像失败 %s", src["id"])
        return False, f"云端镜像异常（本地原件与索引完好）: {e}"


def _g_source_has_files(src: dict) -> bool:
    """只读判断云端在线且该来源在云端的目录中存在实际资料文件。"""
    if not cfg.g_drive_online():
        return False
    gdir = source_g_dir(src)
    try:
        if not gdir.is_dir():
            return False
        for r, _, fs in os.walk(gdir):
            for fn in fs:
                if fn != MANAGED_MARKER and not fn.startswith("."):
                    return True
    except OSError:
        return False
    return False


def _cleanup_d_source_dir(src: dict) -> bool:
    """确认云端已有该来源原件后，删除本地 sources 下对应临时/镜像目录（多重路径保护，绝不碰云端）。"""
    if src.get("type") not in ("github_tree", "arxiv_pack", "url_pack", "local_pi_docs"):
        return False
    if not _g_source_has_files(src):
        return False
    local_dir = source_local_dir(src)
    try:
        expected_parent = (cfg.SOURCES_DIR / src["category"]).resolve()
        if local_dir.resolve().parent != expected_parent or not local_dir.exists():
            return False
        shutil.rmtree(str(local_dir), ignore_errors=True)
        logger.info("原件仅存云端策略：已清理本地原件副本目录 %s", local_dir)
        return not local_dir.exists()
    except Exception as e:
        logger.warning("清理本地原件目录失败（不影响索引）%s: %s", local_dir, e)
        return False


def _merge_to_g(src: dict, staging_dir: Path) -> tuple[bool, str]:
    """累加型资料包（arXiv / url_pack）合并写入云端：只新增/更新文件，绝不删除云端已有的其他文件。"""
    if not cfg.g_drive_online():
        return False, "云端当前离线，无法写入云端"
    gdir = source_g_dir(src)
    try:
        if gdir.exists() and not (gdir / MANAGED_MARKER).is_file():
            return False, f"云端目标目录 {gdir} 已存在且非本系统创建（无受管标记），拒绝写入"
        gdir.mkdir(parents=True, exist_ok=True)
        (gdir / MANAGED_MARKER).write_text(f"managed by kb_collect\nsource_id={src['id']}\n", encoding="utf-8")
        copied = 0
        for p in staging_dir.rglob("*"):
            if not p.is_file() or p.name == MANAGED_MARKER:
                continue
            rel = p.relative_to(staging_dir)
            if any(part.startswith(".") for part in rel.parts):
                continue
            dst = gdir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            need = True
            if dst.exists():
                try:
                    need = dst.stat().st_size != p.stat().st_size
                except OSError:
                    need = True
            if need:
                shutil.copy2(str(p), str(dst))
                copied += 1
        return True, f"已合并写入云端 {gdir}（本次新增/更新 {copied} 个文件）"
    except Exception as e:
        logger.exception("合并写入云端失败 %s", src["id"])
        return False, f"合并写入云端异常: {e}"


def _load_json_map(gdir: Path, name: str) -> dict:
    """读取云端来源目录已有的映射 JSON（不存在或损坏返回空字典，用于合并元数据防止覆盖历史条目）。"""
    p = gdir / name
    if p.is_file():
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {}


# ---------------- 下载实现 ----------------

def _swap_local_snapshot(staging_dir: Path, target_dir: Path):
    """原子替换本地快照：先把旧目录改名为 staging 下的临时目录，再移入新目录，成功后删除旧目录。"""
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    trash = cfg.STAGING_DIR / f"old_{target_dir.name}_{int(time.time()*1000)}"
    if target_dir.exists():
        os.replace(str(target_dir), str(trash))
    try:
        os.replace(str(staging_dir), str(target_dir))
    except Exception:
        # 回滚
        if trash.exists() and not target_dir.exists():
            os.replace(str(trash), str(target_dir))
        raise
    if trash.exists():
        shutil.rmtree(str(trash), ignore_errors=True)


def download_github_source(src: dict, force: bool = False, progress_cb=None, index_after: bool = True) -> dict:
    sid = src["id"]
    if not src.get("approved_download", False):
        return {"id": sid, "ok": False, "skipped": True, "reason": "未获用户确认下载（approved_download=False）"}

    repo, branch = src["repo"], src["branch"]
    if not force and src.get("pinned_commit_sha"):
        # 优先使用出清单阶段已从 GitHub 页面核实的 commit SHA，少打一次匿名 REST commits 接口
        sha = src["pinned_commit_sha"]
    else:
        commit = _github_json(f"https://api.github.com/repos/{repo}/commits/{urllib.parse.quote(branch)}")
        sha = commit["sha"]
    local_dir = source_local_dir(src)
    local_meta = local_dir / "_source_meta.json"
    g_meta = source_g_dir(src) / "_source_meta.json"
    meta_path = local_meta if local_meta.is_file() else g_meta

    if not force and meta_path.is_file():
        try:
            old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if old_meta.get("commit_sha") == sha and (old_meta.get("file_count", 0) > 0):
                # 线上 commit 未变：原件若已在云端，直接从云端核对索引，不在本地保留原件副本
                if _g_source_has_files(src):
                    _cleanup_d_source_dir(src)
                    sync_res = sync_one_source(src, prune=cfg.g_drive_online()) if index_after else {"deferred": True}
                    return {"id": sid, "ok": True, "changed": False, "commit_sha": sha, "sync": sync_res,
                            "g_mirror_ok": True, "g_mirror_msg": "原件已仅存于 云端（commit 未变零下载）",
                            "message": f"上游 commit 未变化 ({sha[:8]})，原件已在云端，跳过下载"}
                g_ok, g_msg = mirror_to_g(src, local_dir) if local_dir.exists() else (False, "本地无目录")
                sync_res = sync_one_source(src, prune=False) if index_after else {"deferred": True}
                if g_ok:
                    _cleanup_d_source_dir(src)
                return {"id": sid, "ok": True, "changed": False, "commit_sha": sha, "sync": sync_res,
                        "g_mirror_ok": g_ok, "g_mirror_msg": g_msg,
                        "message": f"上游 commit 未变化 ({sha[:8]})，跳过下载"}
        except Exception:
            pass

    tree = _github_json(f"https://api.github.com/repos/{repo}/git/trees/{sha}?recursive=1")
    blobs = []
    for item in tree.get("tree", []):
        if item.get("type") != "blob":
            continue
        rel = item["path"]
        parts = rel.split("/")
        # 全局跳过隐藏组件（.github, .git, .agents 等）与 node_modules
        if any(p.startswith(".") for p in parts[:-1]) or "node_modules" in parts[:-1]:
            # 保留根目录 LICENSE 文件（文件名本身不以 . 开头）
            if not (len(parts) == 1 and profile_filter(src["profile"], rel, src.get("include_code", False), spec=src)):
                continue
        if not profile_filter(src["profile"], rel, src.get("include_code", False), spec=src):
            continue
        size = int(item.get("size", 0) or 0)
        blobs.append((rel, size))

    max_src_bytes = int(src.get("max_mb", 30)) * 1024 * 1024
    total_blob_bytes = sum(b for _, b in blobs)
    if total_blob_bytes > max_src_bytes:
        raise ValueError(f"{sid} 筛选后体积 {total_blob_bytes/1048576:.1f}MB 超过该来源预算 {src.get('max_mb')}MB，已中止防失控")

    # 全局原始资料硬上限检查（当前 50 GB，读取 cfg.RAW_SIZE_LIMIT_BYTES 动态生效）
    existing_other = _total_sources_bytes_on_disk()
    old_dir_bytes = 0
    if local_dir.exists():
        for r, _, fs in os.walk(local_dir):
            for fn in fs:
                try:
                    old_dir_bytes += (Path(r) / fn).stat().st_size
                except OSError:
                    pass
    limit_gb = cfg.RAW_SIZE_LIMIT_BYTES // (1024 ** 3)
    if existing_other - old_dir_bytes + total_blob_bytes > cfg.RAW_SIZE_LIMIT_BYTES:
        raise ValueError(f"{sid} 下载将突破 {limit_gb}GB 原始资料总量上限，已拒绝执行")

    stg = cfg.STAGING_DIR / f"dl_{sid}_{int(time.time())}"
    if stg.exists():
        shutil.rmtree(str(stg), ignore_errors=True)
    stg.mkdir(parents=True, exist_ok=True)

    expected = {rel: size for rel, size in blobs}
    done = 0
    failed = []

    # 优先拉取 codeload 整仓 tar.gz（单仓库仅 1 次 HTTP 连接），在内存中只提取树 API 已核准的目标文件，图片/非目标目录绝不落盘
    tar_urls = [
        f"https://codeload.github.com/{repo}/tar.gz/{sha}",
        f"https://github.com/{repo}/archive/{sha}.tar.gz",
    ]
    tar_max_bytes = max(350 * 1024 * 1024, max_src_bytes * 12)
    tar_data = None
    t_dl = time.time()
    for tu in tar_urls:
        try:
            if progress_cb:
                progress_cb(f"{sid}: 正在拉取整仓压缩包（内存筛选目标文件，共需 {len(blobs)} 个）")
            tar_data = _http_get_bytes(tu, timeout=240, max_bytes=tar_max_bytes)
            break
        except Exception as e:
            logger.warning("%s 压缩包下载失败（尝试下一源）%s: %s", sid, tu, e)
    if progress_cb:
        if tar_data is not None:
            progress_cb(f"{sid}: 压缩包下载完成 {len(tar_data)/1048576:.1f}MB，耗时 {time.time()-t_dl:.1f}s，开始内存筛选提取")
        else:
            progress_cb(f"{sid}: 压缩包未获取成功，将全部走逐文件兜底")

    extracted_rels = set()
    if tar_data is not None:
        try:
            with tarfile.open(fileobj=io.BytesIO(tar_data), mode="r:gz") as tf:
                for m in tf:
                    if not m.isfile() or m.size < 0 or m.size > 64 * 1024 * 1024:
                        continue
                    parts = m.name.split("/")
                    # 剥离压缩包顶层目录 <repo>-<sha>/，并拒绝 .. 等越界路径（防路径穿越）
                    if len(parts) < 2 or any(p in ("", ".", "..") for p in parts[1:]):
                        continue
                    rel = "/".join(parts[1:])
                    if rel not in expected:
                        continue
                    fobj = tf.extractfile(m)
                    if fobj is None:
                        continue
                    dst = stg / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(fobj.read())
                    extracted_rels.add(rel)
                    done += 1
                    if progress_cb and done % 200 == 0:
                        progress_cb(f"{sid}: 已提取 {done}/{len(blobs)} 个目标文件")
        except Exception as e:
            logger.warning("%s 压缩包解析异常，清空暂存回退逐文件拉取: %s", sid, e)
            shutil.rmtree(str(stg), ignore_errors=True)
            stg.mkdir(parents=True, exist_ok=True)
            extracted_rels.clear()
            done = 0

    # 对压缩包未覆盖的目标（或压缩包失败时的全部目标）单线程温和兜底拉取
    remaining_blobs = [b for b in blobs if b[0] not in extracted_rels]
    if remaining_blobs:
        if progress_cb:
            progress_cb(f"{sid}: 开始单线程兜底补拉 {len(remaining_blobs)} 个剩余文件")
        for rel, size in remaining_blobs:
            qrel = urllib.parse.quote(rel, safe="/")
            urls = [
                f"https://raw.githubusercontent.com/{repo}/{sha}/{qrel}",
                f"https://github.com/{repo}/raw/{sha}/{qrel}",
            ]
            data = None
            last_e = None
            for u in urls:
                try:
                    data = _http_get_bytes(u, timeout=45, max_bytes=max(8 * 1024 * 1024, size + 1024 * 1024))
                    break
                except Exception as e:
                    last_e = e
            if data is None:
                failed.append(f"{rel}: {last_e}")
            else:
                dst = stg / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(data)
                done += 1
            if progress_cb and (done % 25 == 0 or done == len(blobs)):
                progress_cb(f"{sid}: 兜底累计完成 {done}/{len(blobs)} 文件")
            time.sleep(0.12)

    if len(failed) > max(2, int(len(blobs) * 0.03)):
        shutil.rmtree(str(stg), ignore_errors=True)
        raise RuntimeError(f"{sid} 下载失败文件过多（{len(failed)}/{len(blobs)}），保留旧快照未替换。示例: {failed[:3]}")

    raw_bytes = sum((p.stat().st_size for p in stg.rglob("*") if p.is_file()), 0)
    meta = {
        "source_id": sid, "repo": repo, "branch": branch, "commit_sha": sha,
        "source_url": src.get("source_url", f"https://github.com/{repo}"),
        "license": src.get("license", ""), "downloaded_at": datetime.now().isoformat(),
        "file_count": done, "raw_bytes": raw_bytes, "failed_count": len(failed),
    }
    (stg / "_source_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # 原件只存云端：完整快照从本地暂存目录直接镜像到云端，再从云端建索引并清理本地暂存
    g_ok, g_msg = mirror_to_g(src, stg)
    if g_ok and _g_source_has_files(src):
        shutil.rmtree(str(stg), ignore_errors=True)
        _cleanup_d_source_dir(src)
        sync_res = sync_one_source(src, prune=True) if index_after else {"deferred": True}
    else:
        # 云端离线或镜像失败兜底：保留本地临时快照并 prune=False，待云端恢复后自动上云并清理
        _swap_local_snapshot(stg, local_dir)
        sync_res = sync_one_source(src, prune=False) if index_after else {"deferred": True}
    return {
        "id": sid, "ok": True, "changed": True, "commit_sha": sha,
        "files": done, "raw_mb": round(raw_bytes / 1048576, 2),
        "g_mirror_ok": g_ok, "g_mirror_msg": g_msg, "sync": sync_res,
        "failed_sample": failed[:5],
    }


def _fetch_arxiv_licenses(paper_ids: list[str]) -> dict[str, str]:
    """调用 arXiv 官方 Atom API 一次性获取各篇真实 license URL（失败返回空字典由上层回退标注）。"""
    q = ",".join(paper_ids)
    url = f"https://export.arxiv.org/api/query?id_list={urllib.parse.quote(q)}&max_results={len(paper_ids)}"
    out = {}
    try:
        raw = _http_get_bytes(url, timeout=45, max_bytes=5 * 1024 * 1024)
        root = ET.fromstring(raw)
        ns_a = "http://www.w3.org/2005/Atom"
        ns_arxiv = "http://arxiv.org/schemas/atom"
        for entry in root.findall(f"{{{ns_a}}}entry"):
            id_el = entry.find(f"{{{ns_a}}}id")
            lic_el = entry.find(f"{{{ns_arxiv}}}license")
            if id_el is not None and lic_el is not None:
                raw_id = id_el.text.rstrip("/").split("/")[-1]
                base_id = re.sub(r"v\d+$", "", raw_id)
                out[base_id] = lic_el.text.strip()
    except Exception as e:
        logger.warning("获取 arXiv license 元数据失败（回退通用说明）: %s", e)
    return out


def download_arxiv_pack(src: dict, force: bool = False, progress_cb=None, index_after: bool = True) -> dict:
    sid = src["id"]
    if not src.get("approved_download", False):
        return {"id": sid, "ok": False, "skipped": True, "reason": "未获用户确认下载（approved_download=False）"}

    gdir = source_g_dir(src)
    use_g = cfg.g_drive_online()
    # 原件只存云端：在线时把新下载的缺失篇目放到本地临时目录，再合并写入云端；离线时才暂用本地目录兜底
    work_dir = (cfg.STAGING_DIR / f"arxiv_ingest_{sid}_{int(time.time())}") if use_g else source_local_dir(src)
    work_dir.mkdir(parents=True, exist_ok=True)
    papers = src["papers"]
    lic_map = _fetch_arxiv_licenses([p["id"] for p in papers])

    ok_count, skip_count, failed = 0, 0, []
    total_raw = 0
    for p in papers:
        _wait_if_pause_requested(sid)
        aid = p["id"]
        # 已存在于云端（在线）或本地工作目录的有效 PDF 不重复下载
        g_pdf = (gdir / f"{aid}.pdf") if use_g else None
        w_pdf = work_dir / f"{aid}.pdf"
        skip_bytes = 0
        if not force:
            for cand in ((g_pdf, w_pdf) if g_pdf else (w_pdf,)):
                if cand.is_file() and cand.stat().st_size > 20 * 1024:
                    with open(cand, "rb") as f:
                        if f.read(4) == b"%PDF":
                            skip_bytes = cand.stat().st_size
                            break
        if skip_bytes:
            skip_count += 1
            total_raw += skip_bytes
            continue
        # 检查全局原始资料总量硬上限（当前 50 GB，按云端受管原件 +本地未镜像暂存动态统计）
        limit_gb = cfg.RAW_SIZE_LIMIT_BYTES // (1024 ** 3)
        if _total_sources_bytes_on_disk() > cfg.RAW_SIZE_LIMIT_BYTES - 100 * 1024 * 1024:
            failed.append(f"{aid}: 触发 {limit_gb}GB 原始资料总量上限，停止后续下载")
            break
        pdf_url = f"https://arxiv.org/pdf/{aid}"
        tmp_part = cfg.STAGING_DIR / f"arxiv_{aid}_{int(time.time())}.part"
        try:
            data = _http_get_bytes(pdf_url, timeout=120, max_bytes=80 * 1024 * 1024)
            if not data.startswith(b"%PDF"):
                raise ValueError(f"返回内容不是 PDF（前20字节: {data[:20]!r}）")
            tmp_part.write_bytes(data)
            os.replace(str(tmp_part), str(w_pdf))
            _record_new_source_bytes(len(data))
            ok_count += 1
            total_raw += len(data)
        except Exception as e:
            failed.append(f"{aid}: {e}")
            if tmp_part.exists():
                tmp_part.unlink(missing_ok=True)
        finally:
            if tmp_part.exists():
                tmp_part.unlink(missing_ok=True)
        if progress_cb:
            progress_cb(f"{sid}: {p['id']} 处理进度 ok={ok_count} 跳过={skip_count} 失败={len(failed)}")
        time.sleep(3.0)  # 遵守 arXiv 礼貌下载速率（每 3 秒一篇）

    # 记录逐篇真实许可证 URL 与真实英文标题到来源元数据（合并云端已有映射防丢历史条目）
    lic_by_file = dict(_load_json_map(gdir, "_kb_licenses.json") if use_g else {})
    for p in papers:
        lic_by_file[f"{p['id']}.pdf"] = lic_map.get(p["id"], "") or lic_by_file.get(f"{p['id']}.pdf", "")
    tmap = dict(_load_json_map(gdir, "_kb_titles.json") if use_g else {})
    for p in papers:
        tmap[f"{p['id']}.pdf"] = f"{p['title']} ({p['id']})"
    (work_dir / "_kb_titles.json").write_text(json.dumps(tmap, ensure_ascii=False, indent=2), encoding="utf-8")
    (work_dir / "_kb_licenses.json").write_text(json.dumps(lic_by_file, ensure_ascii=False, indent=2), encoding="utf-8")
    meta = {
        "source_id": sid, "downloaded_at": datetime.now().isoformat(),
        "paper_count": len(papers), "ok_new": ok_count, "skipped_existing": skip_count,
        "failed": failed, "license_urls": lic_by_file,
        "source_url": "https://arxiv.org/",
    }
    (work_dir / "_source_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    if use_g:
        g_ok, g_msg = _merge_to_g(src, work_dir)
        shutil.rmtree(str(work_dir), ignore_errors=True)
        if g_ok:
            _cleanup_d_source_dir(src)
    else:
        g_ok, g_msg = False, "云端离线：原件暂存本地，待云端恢复后自动上云"
    sync_res = sync_one_source(src, prune=False) if index_after else {"deferred": True}
    return {
        "id": sid, "ok": len(failed) == 0 and (ok_count + skip_count) > 0,
        "ok_new": ok_count, "skipped_existing": skip_count, "failed": failed,
        "raw_mb": round(total_raw / 1048576, 2), "g_mirror_ok": g_ok, "g_mirror_msg": g_msg, "sync": sync_res,
    }


def download_url_pack(src: dict, force: bool = False, progress_cb=None, index_after: bool = True) -> dict:
    """下载已批准的公开教材/讲义资料包（type == "url_pack"）。

    所有 PDF/网页 URL、目标文件名、书名与许可说明都在“出清单核实阶段”预先解析验证过；
    本函数严格执行 approved_download 审批锁、50 GB 全局硬上限、PDF 文件头校验，并镜像到云端。
    注意：教材 PDF 属于静态版本快照，不纳入每周自动重下（只在用户明确要求时更新）。
    """
    sid = src["id"]
    if not src.get("approved_download", False):
        return {"id": sid, "ok": False, "skipped": True, "reason": "未获用户确认下载（approved_download=False）"}
    if src["type"] != "url_pack":
        raise ValueError(f"{sid} 类型不是 url_pack: {src['type']}")

    gdir = source_g_dir(src)
    use_g = cfg.g_drive_online()
    work_dir = (cfg.STAGING_DIR / f"url_ingest_{sid}_{int(time.time())}") if use_g else source_local_dir(src)
    work_dir.mkdir(parents=True, exist_ok=True)
    items = src.get("items", [])
    limit_gb = cfg.RAW_SIZE_LIMIT_BYTES // (1024 ** 3)
    ok_count, skip_count = 0, 0
    failed: list[str] = []
    total_raw = 0
    urls_map: dict[str, str] = {}
    lic_map: dict[str, str] = {}
    titles_map: dict[str, str] = {}

    for idx, it in enumerate(items, 1):
        _wait_if_pause_requested(sid)
        rel = str(it["rel"]).replace("\\", "/").lstrip("/")
        if not rel or ".." in rel.split("/") or any(p.startswith(".") for p in rel.split("/")[:-1]):
            failed.append(f"{rel}: 非法相对路径")
            continue
        ext = Path(rel).suffix.lower()
        if ext not in {".pdf", ".html", ".htm", ".md", ".txt", ".epub"}:
            failed.append(f"{rel}: 不支持的非文档扩展名 {ext}")
            continue
        url = it["url"]
        dst = work_dir / rel
        if it.get("title"):
            titles_map[rel] = it["title"]
        urls_map[rel] = url
        lic_map[rel] = it.get("license") or src.get("license", "")

        # 优先检查云端是否已有该文件，避免重复下载
        cand_existing = (gdir / rel) if (use_g and (gdir / rel).is_file()) else dst
        if cand_existing.is_file() and cand_existing.stat().st_size > 1024 and not force:
            ok_head = True
            if ext == ".pdf":
                with open(cand_existing, "rb") as f:
                    ok_head = f.read(4) == b"%PDF"
            if ok_head:
                skip_count += 1
                total_raw += cand_existing.stat().st_size
                continue

        if _total_sources_bytes_on_disk() + int(it.get("approx_bytes", 5 * 1024 * 1024)) > cfg.RAW_SIZE_LIMIT_BYTES:
            failed.append(f"{rel}: 触发 {limit_gb}GB 原始资料总量上限，停止后续下载")
            break

        try:
            hdrs = {"Referer": it["referer"]} if it.get("referer") else None
            data = _http_get_bytes(url, timeout=180, max_bytes=150 * 1024 * 1024, headers=hdrs)
            if ext == ".pdf" and not data.startswith(b"%PDF"):
                raise ValueError(f"返回不是 PDF（首字节 {data[:16]!r}）")
            if ext in {".html", ".htm", ".md", ".txt"} and len(data) < 500:
                raise ValueError(f"页面体积过小（{len(data)} 字节），疑似错误页")
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp_p = cfg.STAGING_DIR / f"url_{sid}_{idx}_{int(time.time())}.part"
            tmp_p.write_bytes(data)
            os.replace(str(tmp_p), str(dst))
            _record_new_source_bytes(len(data))
            ok_count += 1
            total_raw += len(data)
        except Exception as e:
            failed.append(f"{rel}: {e}")
        if progress_cb:
            progress_cb(f"{sid}: [{idx}/{len(items)}] {rel} 新增={ok_count} 跳过已有={skip_count} 失败={len(failed)}")
        time.sleep(1.5)

    # 只为实际落盘或已在云端存在的文件记录元数据映射，并合并云端旧映射防丢
    existing_rels = {rel for rel in titles_map if (work_dir / rel).is_file() or (use_g and (gdir / rel).is_file())}
    cur_urls = {k: v for k, v in urls_map.items() if k in existing_rels}
    cur_lic = {k: v for k, v in lic_map.items() if k in existing_rels}
    cur_titles = {k: v for k, v in titles_map.items() if k in existing_rels}
    urls_map = {**(_load_json_map(gdir, "_kb_urls.json") if use_g else {}), **cur_urls}
    lic_map = {**(_load_json_map(gdir, "_kb_licenses.json") if use_g else {}), **cur_lic}
    titles_map = {**(_load_json_map(gdir, "_kb_titles.json") if use_g else {}), **cur_titles}

    (work_dir / "_kb_titles.json").write_text(json.dumps(titles_map, ensure_ascii=False, indent=2), encoding="utf-8")
    (work_dir / "_kb_urls.json").write_text(json.dumps(urls_map, ensure_ascii=False, indent=2), encoding="utf-8")
    (work_dir / "_kb_licenses.json").write_text(json.dumps(lic_map, ensure_ascii=False, indent=2), encoding="utf-8")
    meta = {
        "source_id": sid, "downloaded_at": datetime.now().isoformat(),
        "item_count": len(items), "ok_new": ok_count, "skipped_existing": skip_count,
        "failed": failed, "license": src.get("license", ""),
        "source_url": src.get("source_url", ""),
    }
    (work_dir / "_source_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    if use_g:
        g_ok, g_msg = _merge_to_g(src, work_dir)
        shutil.rmtree(str(work_dir), ignore_errors=True)
        if g_ok:
            _cleanup_d_source_dir(src)
    else:
        g_ok, g_msg = False, "云端离线：原件暂存本地，待云端恢复后自动上云"
    sync_res = sync_one_source(src, prune=False) if index_after else {"deferred": True}
    return {
        "id": sid, "ok": len(failed) == 0 and (ok_count + skip_count) > 0,
        "ok_new": ok_count, "skipped_existing": skip_count, "failed": failed[:20],
        "failed_count": len(failed), "raw_mb": round(total_raw / 1048576, 2),
        "g_mirror_ok": g_ok, "g_mirror_msg": g_msg, "sync": sync_res,
    }


# ---------------- 本地同步与个人资料刷新 ----------------

def sync_local_pi_docs(src: dict, sync_g: bool = True) -> dict:
    """从本机 Pi 安装包复制 docs/*.md 与 README.md 到本地镜像并索引（不联网下载）。"""
    # 未用环境变量指定安装位置时给一个必然不存在的占位路径，绝不退回当前目录
    origin_raw = src.get("origin_dir") or ""
    origin = Path(origin_raw) if origin_raw else Path("__unset_KB_PI_DOCS_DIR__")
    local_dir = source_local_dir(src)
    if not origin.is_dir():
        return {"source_id": src["id"], "category": src["category"], "errors": 1,
                "error_details": [f"本机 Pi docs 目录不存在: {origin}"], "added": 0, "updated": 0, "unchanged": 0, "removed": 0}

    local_dir.mkdir(parents=True, exist_ok=True)
    # 复制 docs 下 .md（先清空由本系统上次生成的旧 md 快照？采用逐文件覆盖 + 删除多余镜像文件）
    pkg_info = {}
    try:
        pkg_info = json.loads(Path(src["package_json"] or "__unset_KB_PI_PACKAGE_JSON__").read_text(encoding="utf-8"))
    except Exception:
        pass
    version = pkg_info.get("version", "1.11.0")
    repo_url = pkg_info.get("repository", "")
    if isinstance(repo_url, dict):
        repo_url = repo_url.get("url", "")
    if not repo_url:
        repo_url = src.get("source_url", "https://github.com/earendil-works/pi")

    copied = 0
    src_files = {}
    for p in origin.rglob("*.md"):
        if any(part.startswith(".") for part in p.relative_to(origin).parts[:-1]):
            continue
        rel = p.relative_to(origin).as_posix()
        src_files[rel] = p
    pkg_root_readme = origin.parent / "README.md"
    if pkg_root_readme.is_file():
        src_files["_pkg_README.md"] = pkg_root_readme

    # 移除本地镜像中已不在本次集合里的 .md
    for p in list(local_dir.rglob("*.md")):
        if p.relative_to(local_dir).as_posix() not in src_files:
            p.unlink(missing_ok=True)

    for rel, sp in src_files.items():
        dst = local_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or dst.read_bytes() != sp.read_bytes():
            shutil.copyfile(str(sp), str(dst))
            copied += 1

    meta = {
        "source": "local Pi installation", "version": version, "license": "MIT",
        "origin_dir": str(origin), "synced_at": datetime.now().isoformat(), "files": len(src_files),
        "repo_url": repo_url,
    }
    (local_dir / "_source_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    g_ok, g_msg = (mirror_to_g(src, local_dir) if sync_g else (False, "跳过云端镜像"))
    # 原件仅存云端：云端镜像成功则从云端建索引并清理本地镜像目录；离线时保留本地临时镜像且不清理索引
    sync_base = source_g_dir(src) if (g_ok and _g_source_has_files(src)) else local_dir
    g_root = source_g_dir(src) if (g_ok and _g_source_has_files(src)) else None
    prune_flag = True if (g_ok and _g_source_has_files(src)) else False
    res = core.sync_directory(
        source_id=src["id"], base_dir=sync_base, category=src["category"],
        default_source_url=f"{src['source_url']}（本机 v{version} 包内 docs，原始文件路径见“文件”字段）",
        license_name="MIT", origin="local", include_code=False,
        g_root_dir=g_root, prune=prune_flag,
    )
    if g_ok and _g_source_has_files(src):
        _update_source_db_paths_to_g(src, sync_base)
        _cleanup_d_source_dir(src)
    res["copied_files"] = copied
    res["g_mirror_ok"] = g_ok
    res["g_mirror_msg"] = g_msg
    return res


def _update_source_db_paths_to_g(src: dict, g_base: Path) -> int:
    """把一个来源在 SQLite 中的 local_path 与 g_path 都校正为云端真实文件路径（不改哈希与向量，纯元数据更新）。"""
    conn = core.get_conn()
    n = 0
    try:
        rows = conn.execute("SELECT doc_key, rel_path FROM files WHERE source_id=?", (src["id"],)).fetchall()
        for r in rows:
            gp = g_base / r["rel_path"]
            if gp.is_file():
                gp_str = str(gp)
                conn.execute("UPDATE files SET local_path=?, g_path=? WHERE doc_key=?", (gp_str, gp_str, r["doc_key"]))
                n += 1
        conn.commit()
    finally:
        conn.close()
    return n


def sync_one_source(src: dict, prune: bool = True) -> dict:
    """同步来源原件到索引（不触发网络下载）：原件只存云端时直接从云端读取建索引，绝不保留本地原件副本。

    离线安全规则：云端离线或云端目录无文件时强制 prune=False，绝不因读不到云端目录而误删已有索引。
    """
    stype = src["type"]
    if stype == "local_pi_docs":
        return sync_local_pi_docs(src, sync_g=True)
    local_dir = source_local_dir(src)
    gdir = source_g_dir(src)
    use_g = _g_source_has_files(src)
    base_dir = gdir if use_g else local_dir
    if use_g:
        g_root = gdir
        can_prune = prune  # _g_source_has_files 为 True 已保证云端在线且目录非空
    else:
        g_root = gdir if cfg.g_drive_online() else None
        can_prune = prune if (cfg.g_drive_online() and local_dir.is_dir()) else False

    meta_path = base_dir / "_source_meta.json"
    commit_sha = ""
    if meta_path.is_file():
        try:
            commit_sha = json.loads(meta_path.read_text(encoding="utf-8")).get("commit_sha", "")
        except Exception:
            pass

    url_tpl = ""
    default_url = src.get("source_url", "")
    if stype == "github_tree" and commit_sha:
        url_tpl = f"https://github.com/{src['repo']}/blob/{commit_sha}/{{rel}}"
    elif stype == "arxiv_pack":
        # {stem} 是 arXiv 编号（如 1706.03762）-> abs 页链接
        url_tpl = "https://arxiv.org/abs/{stem}"

    origin_map = {"github_tree": "github", "arxiv_pack": "arxiv", "url_pack": "open_web"}
    res = core.sync_directory(
        source_id=src["id"], base_dir=base_dir, category=src["category"],
        default_source_url=default_url, license_name=src.get("license", ""),
        origin=origin_map.get(stype, "local"),
        include_code=src.get("include_code", False), url_template=url_tpl,
        g_root_dir=g_root, prune=can_prune,
    )
    if use_g:
        # 内容哈希未变的文件在 sync_directory 内不会更新路径字段，这里统一校正为云端路径后再清理本地副本
        _update_source_db_paths_to_g(src, base_dir)
        _cleanup_d_source_dir(src)
        res["original_location"] = str(gdir)

    # arXiv 逐篇 license URL 附加记录到对应文件行（更精确合规）
    if stype == "arxiv_pack" and (base_dir / "_kb_licenses.json").is_file():
        try:
            lmap = json.loads((base_dir / "_kb_licenses.json").read_text(encoding="utf-8"))
            conn = core.get_conn()
            try:
                for rel, lurl in lmap.items():
                    if lurl:
                        conn.execute("UPDATE files SET license=? WHERE source_id=? AND rel_path=?",
                                     (f"arXiv 开放获取（许可：{lurl}，个人本地学习检索使用）", src["id"], rel))
                conn.commit()
            finally:
                conn.close()
        except Exception as e:
            logger.warning("写入 arXiv 许可证字段失败: %s", e)
    # url_pack 教材/讲义包：写入逐项核实的精确原始 PDF/网页 URL、真实书名/章节名与许可说明
    if stype == "url_pack":
        try:
            umap = json.loads((base_dir / "_kb_urls.json").read_text(encoding="utf-8")) if (base_dir / "_kb_urls.json").is_file() else {}
            lmap = json.loads((base_dir / "_kb_licenses.json").read_text(encoding="utf-8")) if (base_dir / "_kb_licenses.json").is_file() else {}
            tmap = json.loads((base_dir / "_kb_titles.json").read_text(encoding="utf-8")) if (base_dir / "_kb_titles.json").is_file() else {}
            conn = core.get_conn()
            try:
                for rel in set(umap) | set(lmap) | set(tmap):
                    if not (base_dir / rel).is_file():
                        continue
                    u = umap.get(rel) or default_url
                    l = lmap.get(rel) or src.get("license", "")
                    t = tmap.get(rel) or Path(rel).stem
                    conn.execute("UPDATE files SET source_url=?, license=?, title=? WHERE source_id=? AND rel_path=?",
                                 (u, l, t, src["id"], rel))
                conn.commit()
            finally:
                conn.close()
        except Exception as e:
            logger.warning("写入 url_pack 来源链接/标题失败: %s", e)
    return res


def _refresh_personal_from_g(notes: list[str]) -> bool:
    """直接只读索引原件根目录 personal（个人资料只存原件根目录，不在本地生成副本，绝不删改原件）。"""
    g_personal = cfg.G_DRIVE_ROOT / "personal"
    d_mirror = cfg.SOURCES_DIR / "personal" / "personal_mirror"
    if not cfg.g_drive_online() or not g_personal.exists():
        notes.append("原件根目录未在线或 personal 目录尚不存在：个人资料请放入 <原件根目录>\\personal\\（离线期间已建索引完全不受影响）")
        return False

    res = core.sync_directory("personal", g_personal, "personal", license_name="用户个人资料",
                              origin="local", include_code=True, prune=False, g_root_dir=g_personal)
    # 校正 local_path / g_path 为云端路径后，清理历史上可能生成的本地 personal_mirror 副本
    conn = core.get_conn()
    try:
        for r in conn.execute("SELECT doc_key, rel_path FROM files WHERE source_id='personal'").fetchall():
            gp = g_personal / r["rel_path"]
            if gp.is_file():
                gp_str = str(gp)
                conn.execute("UPDATE files SET local_path=?, g_path=? WHERE doc_key=?", (gp_str, gp_str, r["doc_key"]))
        conn.commit()
    finally:
        conn.close()
    try:
        if d_mirror.exists():
            shutil.rmtree(str(d_mirror), ignore_errors=True)
        p_parent = d_mirror.parent
        if p_parent.is_dir() and not any(p_parent.iterdir()):
            p_parent.rmdir()
    except Exception as e:
        logger.warning("清理本地 personal 缓存失败: %s", e)
    notes.append(f"personal（直接读 云端）: 新增 {res['added']} 更新 {res['updated']} 未变 {res['unchanged']} 空 {res['empty']}")
    return True


def run_local_refresh(only_category: str = "", trigger: str = "manual") -> dict:
    """本地增量刷新入口：同步 Pi 本机文档 + 所有本地已有来源镜像 + personal。不下载任何网上新文件。"""
    t0 = time.time()
    manifest = load_manifest()
    notes = []
    src_results = []

    for src in manifest:
        if only_category and src["category"] != only_category:
            continue
        local_dir = source_local_dir(src)
        has_local = (src["type"] == "local_pi_docs" or _g_source_has_files(src)
                     or (local_dir.exists() and any(local_dir.iterdir())))
        if not has_local:
            continue
        try:
            r = sync_one_source(src, prune=True)
            src_results.append(r)
        except Exception as e:
            logger.exception("本地刷新来源失败 %s", src["id"])
            src_results.append({"source_id": src["id"], "category": src["category"], "errors": 1,
                                "added": 0, "updated": 0, "unchanged": 0, "removed": 0, "chunks_total": 0,
                                "error_details": [str(e)]})

    # personal（如果指定了其他 category 则跳过）
    if not only_category or only_category == "personal":
        try:
            _refresh_personal_from_g(notes)
        except Exception as e:
            logger.exception("刷新 personal 失败")
            notes.append(f"personal 刷新异常: {e}")

    agg = {
        "time_str": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "trigger": trigger,
        "elapsed_s": round(time.time() - t0, 2),
        "added": sum(r.get("added", 0) for r in src_results),
        "updated": sum(r.get("updated", 0) for r in src_results),
        "unchanged": sum(r.get("unchanged", 0) for r in src_results),
        "removed": sum(r.get("removed", 0) for r in src_results),
        "errors": sum(r.get("errors", 0) for r in src_results),
        "sources": src_results,
        "notes": notes,
    }
    core.set_meta("last_local_refresh", {k: v for k, v in agg.items() if k in ("time_str", "added", "updated", "unchanged", "removed", "errors", "trigger")})
    return agg


def check_and_update_online(trigger: str = "manual_or_weekly") -> dict:
    """已批准网上来源的每周更新检查：GitHub 对比 commit SHA，arXiv 只补缺失/失败篇目（论文一经发表不变化）。

    新来源（approved_download=False）绝不下载，只汇总到 suggested_sources.md 供用户审阅。
    """
    manifest = load_manifest()
    results = []
    pending_approval = []
    for src in manifest:
        if src["type"] not in ("github_tree", "arxiv_pack"):
            continue
        if not src.get("approved_download", False):
            pending_approval.append(f"- {src['name']} ({src['id']}, {src['category']}, 预计 {src.get('approx_mb')}MB, 许可: {src.get('license')})")
            continue
        try:
            if src["type"] == "github_tree":
                r = download_github_source(src, force=False)
            else:
                # arXiv 已入库 PDF 不重复下载；只补齐首次失败/缺失的篇目
                r = download_arxiv_pack(src, force=False)
            results.append(r)
        except Exception as e:
            logger.exception("网上来源更新失败 %s", src["id"])
            results.append({"id": src["id"], "ok": False, "error": str(e)})

    # 把待用户确认的来源写入建议清单文件（绝不自动下载）
    try:
        lines = [
            "# 待用户确认的新网上来源清单（系统不会自动下载，需你明确批准后才加入）",
            f"更新时间：{datetime.now().isoformat(timespec='seconds')}",
            "",
        ]
        if pending_approval:
            lines += pending_approval
        else:
            lines.append("（当前首批来源均已完成确认流程，无额外待批新来源。）")
        lines += [
            "",
            "如何添加新的网上来源：直接在 Pi 对话里告诉模型你想收录的仓库/文档站/主题，模型会向你汇总清单，",
            "经你确认后由助手将其加入 <KB_HOME>\\config\\kb_sources.json 并设置 approved_download=True 后拉取。",
        ]
        cfg.SUGGESTED_SOURCES_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except Exception as e:
        logger.warning("写 suggested_sources.md 失败: %s", e)

    summary = f"检查 {len(results)} 个已批准网上来源，成功/无变化 {sum(1 for r in results if r.get('ok'))}，失败 {sum(1 for r in results if not r.get('ok'))}，待批准来源 {len(pending_approval)} 个（未下载）"
    return {"summary": summary, "results": results, "pending_approval": pending_approval}


if __name__ == "__main__":
    import argparse
    # 允许作为独立命令行脚本执行（注意入口目录显式加入 sys.path 兼容 -I）
    logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(cfg.LOGS_DIR / "kb_collect.log", encoding="utf-8")])
    parser = argparse.ArgumentParser(description="知识库收集与同步命令行工具")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init-manifest", help="生成初始来源清单（网上来源默认 approved_download=False）")
    p_dl = sub.add_parser("download", help="下载已批准的网上来源（可用 --ids 指定子集，--all-approved 下载全部已批准）")
    p_dl.add_argument("--ids", default="", help="逗号分隔的来源 id（仅当这些来源已 approved_download=True 才执行）")
    p_dl.add_argument("--all-approved", action="store_true")
    p_dl.add_argument("--force", action="store_true")
    p_ap = sub.add_parser("approve", help="把用户确认的来源设为 approved_download=True")
    p_ap.add_argument("--ids", required=True)
    p_ap.add_argument("--revoke", action="store_true", help="撤销批准（设为 False）")
    sub.add_parser("local-refresh", help="立即执行一次本地增量刷新")
    sub.add_parser("sync-g-mirror", help="把已下载到本地镜像的来源原件同步到原件根目录")
    args = parser.parse_args()

    out = None
    if args.cmd == "init-manifest":
        data = default_sources()
        save_manifest(data)
        out = {"manifest_count": len(data), "path": str(cfg.MANIFEST_PATH)}
    elif args.cmd == "approve":
        ids = {x.strip() for x in args.ids.split(",") if x.strip()}
        srcs = load_manifest()
        hit = 0
        for s in srcs:
            if s["id"] in ids:
                s["approved_download"] = not args.revoke
                hit += 1
        save_manifest(srcs)
        out = {"updated_sources": hit, "approved": not args.revoke}
    elif args.cmd == "download":
        srcs = load_manifest()
        sel = []
        ids = {x.strip() for x in args.ids.split(",") if x.strip()}
        for s in srcs:
            if s["type"] not in ("github_tree", "arxiv_pack"):
                continue
            if (args.all_approved and s.get("approved_download")) or (s["id"] in ids and s.get("approved_download")):
                sel.append(s)
        out = {"selected": len(sel), "results": []}
        for s in sel:
            print(f"[下载] {s['id']} ...", flush=True)
            if s["type"] == "github_tree":
                r = download_github_source(s, force=args.force, progress_cb=lambda m: print("  ", m, flush=True))
            else:
                r = download_arxiv_pack(s, force=args.force, progress_cb=lambda m: print("  ", m, flush=True))
            out["results"].append(r)
            print(f"[完成] {s['id']}: ok={r.get('ok')} changed={r.get('changed')} files={r.get('files', r.get('ok_new'))} sync={r.get('sync', {}).get('added')}增 {r.get('sync', {}).get('updated')}改", flush=True)
        out["online_check_ts"] = datetime.now().isoformat()
        core.set_meta("last_online_check_ok_ts", time.time())
    elif args.cmd == "local-refresh":
        out = run_local_refresh(trigger="cli")
    elif args.cmd == "sync-g-mirror":
        srcs = load_manifest()
        res = []
        for s in srcs:
            ld = source_local_dir(s)
            if ld.exists():
                ok, msg = mirror_to_g(s, ld)
                res.append({"id": s["id"], "ok": ok, "msg": msg})
        out = res
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str), flush=True)
