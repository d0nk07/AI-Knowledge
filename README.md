# AI-Knowledge

一个**本地优先**的分类知识库：原件归档在云端同步目录，索引与检索全部在本机完成，通过 MCP 暴露给任意支持 MCP 的 Agent。

核心约束只有一句话：**原始资料只保留一份，本机不长期留副本；未经你确认的网上来源绝不下载。**

## 它解决什么问题

把官方文档、开放许可电子书、论文按主题收进一个库，然后让模型在回答具体参数、规范、公式时先检索再作答，并给出真实出处（文件路径、页码/章节、原始链接）。命中就引用，没命中就如实说没收录，不编造出处。

## 模块

| 文件 | 职责 |
|---|---|
| `kb_config.py` | 全局配置。运行目录、原件根目录、嵌入模型、代理等**全部由环境变量决定**，不写死任何机器路径 |
| `kb_parse.py` | 解析与分块。PDF（含扫描件 OCR）、docx、pptx、xlsx、epub、ipynb、Markdown、代码；按标题层级切块并记录页码/章节定位；敏感文件名过滤 |
| `kb_embed.py` | 嵌入服务。拉起本地 `llama-server` 提供向量，按可用显存自动在 GPU 与纯 CPU 之间切换 |
| `kb_core.py` | 索引与检索。ChromaDB 向量库 + SQLite FTS5 关键词索引的混合检索，文档块回读，规模统计 |
| `kb_collect.py` | 来源清单与同步。GitHub 树裁剪下载、arXiv 论文包、审批锁、体积硬上限、受管目录镜像、本地增量刷新 |
| `kb_mcp.py` | MCP 服务（stdio）。四个工具：`search` / `context` / `categories` / `refresh_local` |

## 几条关键设计

**原件只存一份。** 分类后的原件写入原件根目录（云端同步盘），本机只留索引、向量库和下载暂存。索引建完即可清理本地副本；同步盘离线时**强制不做删除**，绝不因为读不到云端目录而误删已有索引。

**受管目录保护。** 往 `<原件根目录>/<分类>/<来源 id>` 写入前，必须确认该目录带有 `.kb_managed_source` 标记，否则拒绝写入，防止覆盖你自己放进去的同名文件夹。

**审批锁。** 网上来源在清单里默认 `approved_download=False`，只有显式 `approve` 之后才会下载；未批准的只汇总成清单给你看。

**体积硬上限。** 原件总量受 `RAW_SIZE_LIMIT_BYTES`（默认 50 GB）约束，超限直接停止，不会把盘写满。

**下载走整包不走散文件。** GitHub 来源优先用 commit SHA + git/trees 精确预算目标文件，再拉 codeload 压缩包在内存里只提取目标文本，避免几千个 raw 单文件请求把代理打限流。

**混合检索。** 向量负责语义，BM25 负责精确参数名/报错信息；查询侧按 Qwen3-Embedding 官方格式加 `Instruct` 前缀，文档侧不加。

**检索结果带定位。** 每个块都记录文件路径、页码或章节标题、原始 URL 和 `chunk_id`，可再用 `context` 回读相邻块。

## 依赖

Python 3.10+，以及一个可执行的 `llama-server`（llama.cpp）和一个 GGUF 嵌入模型。

```bash
pip install -r requirements.txt
```

## 配置

全部通过环境变量，未设置时落在用户主目录下：

| 变量 | 含义 | 默认 |
|---|---|---|
| `KB_HOME` | 运行根目录（索引、向量库、日志、缓存、暂存） | `~/kb-runtime` |
| `KB_CLOUD_ROOT` | 原件根目录（放分类后的原始资料） | `~/AI-Knowledge` |
| `KB_EMBED_MODEL` | 嵌入模型 `.gguf` 路径 | 未设置（用到时报错） |
| `KB_LLAMA_SERVER` | `llama-server` 可执行文件路径 | 未设置（用到时报错） |
| `KB_OFFLINE_OCR_SCRIPT` | 纯内存离线 OCR 模块路径（扫描件 PDF 用） | 未设置（扫描件无法解析） |
| `KB_HTTP_PROXY` | 外网代理；留空表示直连。本机回环请求始终绕过代理 | 空 |
| `KB_PI_DOCS_DIR` / `KB_PI_PACKAGE_JSON` | 本机 Pi Coding Agent 文档目录（可选来源） | 未设置则跳过该来源 |

`G_DRIVE_ROOT` 与 `g_drive_online()` 是历史命名，语义是「原件根目录」，不绑定任何特定网盘。

## 用法

命令行：

```bash
# 生成初始来源清单（网上来源默认未批准）
python kb_collect.py init-manifest

# 确认要收录的来源
python kb_collect.py approve --ids llama-cpp-docs,mcp-spec

# 下载已批准的来源并建索引
python kb_collect.py download --all-approved

# 本地增量刷新（按 SHA-256 只处理新增/修改文件）
python kb_collect.py local-refresh
```

MCP：在 Agent 的 MCP 配置里把 `kb_mcp.py` 注册为 stdio 服务，工具会以 `mcp__knowledge_base__*` 出现。服务启动 10 秒后会在后台做一次本地增量扫描，已批准的网上来源每 7 天检查一次更新。

内置来源清单只收录 L1（开源库/框架官方文档与代码）和 L2（合法开放许可的电子书、公版书、作者公开教材、开放获取论文），清单里逐条记录了许可证与原始链接。

## 不包含什么

- 任何资料原件、索引、向量库、日志和实验产物
- 嵌入模型权重、OCR 模型权重
- 开发机上的一次性流水线脚本（分批下载、进度汇报、通知等），它们与具体机器绑定，没有复用价值

## 隐私说明

仓库内不含任何本机路径、账号信息、密钥或个人资料；所有路径都从环境变量读取。源码注释中的「云端」「本地」分别指原件根目录与 `KB_HOME`。

## 许可证

[MIT](LICENSE)
