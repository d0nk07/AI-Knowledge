# -*- coding: utf-8 -*-
"""文件发现、文本提取、结构化切块与中文友好 BM25 分词。"""
import hashlib
import importlib.util
import os
import re
import zipfile
from pathlib import Path

import kb_config as cfg

# 预编译分词正则：英文单词/符号、连续中文汉字段
_ASCII_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+(?:[-.][A-Za-z0-9_]+)*")
_CJK_RUN_RE = re.compile(r"[\u3400-\u9fff]+")
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_ADOC_HEADING_RE = re.compile(r"^(={1,5})\s+(.+?)\s*$")
_RST_UNDERLINE_RE = re.compile(r'^[=~^\-]{3,}\s*$')


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def make_doc_key(source_id: str, rel_path: str) -> str:
    return hashlib.sha256(f"{source_id}::{rel_path.replace(os.sep, '/')}".encode("utf-8")).hexdigest()[:32]


def tokenize_for_fts(text: str) -> list[str]:
    """生成 BM25 用的词元：英文整词+词干部分，中文二元组（bigram）+ 短整词（<=4字），支持二字词检索。"""
    if not text:
        return []
    tokens: list[str] = []
    # 英文/数字 token
    for m in _ASCII_TOKEN_RE.finditer(text):
        w = m.group(0).lower()
        tokens.append(w)
        parts = re.findall(r"[a-z0-9]+", w)
        if len(parts) > 1:
            tokens.extend(parts)
    # 中文 token
    for m in _CJK_RUN_RE.finditer(text):
        s = m.group(0)
        n = len(s)
        if n == 1:
            tokens.append(s)
        else:
            if n <= 6:
                tokens.append(s)  # 保留短专有词整体（如“微调”“向量检索”“嵌入模型”）
            for i in range(n - 1):
                tokens.append(s[i:i + 2])
    return tokens


def build_fts_query(query: str, max_tokens: int = 28) -> str:
    toks = tokenize_for_fts(query)
    seen = []
    seen_set = set()
    for t in toks:
        # 过滤纯单字噪声前先保留：单字保留但排在后面
        if t not in seen_set:
            seen_set.add(t)
            seen.append(t)
    if not seen:
        return ""
    # 优先保留多字词与英文词，减少常见单字稀释
    multi = [t for t in seen if len(t) >= 2]
    chosen = (multi if multi else seen)[:max_tokens]
    quoted = ['"' + t.replace('"', '""') + '"' for t in chosen]
    return " OR ".join(quoted)


def _split_long_text(text: str, max_chars: int = 1300, overlap: int = 160) -> list[str]:
    """在段落/句子边界附近切分长文本，保持小块完整可读。"""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    out = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + max_chars)
        if end < n:
            # 在窗口后半段找一个优先断点（双换行 > 单换行 > 句号/问号/分号 > 空格）
            window = text[start:end]
            best = -1
            for sep in ("\n\n", "\n", "。", "！？", "；", ". ", "; "):
                pos = window.rfind(sep, int(max_chars * 0.5))
                if pos != -1:
                    best = pos + len(sep)
                    break
            if best > 0:
                end = start + best
        piece = text[start:end].strip()
        if piece:
            out.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return out


def _heading_level_and_text(line: str):
    line_stripped = line.rstrip()
    m = _MD_HEADING_RE.match(line_stripped)
    if m:
        return len(m.group(1)), m.group(2).strip()
    m = _ADOC_HEADING_RE.match(line_stripped)
    if m and m.group(2).strip("=").strip():
        # 纯等号分隔线不会匹配 \s+(.+?)，这里再防御一次只由等号组成的标题文本
        return len(m.group(1)), m.group(2).strip()
    return None, None


def chunk_document_text(text: str, title: str, max_chars: int = 1300, overlap: int = 160) -> list[dict]:
    """按 Markdown / RST / Asciidoc 标题层级切块，每块带标题面包屑。"""
    lines = text.splitlines()
    stack: list[tuple[int, str]] = []
    buf: list[str] = []
    blocks: list[tuple[str, str]] = []  # (breadcrumb, block_text)

    def flush():
        body = "\n".join(buf).strip()
        buf.clear()
        if body:
            crumb = " > ".join(h for _, h in stack[-3:]) if stack else title
            blocks.append((crumb, body))

    i = 0
    while i < len(lines):
        line = lines[i]
        lvl, htext = _heading_level_and_text(line)
        # RST 风格：下一行是 ===== / ----- 下划线
        if lvl is None and i + 1 < len(lines) and line.strip() and 0 < len(line.strip()) <= 120:
            if _RST_UNDERLINE_RE.match(lines[i + 1]):
                lvl = 2 if lines[i + 1].startswith("-") else 1
                htext = line.strip()
                i += 1  # 跳过下划线行
        if lvl is not None and htext:
            flush()
            while stack and stack[-1][0] >= lvl:
                stack.pop()
            stack.append((lvl, htext))
        else:
            buf.append(line)
        i += 1
    flush()

    chunks = []
    for crumb, body in blocks:
        for piece in _split_long_text(body, max_chars=max_chars, overlap=overlap):
            chunks.append({"heading": crumb, "text": piece, "locator": ""})
    return _finalize_locators(chunks, default_label="文件块")


def _finalize_locators(chunks: list[dict], default_label: str) -> list[dict]:
    total = len(chunks)
    for idx, c in enumerate(chunks):
        c["locator"] = f"{default_label} {idx + 1}/{total}" if total > 1 else default_label
    return chunks


def chunk_pages(pages: list[tuple[int, str]], title: str, max_chars: int = 1300, overlap: int = 150) -> list[dict]:
    """PDF 按页切块，跨页拼接时保留精确的起止页码（与 PDF 原件页码一致）。"""
    raw_units = []  # (page_no, segment_text)
    for pno, ptext in pages:
        ptext = (ptext or "").strip()
        if not ptext:
            continue
        for seg in _split_long_text(ptext, max_chars=max_chars, overlap=overlap):
            raw_units.append((pno, seg))

    merged: list[dict] = []
    cur_text = ""
    cur_start = None
    cur_end = None
    for pno, seg in raw_units:
        if not cur_text:
            cur_text = seg
            cur_start = cur_end = pno
        elif len(cur_text) + len(seg) + 1 <= max_chars:
            cur_text += "\n" + seg
            cur_end = pno
        else:
            merged.append({"heading": title, "text": cur_text, "locator": _page_label(cur_start, cur_end)})
            # 页内重叠带一点上文尾部，跨页保持上下文连贯
            tail = cur_text[-overlap:] if overlap > 0 and len(cur_text) > overlap else ""
            if tail and len(tail.strip()) > 30:
                cur_text = tail.strip() + "\n" + seg
            else:
                cur_text = seg
            cur_start = pno
            cur_end = pno
    if cur_text.strip():
        merged.append({"heading": title, "text": cur_text.strip(), "locator": _page_label(cur_start, cur_end)})

    total = len(merged)
    for idx, c in enumerate(merged):
        c["locator"] = f'{c["locator"]} · 块 {idx + 1}/{total}' if total > 1 else c["locator"]
    return merged


def _page_label(a: int, b: int) -> str:
    if a is None or b is None:
        return "PDF"
    return f"第 {a} 页" if a == b else f"第 {a}–{b} 页"


def chunk_code_file(text: str, rel_path: str, max_chars: int = 1500, overlap: int = 150) -> list[dict]:
    lines = text.splitlines()
    chunks = []
    buf = []
    cur_len = 0
    for ln in lines:
        buf.append(ln)
        cur_len += len(ln) + 1
        if cur_len >= max_chars:
            piece = "\n".join(buf).strip()
            if piece:
                chunks.append({"heading": f"{rel_path} 代码段", "text": piece, "locator": ""})
            overlap_text = "\n".join(buf[-4:])
            buf = [overlap_text] if overlap_text else []
            cur_len = len(overlap_text)
    if buf:
        piece = "\n".join(buf).strip()
        if piece and (not chunks or piece != chunks[-1]["text"]):
            chunks.append({"heading": f"{rel_path} 代码段", "text": piece, "locator": ""})
    return _finalize_locators(chunks, default_label="代码块")


_ocr_module = None


def _get_ocr_module():
    """只读动态加载用户已有的 offline_ocr.py（绝对路径加载，不修改其文件）。"""
    global _ocr_module
    if _ocr_module is not None:
        return _ocr_module
    if not cfg.OFFLINE_OCR_SCRIPT.is_file():
        raise FileNotFoundError(f"未找到离线 OCR 模块: {cfg.OFFLINE_OCR_SCRIPT}")
    spec = importlib.util.spec_from_file_location("kb_offline_ocr_ext", str(cfg.OFFLINE_OCR_SCRIPT))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _ocr_module = mod
    return mod


def read_pdf_pages(path: Path) -> tuple[list[tuple[int, str]], str]:
    """返回 [(页码, 文本)], 警告说明。优先文字层；对无文字且含图片的稀疏页调用纯内存 OCR。"""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages: list[tuple[int, str]] = []
    missing: list[int] = []
    for idx, page in enumerate(reader.pages):
        try:
            txt = (page.extract_text() or "").strip()
        except Exception:
            txt = ""
        pages.append((idx + 1, txt))
        sparse = len(re.sub(r"\s+", "", txt)) < 12
        has_img = False
        try:
            res = page.get("/Resources")
            res_obj = res.get_object() if res is not None else {}
            has_img = bool(res_obj.get("/XObject")) if hasattr(res_obj, "get") else False
        except Exception:
            pass
        if not txt or (sparse and has_img):
            missing.append(idx + 1)

    warning = ""
    if missing:
        if len(missing) <= cfg.MAX_OCR_PAGES_PER_PDF:
            try:
                ocr = _get_ocr_module()
                # 按每次最多 5 页批量识别（offline_ocr.recognize 内部也是 25+20*页数 秒超时）
                for s in range(0, len(missing), 5):
                    sub = missing[s:s + 5]
                    res = ocr.recognize(path, sub)
                    for pno, (label, body) in res.items():
                        if body and body.strip():
                            pages[pno - 1] = (pno, f"{body.strip()}\n[{label}]")
            except Exception as e:
                warning = f"部分扫描页 OCR 失败（{len(missing)} 页候选）: {e}"
        else:
            warning = f"扫描/无文本层页共 {len(missing)} 页，超过单文件 OCR 预算({cfg.MAX_OCR_PAGES_PER_PDF})，已保留有文字层的页面，未强行 OCR"
    return pages, warning


def extract_text_from_file(path: Path) -> tuple[str, str]:
    """非 PDF/非代码类文件提取纯文本与警告。"""
    ext = path.suffix.lower()
    if ext in {".md", ".markdown", ".mdx", ".txt", ".rst", ".adoc", ".asc"}:
        raw = path.read_bytes()
        txt = None
        for enc in ("utf-8-sig", "utf-8", "gb18030"):
            try:
                txt = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if txt is None:
            txt = raw.decode("utf-8", errors="ignore")
        if ext == ".mdx":
            # 去掉 import/export 声明行与 JSX 组件标签（保留标签内的正文文字），按 Markdown 标题切块
            lines = [ln for ln in txt.splitlines()
                     if not ln.lstrip().startswith(("import ", "export "))]
            txt = "\n".join(lines)
            txt = re.sub(r"</?[A-Z][A-Za-z0-9_.:-]*(?:\s+[^<>]*)?>", "", txt)
            txt = re.sub(r"\{/\*.*?\*/\}", "", txt, flags=re.S)
        if ext in {".md", ".markdown", ".mdx"}:
            # 绝不把内嵌 base64 图片数据或长图片链接写进检索文本；保留有意义的 alt 文字
            txt = re.sub(r"data:image/[A-Za-z0-9.+-]+;base64,[A-Za-z0-9+/=\s]+", "", txt)
            txt = re.sub(r"<img\b[^>]*>", "", txt, flags=re.I)
            txt = re.sub(r"!\[([^\]]*)\]\([^)]+\)", lambda m: m.group(1), txt)
        return txt, ""

    if ext in {".html", ".htm"}:
        from bs4 import BeautifulSoup
        raw = path.read_bytes()
        soup = BeautifulSoup(raw, "lxml")
        for tag in soup(["script", "style", "noscript", "svg", "nav", "footer"]):
            tag.decompose()
        main = soup.find("main") or soup.find("article") or soup.body or soup
        # 保留标题层级符号，便于后续按标题切块
        for h in main.find_all(["h1", "h2", "h3", "h4"]):
            level = int(h.name[1])
            h.string = "\n" + ("#" * level) + " " + h.get_text(" ", strip=True) + "\n"
        text = main.get_text("\n")
        text = re.sub(r"\n[ \t]*\n[ \t\n]*\n+", "\n\n", text)
        return text.strip(), ""

    if ext == ".docx":
        from docx import Document
        doc = Document(str(path))
        parts = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
        for t in doc.tables:
            for row in t.rows:
                vals = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
                if vals:
                    parts.append(" | ".join(vals))
        return "\n\n".join(parts), ""

    if ext == ".pptx":
        from pptx import Presentation
        prs = Presentation(str(path))
        parts = []
        for i, slide in enumerate(prs.slides, 1):
            texts = []
            for shp in slide.shapes:
                if shp.has_text_frame and shp.text_frame.text.strip():
                    texts.append(shp.text_frame.text.strip())
            if texts:
                parts.append(f"## 第 {i} 页幻灯片\n" + "\n".join(texts))
        return "\n\n".join(parts), ""

    if ext == ".xlsx":
        from openpyxl import load_workbook
        wb = load_workbook(str(path), read_only=True, data_only=True)
        parts = []
        for name in wb.sheetnames:
            ws = wb[name]
            parts.append(f"## 工作表 {name}")
            for r_idx, row in enumerate(ws.iter_rows(values_only=True)):
                if r_idx > 2000:
                    parts.append("（单表超过 2000 行，已截断）")
                    break
                vals = [str(v) for v in row if v is not None and str(v).strip() != ""]
                if vals:
                    parts.append(" | ".join(vals))
        wb.close()
        return "\n".join(parts), ""

    if ext == ".epub":
        from bs4 import BeautifulSoup
        parts = []
        with zipfile.ZipFile(path, "r") as zf:
            names = [n for n in zf.namelist() if n.lower().endswith((".xhtml", ".html", ".htm"))]
            names.sort()
            for n in names:
                if any(seg.startswith(".") for seg in n.split("/")):
                    continue
                soup = BeautifulSoup(zf.read(n), "lxml")
                for tag in soup(["script", "style"]):
                    tag.decompose()
                txt = soup.get_text("\n")
                txt = re.sub(r"\n{3,}", "\n\n", txt).strip()
                if txt:
                    parts.append(txt)
        return "\n\n".join(parts), ""

    raise ValueError(f"不支持的文件类型: {ext}")


def is_sensitive_or_skipped(path: Path, base_dir: Path) -> bool:
    """判断文件是否属于应跳过的隐藏目录、临时上传目录、敏感文件、符号链接等。"""
    try:
        rel = path.relative_to(base_dir)
    except ValueError:
        rel = path
    parts = rel.parts
    for p in parts[:-1]:
        if p.startswith(".") or p in {".tmp.driveupload", "node_modules", "__pycache__"}:
            return True
    name = path.name
    if name.startswith(".") or name.startswith("~$"):
        return True
    low = name.lower()
    if low.endswith((".tmp", ".crdownload", ".part", ".partial")) or ".tmp.driveupload" in low:
        return True
    for kw in cfg.SENSITIVE_NAME_RE_KEYWORDS:
        if kw in low:
            return True
    try:
        if path.is_symlink():
            return True
        # Windows 联接点 / 重解析点不跟随，防止绕出白名单目录
        if hasattr(os.path, "islink") and os.path.islink(path):
            return True
        st = path.stat()
        if hasattr(st, "st_file_attributes") and (st.st_file_attributes & 0x400):  # FILE_ATTRIBUTE_REPARSE_POINT
            return True
        if st.st_size > cfg.MAX_SINGLE_FILE_BYTES or st.st_size == 0:
            return True
    except OSError:
        return True
    return False


def iter_candidate_files(base_dir: Path, include_code: bool = False, rel_prefix_filter=None):
    """遍历目录下的候选文件（不跟随符号链接/联接，跳过隐藏与敏感文件）。"""
    allowed_exts = set(cfg.DOC_EXTS)
    if include_code:
        allowed_exts |= cfg.CODE_EXTS
    for root, dirs, files in os.walk(base_dir, followlinks=False):
        # 原地过滤隐藏目录、node_modules、链接目录
        kept_dirs = []
        for d in dirs:
            p = Path(root) / d
            if d.startswith(".") or d in {"node_modules", "__pycache__", ".tmp.driveupload"}:
                continue
            try:
                st = p.stat()
                if p.is_symlink() or (hasattr(st, "st_file_attributes") and (st.st_file_attributes & 0x400)):
                    continue
            except OSError:
                continue
            kept_dirs.append(d)
        dirs[:] = sorted(kept_dirs)
        for fn in sorted(files):
            p = Path(root) / fn
            ext = p.suffix.lower()
            if ext not in allowed_exts:
                continue
            if is_sensitive_or_skipped(p, base_dir):
                continue
            rel = p.relative_to(base_dir).as_posix()
            if rel_prefix_filter is not None and not rel_prefix_filter(rel):
                continue
            yield p, rel


def parse_and_chunk(path: Path, rel_path: str, include_code: bool = False) -> tuple[list[dict], str]:
    """解析单个文件并切块，返回 (chunks, warning)。chunks 每项含 heading/text/locator。"""
    ext = path.suffix.lower()
    stem_title = path.stem
    if ext in cfg.CODE_EXTS:
        if not include_code:
            return [], ""
        raw = path.read_bytes()
        try:
            txt = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            txt = raw.decode("utf-8", errors="ignore")
        return chunk_code_file(txt, rel_path), ""

    if ext == ".pdf":
        pages, warning = read_pdf_pages(path)
        return chunk_pages(pages, stem_title), warning

    if ext == ".ipynb":
        # Jupyter 教程笔记本：按原顺序拼接 Markdown 单元正文（保留其原生 # 标题层级）；
        # include_code=True 时附带有效 Python 代码围栏；绝不读取 outputs（避免把 base64 图片写进索引）。
        import json as _json
        try:
            nb = _json.loads(path.read_bytes().decode("utf-8-sig"))
        except Exception as e:
            return [], f"ipynb 解析失败: {e}"
        cells = nb.get("cells", []) if isinstance(nb, dict) else []
        parts = []
        for cell in cells:
            ctype = cell.get("cell_type")
            src_field = cell.get("source", [])
            src = "".join(src_field) if isinstance(src_field, list) else str(src_field or "")
            if not src.strip():
                continue
            if ctype == "markdown":
                parts.append(src.strip())
            elif ctype == "code" and include_code:
                code_lines = [ln for ln in src.splitlines()
                              if not ln.lstrip().startswith(("!", "%"))
                              and not ln.lstrip().startswith(("pip install", "apt-get"))]
                ctext = "\n".join(code_lines).strip()
                if len(ctext) >= 20:
                    parts.append(f"```python\n{ctext}\n```")
        text = "\n\n".join(parts)
        return (chunk_document_text(text, stem_title) if text.strip() else []), ""

    text, warning = extract_text_from_file(path)
    if ext in {".md", ".markdown", ".mdx", ".rst", ".adoc", ".asc", ".html", ".htm", ".pptx", ".docx", ".epub"}:
        chunks = chunk_document_text(text, stem_title)
    else:
        # 纯文本/Excel 表等按长度窗口切
        chunks = [{"heading": stem_title, "text": piece, "locator": ""}
                  for piece in _split_long_text(text)]
        _finalize_locators(chunks, default_label="文本块")
    return chunks, warning
