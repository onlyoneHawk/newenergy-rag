# -*- coding: utf-8 -*-
"""
build_index.py —— 结构感知 PDF 预处理入库脚本（RAG 索引构建）

把一份「图文混合」的用户手册 PDF，加工成可被 RAG 检索的结构化索引：

    解析(PyMuPDF) → 富化(表格→Markdown / 图片→Qwen-VL 描述) → 结构感知切块 → 向量化(text-embedding-v3) → 持久化入库

输出目录（--out，默认 data/）：
    data/images/        抽取出的真实图片（供回答时"回图"）
    data/captions.json  图片描述缓存（图片 → Qwen-VL 中文描述，可断点续跑）
    data/chunks.json    切块（text/table/figure 三类，带 section/page/image_path 元数据）
    data/embeddings.npy 每个 chunk 的向量（float32，已做 L2 归一化）
    data/meta.json      索引元信息（维度、条数、统计）

用法：
    # 完整构建（会调用 Qwen-VL 描述图片 + 向量化）
    python build_index.py --pdf "C:/.../SG320HX-UCN-Ver25-202409.pdf"

    # 快速冒烟（只解析前 8 页、跳过图片描述，验证流程）
    python build_index.py --pdf x.pdf --max-pages 8 --no-caption

    # 建完库后直接做一次检索测试（不重新构建）
    python build_index.py --pdf x.pdf --query "逆变器如何接线" --top-k 3
"""
import sys
import os
import re
import io
import json
import time
import base64
import argparse
import warnings
from pathlib import Path

# 控制台统一 UTF-8，避免 Windows GBK 乱码/崩溃
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    try:
        import pymupdf as fitz  # PyMuPDF 2.x 推荐导入名
    except ImportError:
        import fitz

import numpy as np
from dotenv import load_dotenv

SCRIPT_DIR = Path(__file__).resolve().parent
load_dotenv(SCRIPT_DIR / ".env")

# ---------------- 配置 ----------------
API_KEY = os.getenv("DASHSCOPE_API_KEY", "").strip()
EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-v3")
VL_MODEL = os.getenv("VL_MODEL", "qwen3-vl-plus")
DASHSCOPE_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "700"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))
TOP_K = int(os.getenv("TOP_K", "3"))
EMBED_BATCH = 10          # 向量化批大小
CAPTION_MAX_SIDE = 1024   # 图片描述前先缩到该边长，减小请求体积
MIN_FIG_AREA = 3000       # 小于该 on-page 面积(pt²)的图视为图标/装饰，跳过
SHARED_PAGE_RATIO = 0.12  # 某张图出现在超过 12% 页面上 → 视为 LOGO/边框等共享资源，跳过
PAGE_OFFSET = int(os.getenv("PAGE_OFFSET", "0"))  # 取不到页脚时的兜底：印刷页 = 物理页 - offset


# ---------------- 通用工具 ----------------
def get_client():
    """返回 DashScope OpenAI 兼容客户端（chat + embeddings 通用）。"""
    from openai import OpenAI
    if not API_KEY:
        sys.exit("❌ 未找到 DASHSCOPE_API_KEY，请在 newenergy-rag/.env 中配置。")
    return OpenAI(api_key=API_KEY, base_url=DASHSCOPE_BASE)


def rect_intersection_ratio(a, b):
    """两个矩形 [x0,y0,x1,y1] 的交叠比例（交叠面积 / 较小矩形面积）。"""
    ix0 = max(a[0], b[0]); iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2]); iy1 = min(a[3], b[3])
    iw = max(0.0, ix1 - ix0); ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / min(area_a, area_b)


# ---------------- 富化：表格 → Markdown ----------------
def table_to_markdown(table):
    """把 fitz 表格对象转成 Markdown 管道表。"""
    try:
        rows = table.extract() or []
    except Exception:
        return ""
    if not rows:
        return ""
    # 清洗：None→空串，合并单元格内换行
    rows = [[("" if c is None else str(c).replace("\n", " ").strip()) for c in r] for r in rows]
    rows = [r for r in rows if any(r)]
    if not rows:
        return ""
    ncol = max(len(r) for r in rows)
    rows = [r + [""] * (ncol - len(r)) for r in rows]

    header = rows[0]
    md = ["| " + " | ".join(header) + " |",
          "| " + " | ".join(["---"] * ncol) + " |"]
    for r in rows[1:]:
        md.append("| " + " | ".join(r) + " |")
    return "\n".join(md)


# ---------------- 富化：图片 → Qwen-VL 描述 ----------------
def downscale_image(src_path, max_side=CAPTION_MAX_SIDE):
    """用 PyMuPDF 把图片等比缩到 max_side 以内，返回 (bytes, ext)。"""
    try:
        d = fitz.open(str(src_path))
        page = d[0]
        r = page.rect
        scale = min(1.0, max_side / max(r.width, r.height, 1))
        pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        data = pix.tobytes("jpeg")  # 统一 JPEG，体积小
        d.close()
        return data, "jpeg"
    except Exception:
        # 兜底：直接读原图
        with open(src_path, "rb") as f:
            return f.read(), src_path.suffix.lstrip(".") or "png"


def caption_image(client, image_path, context, vl_model=VL_MODEL):
    """调用 Qwen-VL 给图片生成中文描述，作为可检索文本。"""
    img_bytes, ext = downscale_image(image_path)
    data_url = f"data:image/{ext};base64,{base64.b64encode(img_bytes).decode()}"
    prompt = (
        "你是光伏并网逆变器技术文档助手。请用中文描述这张图，"
        "覆盖：图类型（接线图/示意图/曲线图/参数表截图/实物照片等）、关键标注文字、"
        "数字参数、以及它说明的操作或含义。输出 2~4 句话，可直接作为检索文本。"
    )
    if context:
        prompt = f"这张图位于章节「{context}」，请结合该上下文描述。\n" + prompt
    resp = client.chat.completions.create(
        model=vl_model,
        messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data_url}},
            {"type": "text", "text": prompt},
        ]}],
        temperature=0,
    )
    return (resp.choices[0].message.content or "").strip()


# ---------------- 解析：章节 / 文本 / 表格 / 图片 ----------------
HEADING_NUM_RE = __import__("re").compile(r"^\s*(\d{1,2}(?:\.\d{1,2}){0,3})[\s　]+(\S.*)")
HEADING_CN_RE = __import__("re").compile(r"^\s*(第[一二三四五六七八九十百0-9]+[章节部分][\s　]*.*)")
FIG_CAP_RE = __import__("re").compile(r"图\s*(\d{1,2}[－\-.]\d{1,2})")
TAB_CAP_RE = __import__("re").compile(r"表\s*(\d{1,2}[－\-.]\d{1,2})")

ROMAN_RE = re.compile(r"^[IVXLCDM]+$")
_INT_RE = re.compile(r"^[0-9]{1,3}$")


def _norm_title(t):
    """统一标题里的窄空格/全角空格/多余空白。"""
    return re.sub(r"\s+", " ", str(t).replace("\u200a", " ").replace("\u3000", " ")).strip()


def _roman_to_int(s):
    vals = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total, prev = 0, 0
    for ch in reversed(s.upper()):
        v = vals.get(ch, 0)
        if v < prev:
            total -= v
        else:
            total += v
            prev = v
    return total


def load_outline_sections(doc):
    """从 PDF 书签(outline)构造 物理页(1-based) → 章节标题 的函数；无书签返回 None。"""
    try:
        toc = doc.get_toc() or []
    except Exception:
        toc = []
    entries = []
    for item in toc:
        try:
            lvl, title, pg = item[0], item[1], item[2]
        except Exception:
            continue
        if pg and int(pg) >= 1:
            entries.append((int(pg), _norm_title(title)))
    if not entries:
        return None
    entries.sort(key=lambda x: x[0])

    def section_for(pno):
        title = ""
        for pg, t in entries:
            if pg <= pno:
                title = t
            else:
                break
        return title

    return section_for


def load_outline_paths(doc):
    """返回 path_for(pno) → 该页所在章节的祖先标题链（一级→当前级）；无书签返回 None。"""
    try:
        toc = doc.get_toc() or []
    except Exception:
        toc = []
    entries = []
    for item in toc:
        try:
            lvl, title, pg = int(item[0]), _norm_title(item[1]), int(item[2])
        except Exception:
            continue
        if pg >= 1:
            entries.append((lvl, title, pg))
    if not entries:
        return None

    def path_for(pno):
        stack = []
        for lvl, title, pg in entries:
            if pg > pno:
                continue
            while stack and stack[-1][0] >= lvl:
                stack.pop()
            stack.append((lvl, title))
        return [t for _, t in stack]

    return path_for


def first_chapter_page(doc):
    """书签里第一个“数字开头的章”（如“1 安全说明”）所在物理页；无书签返回 None。"""
    try:
        toc = doc.get_toc() or []
    except Exception:
        toc = []
    pages = []
    for lvl, title, pg in toc:
        t = _norm_title(title)
        if pg and re.match(r"^\d{1,2}\s", t):
            pages.append(int(pg))
    return min(pages) if pages else None


def is_toc_page(page):
    """判断是否是目录页：目录标题或大量点线(……/.....)。"""
    text = page.get_text("text") or ""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if any(l.replace(" ", "").startswith("目录") for l in lines[:3]):
        return True
    leader = sum(1 for l in lines if ("……" in l) or ("....." in l))
    return leader >= 4


def _is_page_number_line(t):
    s = str(t).strip()
    if _INT_RE.fullmatch(s) and len(s) <= 3:
        return True
    if ROMAN_RE.fullmatch(s) and 0 < len(s) <= 6:
        return True
    return False


def footer_page_number(page, page_h, physical, fallback_offset=0):
    """从页脚取页码：阿拉伯数字/罗马数字；取不到时用 物理页-offset 兜底。"""
    try:
        d = page.get_text("dict")
    except Exception:
        return None
    cand = []
    for b in d.get("blocks", []):
        if b.get("type") != 0:
            continue
        if b["bbox"][1] < page_h * 0.88:
            continue
        for line in b.get("lines", []):
            t = "".join(sp.get("text", "") for sp in line.get("spans", [])).strip()
            if t:
                cand.append((b["bbox"][1], t))
    cand.sort()
    for _, t in reversed(cand):
        s = t.strip()
        if _INT_RE.fullmatch(s):
            return int(s)
        if ROMAN_RE.fullmatch(s):
            return _roman_to_int(s)
    if fallback_offset:
        return physical - fallback_offset
    return None


def _line_heading_level(line_text, line_max_size, body_size):
    """判断一行文字是否是标题，返回级别(1/2/3)，不是标题返回 0。"""
    t = line_text.strip()
    if not t or len(t) > 60:
        return 0
    m = HEADING_CN_RE.match(t)
    if m:
        return 1
    m = HEADING_NUM_RE.match(t)
    if m:
        return min(3, m.group(1).count(".") + 1)
    # 字体明显大于正文、且不以正文标点结尾 → 视为标题
    if body_size > 0 and line_max_size >= body_size + 1.2 and not t[-1] in "。，、；：,.;:":
        return 2
    return 0


def parse_pdf(pdf_path, out_dir, max_pages=None, do_caption=True, keep_front_matter=False, page_offset=PAGE_OFFSET):
    """核心解析：产出三种元素（text/table/figure）。返回 (elements, stats)。

    本版修了三个坑：
    - 章节名优先取 PDF 书签(outline) → 5.6.3/5.9.3 不再被“5 电气连接”粗桶吞掉；
    - 跳过前置页/目录页（整页不切块）→ 目录页不再污染检索；
    - 每块记录 physical_page + printed_page（页脚页码）→ 引用页码不再整体 +8。
    """
    doc = fitz.open(str(pdf_path))
    total = doc.page_count if max_pages is None else min(max_pages, doc.page_count)

    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    captions_cache = {}
    captions_file = out_dir / "captions.json"
    if captions_file.exists():
        try:
            captions_cache = json.loads(captions_file.read_text(encoding="utf-8"))
        except Exception:
            captions_cache = {}

    client = get_client() if do_caption else None
    elements = []          # 每个元素: {kind, page, physical_page, printed_page, section, text, bbox, image_path?, figure_id?}
    stats = {"text_blocks": 0, "tables": 0, "figures": 0, "caption_ok": 0,
             "pages_total": total, "pages_skipped_front": 0, "pages_skipped_toc": 0}

    section_for = load_outline_sections(doc)
    path_for = load_outline_paths(doc)
    first_body = first_chapter_page(doc)
    # 只在全量构建时丢前置页；--max-pages 冒烟时保留，避免整份被丢空
    drop_front = (max_pages is None) and (not keep_front_matter) and bool(first_body)

    # 先统计"共享装饰图"的 xref（出现在很多页上的图，如 LOGO/边框/水印）
    # 只有处理足够多页时才做，否则小样本里所有图都会被误判成"共享"
    shared_xrefs = set()
    if total >= 20:
        xref_page_count = {}
        for i in range(total):
            for inf in doc[i].get_image_info(xrefs=True):
                xr = inf.get("xref")
                if xr is not None:
                    xref_page_count[xr] = xref_page_count.get(xr, 0) + 1
        min_shared = max(8, int(total * SHARED_PAGE_RATIO) + 1)
        shared_xrefs = {xr for xr, c in xref_page_count.items() if c >= min_shared}
    saved_xrefs = set()   # 已保存过的 xref（跨页复用同一张真实图时只存一次）

    cur_section = ""
    for pno in range(total):
        page = doc[pno]
        physical = pno + 1
        pw, ph = page.rect.width, page.rect.height

        if drop_front and first_body and physical < first_body:
            stats["pages_skipped_front"] += 1
            continue
        if (not keep_front_matter) and is_toc_page(page):
            stats["pages_skipped_toc"] += 1
            continue

        outline_path = path_for(physical) if path_for else None
        outline_section = outline_path[-1] if outline_path else (cur_section or None)
        printed = footer_page_number(page, ph, physical, page_offset)
        page_sec = outline_section or cur_section
        section_path = list(outline_path) if outline_path else ([page_sec] if page_sec else [])

        # ---- 1) 表格：先取 bbox，用于从正文里排除 ----
        table_bboxes = []
        try:
            tabs = page.find_tables()
        except Exception:
            tabs = None
        if tabs and tabs.tables:
            for t in tabs.tables:
                try:
                    md = table_to_markdown(t)
                except Exception:
                    md = ""
                if md:
                    bbox = list(t.bbox)
                    table_bboxes.append(bbox)
                    cap = ""
                    for r in t.extract() or []:
                        for c in r or []:
                            if c and TAB_CAP_RE.search(str(c)):
                                cap = str(c).strip()
                                break
                    elements.append({
                        "kind": "table", "page": pno, "physical_page": physical,
                        "printed_page": printed, "section": page_sec, "section_path": section_path,
                        "text": (f"[第 {pno+1} 页表格]\n{md}"), "bbox": bbox,
                        "table_caption": cap,
                    })
                    stats["tables"] += 1

        # ---- 2) 图片：真实图 + 去重 ----
        fig_caps_on_page = []  # (y, caption_text, fig_id)
        for inf in page.get_image_info(xrefs=True):
            xr = inf.get("xref")
            if xr is None:
                continue
            if xr in shared_xrefs:
                continue
            bbox = inf["bbox"]
            area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            if area < MIN_FIG_AREA:
                continue
            if xr in saved_xrefs:      # 跨页复用同一张图，仅记录不重存
                continue
            saved_xrefs.add(xr)
            ext = inf.get("ext") or "png"
            try:
                raw = doc.extract_image(xr)
                ext = raw.get("ext", ext)
                data = raw["image"]
            except Exception:
                continue
            fname = f"fig_{len(saved_xrefs):04d}.{ext}"
            fpath = img_dir / fname
            fpath.write_bytes(data)

            # 图号：从本页文字里找"图 X-Y"（先粗略收集，下方文本解析后回填）
            figure_id = f"p{pno+1}-{fname}"
            caption_text = captions_cache.get(fname, "")
            if do_caption and not caption_text:
                try:
                    caption_text = caption_image(client, fpath, page_sec or f"第 {pno+1} 页")
                    captions_cache[fname] = caption_text
                    stats["caption_ok"] += 1
                except Exception as e:
                    caption_text = f"[图片描述失败：{e}]"
            if caption_text:
                caption_text = caption_text.strip()
            elements.append({
                "kind": "figure", "page": pno, "physical_page": physical,
                "printed_page": printed, "section": page_sec, "section_path": section_path,
                "text": (caption_text or f"[图片 {fname}，无文字说明]"),
                "bbox": bbox, "image_path": f"images/{fname}", "figure_id": figure_id,
            })
            stats["figures"] += 1

        # ---- 3) 正文文本：识别标题 + 排除表格区域 ----
        d = page.get_text("dict")
        spans_all = []
        for b in d.get("blocks", []):
            if b.get("type") != 0:
                continue
            for line in b.get("lines", []):
                for sp in line.get("spans", []):
                    if sp.get("text", "").strip():
                        spans_all.append(sp.get("size", 0))
        body_size = float(np.median(spans_all)) if spans_all else 0.0

        for b in d.get("blocks", []):
            if b.get("type") != 0:
                continue
            bbox = list(b["bbox"])
            if any(rect_intersection_ratio(bbox, tb) > 0.5 for tb in table_bboxes):
                continue
            lines = b.get("lines", [])
            if not lines:
                continue
            # 逐行：判断标题
            for line in lines:
                spans = line.get("spans", [])
                if not spans:
                    continue
                txt = "".join(sp.get("text", "") for sp in spans).strip()
                if not txt:
                    continue
                # 页脚页码行：整行只是数字/罗马数字，且位于页面底部 → 丢掉
                lbox = line.get("bbox", bbox)
                if lbox[1] > ph * 0.90 and _is_page_number_line(txt):
                    continue
                mx = max((sp.get("size", 0) for sp in spans), default=0)
                lvl = _line_heading_level(txt, mx, body_size)
                if lvl:
                    cur_section = txt
                    if not outline_section:
                        page_sec = txt
                        section_path = [txt]
                    continue
                # 图注：单独记录"图 X-Y"标题，方便回填图号
                m = FIG_CAP_RE.search(txt)
                if m:
                    fig_caps_on_page.append((bbox[1], txt, m.group(1)))
                elements.append({
                    "kind": "text", "page": pno, "physical_page": physical,
                    "printed_page": printed, "section": page_sec, "section_path": section_path,
                    "text": txt, "bbox": bbox,
                })
                stats["text_blocks"] += 1

        # ---- 4) 回填：把"图 X-Y"编号绑定到本页 figure ----
        if fig_caps_on_page:
            for fig in [e for e in elements if e["kind"] == "figure" and e["page"] == pno and e.get("figure_id", "").startswith(f"p{pno+1}")]:
                fy0 = fig["bbox"][1]
                below = [c for c in fig_caps_on_page if c[0] >= fy0 - 2]
                if below:
                    below.sort(key=lambda c: c[0])
                    fig["figure_id"] = f"图 {below[0][2]}"
                    fig["text"] = f"{below[0][1]}：{fig['text']}"

    doc.close()

    # 保存图片描述缓存
    if do_caption and captions_cache:
        captions_file.write_text(json.dumps(captions_cache, ensure_ascii=False, indent=2), encoding="utf-8")

    # 按页内垂直顺序排序（读序）
    elements.sort(key=lambda e: (e["page"], e["bbox"][1], e["bbox"][0]))
    return elements, stats


# ---------------- 切块 ----------------
def chunk_elements(elements, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """结构感知切块：正文按段聚合，表格/图片各成一块。"""
    chunks = []
    cid = 0

    def emit(text, meta):
        nonlocal cid
        text = text.strip()
        if not text:
            return
        m = dict(meta)
        if "figure_ids" in m:
            m["figure_ids"] = sorted(m["figure_ids"])   # set → 可 JSON 序列化的 list
        cid += 1
        chunks.append({"id": f"c{cid:04d}", "text": text, "meta": m})

    def page_meta(e, kind):
        return {
            "type": kind,
            "page": e["page"] + 1,
            "physical_page": e.get("physical_page", e["page"] + 1),
            "printed_page": e.get("printed_page"),
            "section": e.get("section", ""),
            "section_path": e.get("section_path") or [],
        }

    # 先建 figure_id -> 索引，供正文回填引用
    fig_id_to_path = {}
    for e in elements:
        if e["kind"] == "figure":
            fig_id_to_path[e["figure_id"]] = e["image_path"]

    # 正文：按 (page, section) 聚合段落，超长再按 overlap 切
    buffer = ""
    buf_meta = None
    def flush():
        nonlocal buffer, buf_meta
        if buffer.strip():
            emit(buffer, buf_meta)
        buffer = ""
        buf_meta = None

    for e in elements:
        if e["kind"] != "text":
            continue
        refs = set()
        for m in FIG_CAP_RE.finditer(e["text"]):
            fid = f"图 {m.group(1)}"
            if fid in fig_id_to_path:
                refs.add(fig_id_to_path[fid])
        if buf_meta is None:
            buf_meta = {**page_meta(e, "text"), "figure_ids": set()}
        # 章节或页码变化 → 换块
        if (buf_meta["page"], buf_meta["section"]) != (e["page"] + 1, e["section"]):
            flush()
            buf_meta = {**page_meta(e, "text"), "figure_ids": set()}
        buf_meta["figure_ids"] |= set(refs)
        if buffer and len(buffer) + len(e["text"]) + 1 > chunk_size:
            emit(buffer, {**buf_meta, "figure_ids": sorted(buf_meta["figure_ids"])})
            buffer = buffer[-overlap:] + "\n" + e["text"]
            buf_meta["figure_ids"] = set(refs)
        else:
            buffer = (buffer + "\n" + e["text"]) if buffer else e["text"]
    flush()

    # 表格 / 图片：各成一块
    for e in elements:
        if e["kind"] == "table":
            emit(e["text"], {**page_meta(e, "table"), "table_caption": e.get("table_caption", "")})
        elif e["kind"] == "figure":
            emit(e["text"], {**page_meta(e, "figure"), "image_path": e["image_path"],
                             "figure_id": e["figure_id"]})

    return chunks


# ---------------- 向量化 ----------------
def embed_texts(client, texts, model=EMBED_MODEL, batch=EMBED_BATCH):
    """批量向量化，返回 (n, dim) float32 数组（已 L2 归一化）。"""
    vecs = []
    for i in range(0, len(texts), batch):
        group = texts[i:i + batch]
        resp = client.embeddings.create(model=model, input=group)
        for item in resp.data:
            vecs.append(np.asarray(item.embedding, dtype=np.float32))
    M = np.vstack(vecs)
    norms = np.linalg.norm(M, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return M / norms


def persist(chunks, embeddings, meta, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    np.save(out_dir / "embeddings.npy", embeddings)
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------- 检索 ----------------
def search(client, query, out_dir, top_k=TOP_K):
    chunks = json.loads((out_dir / "chunks.json").read_text(encoding="utf-8"))
    emb = np.load(out_dir / "embeddings.npy")
    qv = embed_texts(client, [query])[0]
    scores = emb @ qv
    order = np.argsort(-scores)[:top_k]
    print(f"\n🔍 查询：{query}\n")
    for rank, idx in enumerate(order, 1):
        c = chunks[idx]
        m = c["meta"]
        extra = ""
        if m["type"] == "figure":
            extra = f"  🖼️ 图片: {m.get('image_path')}"
        if m.get("figure_ids"):
            extra += f"  关联图: {', '.join(m['figure_ids'])}"
        pg = m.get("printed_page", m.get("page"))
        phy = m.get("physical_page", m.get("page"))
        print(f"#{rank}  相似度 {float(scores[idx]):.4f} | {m['type']} | 印刷第{pg}页(物理{phy}) | {m['section']}{extra}")
        print("   " + c["text"][:220].replace("\n", " / "))
        print()
    return scores[order]


# ---------------- 主流程 ----------------
def main():
    ap = argparse.ArgumentParser(description="结构感知 PDF 预处理入库 + 检索测试")
    ap.add_argument("--pdf", required=True, help="PDF 文件路径")
    ap.add_argument("--out", default="data", help="输出目录（默认 data/，相对脚本所在目录）")
    ap.add_argument("--max-pages", type=int, default=None, help="只处理前 N 页（用于快速测试）")
    ap.add_argument("--no-caption", action="store_true", help="跳过 Qwen-VL 图片描述（只解析+切块+向量化）")
    ap.add_argument("--query", default=None, help="不重建，仅对已建索引做一次检索")
    ap.add_argument("--top-k", type=int, default=TOP_K, help="检索返回条数")
    ap.add_argument("--keep-front-matter", action="store_true", help="全量构建时保留封面/目录等前置页（默认丢弃）")
    ap.add_argument("--page-offset", type=int, default=PAGE_OFFSET, help="取不到页脚时的兜底：印刷页=物理页-offset")
    args = ap.parse_args()

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = SCRIPT_DIR / out_dir

    client = get_client()

    # 仅检索模式
    if args.query:
        search(client, args.query, out_dir, args.top_k)
        return

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        sys.exit(f"❌ 找不到 PDF：{pdf_path}")

    t0 = time.time()
    print(f"📄 解析 PDF：{pdf_path}")
    elements, stats = parse_pdf(pdf_path, out_dir, args.max_pages,
                                do_caption=not args.no_caption,
                                keep_front_matter=args.keep_front_matter,
                                page_offset=args.page_offset)
    print(f"   元素统计：正文块 {stats['text_blocks']} | 表格 {stats['tables']} | 图片 {stats['figures']}"
          + (f" | 图片描述成功 {stats['caption_ok']}" if not args.no_caption else "（未做图片描述）")
          + f" | 跳过前置页 {stats.get('pages_skipped_front', 0)} / 目录页 {stats.get('pages_skipped_toc', 0)}")

    print("✂️  结构感知切块 ...")
    chunks = chunk_elements(elements)
    if not chunks:
        sys.exit("❌ 没有切出任何内容，请检查 PDF 是否有文本层或降低 MIN_FIG_AREA。")
    print(f"   共 {len(chunks)} 块（text/table/figure）")

    print(f"🔢 向量化（{EMBED_MODEL}）...")
    embeddings = embed_texts(client, [c["text"] for c in chunks])

    meta = {
        "pdf": str(pdf_path.name), "dim": int(embeddings.shape[1]),
        "count": int(embeddings.shape[0]), "chunk_size": CHUNK_SIZE,
        "models": {"embedding": EMBED_MODEL, "vision": VL_MODEL},
        "stats": stats, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    persist(chunks, embeddings, meta, out_dir)
    print(f"✅ 入库完成：{out_dir / 'chunks.json'} + {out_dir / 'embeddings.npy'} + {out_dir / 'meta.json'}")
    print(f"⏱️  耗时 {time.time() - t0:.1f}s，可直接执行：\n"
          f"   python build_index.py --pdf \"{args.pdf}\" --query \"你的问题\" --top-k 3")


if __name__ == "__main__":
    main()
