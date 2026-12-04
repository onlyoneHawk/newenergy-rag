# -*- coding: utf-8 -*-
"""
企业知识库问答 (RAG) —— 在线加载版（方案 B：离线预处理 + 在线加载）

架构（面试可讲）:
    离线 build_index.py : PDF 解析 → 表格/图片富化 → 结构感知切块 → 向量化 → 落盘 data/
    在线 rag_assistant.py    : 读 data/ → 检索 top-k → 拼上下文 → 生成（强制引用）

为什么拆两个脚本（面试可展开）:
    1. 重型预处理（121 页 PDF、100+ 张图逐张调视觉模型）要 15~25 分钟，
       不适合塞进 Web 请求里同步跑，否则界面会卡二十多分钟；
    2. 预处理只做一次、落盘后可反复问答，启动秒开；
    3. 职责单一：build_index = 处理引擎，rag_demo = 交互壳。

运行前先建索引（只需一次）:
    python build_index.py --pdf "手册.pdf" --out data
再启动:
    streamlit run rag_assistant.py

设计要点:
- 向量库是轻量 numpy（余弦相似度），生产可换 FAISS/Chroma/Milvus；
- 生成阶段强制「只依据检索结果 + 标注引用来源」，从机制上抑制幻觉；
- 检索结果连同相似度、章节、页码、图片路径一起展示，可审计。
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

# 以脚本所在目录为准，避免从别的 cwd 启动时找不到 .env
SCRIPT_DIR = Path(__file__).resolve().parent
load_dotenv(SCRIPT_DIR / ".env")

# Windows 控制台默认 GBK，打印 PDF 里的 • 等字符会 UnicodeEncodeError；统一改 UTF-8
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-v3")
CHAT_MODEL = os.getenv("MODEL_NAME", "qwen-plus")
TOP_K = int(os.getenv("TOP_K", "3"))
# 离线索引目录（与 build_index.py 的 --out 对齐，默认 data/）
OUT_DIR = Path(os.getenv("RAG_DATA_DIR", str(SCRIPT_DIR / "data")))

# 歧义追问：手册里“接线/连接/布线步骤”有多类，问得太泛时先澄清，禁止把不同章节的步骤混装
CLARIFY_HINTS = ("接线", "连接", "布线")
# 注意：这里不再包含“通讯/通信”——单说“通讯”应触发 5.9(RS485) vs 5.10(PLC) 的歧义澄清
CLARIFY_QUALIFIERS = ("交流", "直流", "接地", "保护接地", "RS485", "PLC", "跟踪", "电源", "电池", "光伏", "电网", "机箱")

# 类型限定词 → 手册里的二级章节号（PDF 书签：5.5 保护接地 / 5.6 交流侧 / 5.7 直流侧 / 5.8 跟踪电源 / 5.9 RS485 / 5.10 PLC）
TYPE_GROUPS = {
    "交流": "5.6",
    "直流": "5.7",
    "接地": "5.5",
    "保护接地": "5.5",
    "跟踪": "5.8",
    "RS485": "5.9",
    "485": "5.9",
    "PLC": "5.10",
}
_SEC_NUM = re.compile(r"^\s*(\d+(?:\.\d+)*)")


def _target_prefixes(query: str) -> List[str]:
    """从问题里识别接线类型，返回要「组内补全」的二级章节号（如 5.6）。"""
    prefixes: List[str] = []
    for kw, prefix in TYPE_GROUPS.items():
        if kw in query and prefix not in prefixes:
            prefixes.append(prefix)
    return prefixes


def _get_client() -> OpenAI:
    key = os.getenv("DASHSCOPE_API_KEY")
    if not key:
        raise RuntimeError("缺少 DASHSCOPE_API_KEY，请在 .env 中配置（见 .env.example）")
    return OpenAI(api_key=key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")


# ---------------------------------------------------------------------------
# 1. 问题向量化（与 build_index 用同一个 embedding 模型，保证同一向量空间）
# ---------------------------------------------------------------------------
def embed_query(text: str) -> List[float]:
    resp = _get_client().embeddings.create(model=EMBEDDING_MODEL, input=[text])
    return resp.data[0].embedding


# ---------------------------------------------------------------------------
# 2. 只读向量库：从 data/ 加载，余弦相似度检索
# ---------------------------------------------------------------------------
class VectorStore:
    """从磁盘索引加载的只读向量库（texts + metas + 已 L2 归一化的矩阵）。"""

    def __init__(self, texts: List[str], metas: List[Dict[str, Any]], matrix: np.ndarray) -> None:
        self._texts = texts
        self._metas = metas
        self._matrix = matrix  # (n, dim) float32

    @classmethod
    def load(cls, out_dir: Path) -> "VectorStore":
        chunks = json.loads((out_dir / "chunks.json").read_text(encoding="utf-8"))
        matrix = np.load(out_dir / "embeddings.npy")
        texts = [c["text"] for c in chunks]
        metas = [c.get("meta", {}) for c in chunks]
        return cls(texts, metas, matrix)

    def search(self, query_vec: List[float], top_k: int) -> List[Tuple[str, Dict[str, Any], float]]:
        """返回 [(chunk_text, meta, score), ...]，score 越大越相关。"""
        if self._matrix is None or not self._texts:
            return []
        q = np.asarray(query_vec, dtype=np.float32)
        qn = np.linalg.norm(q) or 1.0
        q = q / qn  # 余弦相似度 = 归一化后点积
        scores = self._matrix @ q
        order = np.argsort(-scores)[:top_k]
        return [(self._texts[int(i)], self._metas[int(i)], float(scores[i])) for i in order]

    def chunks_by_prefixes(self, prefixes: List[str], limit: int = 60) -> List[Tuple[str, Dict[str, Any], float]]:
        """取某个二级章节（如 5.6）下的全部块，按印刷页排序；用于“组内补全”。"""
        if not prefixes:
            return []
        out: List[Tuple[str, Dict[str, Any], float]] = []
        for t, m in zip(self._texts, self._metas):
            mm = _SEC_NUM.match(str(m.get("section", "")))
            num = mm.group(1) if mm else ""
            if any(num == p or num.startswith(p + ".") for p in prefixes):
                out.append((t, m, 0.0))
        out.sort(key=lambda x: (x[1].get("printed_page") or x[1].get("page") or 0, 0))
        return out[:limit]

    def count(self) -> int:
        return len(self._texts)


def load_index(out_dir: Path) -> Tuple[Optional["VectorStore"], Dict[str, Any]]:
    """data/ 存在则加载；否则返回 (None, {})，由调用方提示先建索引。"""
    if not (out_dir / "chunks.json").exists() or not (out_dir / "embeddings.npy").exists():
        return None, {}
    store = VectorStore.load(out_dir)
    meta: Dict[str, Any] = {}
    p = out_dir / "meta.json"
    if p.exists():
        meta = json.loads(p.read_text(encoding="utf-8"))
    return store, meta


# ---------------------------------------------------------------------------
# 3. 检索 + 4. 生成（强制引用）
# ---------------------------------------------------------------------------
def retrieve(query: str, store: "VectorStore", top_k: int = TOP_K) -> List[Tuple[str, Dict[str, Any], float]]:
    return store.search(embed_query(query), top_k)


def _printed_page(meta: Dict[str, Any]) -> Any:
    """印刷页码优先；旧索引/取不到时退回物理页。"""
    v = meta.get("printed_page")
    return v if v is not None else meta.get("page", "?")


def _loc(meta: Dict[str, Any]) -> str:
    """把元数据拼成一行定位信息，用于引用标注/展示。"""
    kind = {"text": "正文", "table": "表格", "figure": "图示"}.get(str(meta.get("type", "")), str(meta.get("type", "")))
    parts = [f"第{_printed_page(meta)}页", str(meta.get("section", "")).strip(), kind]
    return "·".join(p for p in parts if p)


def _section_label(meta: Dict[str, Any]) -> str:
    """展示用：优先「二级 / 三级」标题（如 5.6 交流侧连接 / 5.6.3 接线步骤）。"""
    path = [str(p).strip() for p in (meta.get("section_path") or []) if str(p).strip()]
    if len(path) >= 3:
        return " / ".join(path[-2:])          # 二级 / 三级
    return str(meta.get("section", "")).strip() or (path[-1] if path else "未分节")


def find_ambiguous(query: str, top: List[Tuple[str, Dict[str, Any], float]]) -> List[Dict[str, str]]:
    """检索结果跨多个“连接类型”章节、且问题没有限定词 → 返回候选（带二级/三级标题），提示先澄清。

    这是「禁止混装」的第一道闸：问题不清就不硬答，而是反问。
    """
    if not any(k in query for k in CLARIFY_HINTS):
        return []
    if any(k in query for k in CLARIFY_QUALIFIERS):
        return []
    cands: List[Dict[str, str]] = []
    seen: List[str] = []
    for _, m, _ in top:
        sec = str(m.get("section", "")).strip()
        if sec and sec not in seen:
            seen.append(sec)
            cands.append({"section": sec, "label": _section_label(m)})
    return cands if len(cands) >= 2 else []


def generate_answer(question: str, retrieved: List[Tuple[str, Dict[str, Any], float]]) -> str:
    if not retrieved:
        return "未检索到相关内容，请确认索引已建好或换一种问法。"
    context = "\n\n".join(
        f"[来源{i}]（{_loc(m)}）\n{t}" for i, (t, m, _) in enumerate(retrieved, 1)
    )
    sys_msg = (
        "你是企业知识库助手。请只依据下面提供的【资料】回答问题：\n"
        "1. 资料里没有的信息，直接说『资料中未提及』，绝不编造。\n"
        "2. 回答中必须标注引用来源，如 [来源1]、[来源2]。\n"
        "3. 涉及操作步骤时，按 1./2./3. 分步列出；如果引用的资料带图示，在对应步骤后注明『见图：第X页』。\n"
        "4. 用中文、简洁、结构化地回答。\n"
        "5. 【禁止跨章节缝合】不同章节、不同连接类型的步骤，禁止合并成一个流程。"
        "若资料来自多个独立章节，必须分别列出、各自标注章节号，或直接说明『资料不足以确定是哪一类接线』。\n"
        "6. 出现『该步在[来源X]中明确为…』这类把不同来源拼成同一步骤的表述，视为错误，禁止使用。\n"
        "7. 若问题有歧义（如只说『接线步骤』但手册有多类接线），先反问用户要哪一类，不要猜。\n"
        "8. 引用必须与步骤一一对应：一个步骤只能来自同一章节的连续步骤，不得把不同来源的步骤拼成编号序列。\n"
        "9. 若资料集中在同一章节（同一类型接线），请按 1./2./3. 完整列出该章节的步骤，不要跳步或删减。"
    )
    resp = _get_client().chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": f"【资料】\n{context}\n\n【问题】\n{question}"},
        ],
        temperature=0.0,
    )
    return resp.choices[0].message.content or ""


# ---------------------------------------------------------------------------
# 检索质量自检（命令行 --eval，加载 data/ 索引）
# ---------------------------------------------------------------------------
EVAL_QUESTIONS = [
    "逆变器过温保护怎么处理？",
    "绝缘阻抗低是什么原因？",
    "日常巡检要检查哪些内容？",
]


def cli_eval() -> None:
    store, meta = load_index(OUT_DIR)
    if store is None:
        sys.exit(f"❌ 未找到索引：{OUT_DIR}，请先运行 python build_index.py --pdf <手册.pdf> --out data")
    print("== 检索自检（加载 data/ 索引，top-k 结果供人工判读）==")
    print(f"文档: {meta.get('pdf', '?')} | 切块: {meta.get('count', store.count())} | 维度: {meta.get('dim', '?')}")
    for q in EVAL_QUESTIONS:
        print(f"\n问题：{q}")
        for rank, (t, m, s) in enumerate(retrieve(q, store, TOP_K), 1):
            print(f"  #{rank} 相似度 {s:.4f} | {_loc(m)}")
            print("     " + t[:100].replace("\n", " / "))


# ---------------------------------------------------------------------------
# Streamlit 界面
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="企业知识库问答 (RAG)", layout="wide")
    st.title("企业知识库问答 (RAG)")
    st.caption("离线建索引 → 在线加载问答（读 data/，启动秒开）")

    if "store" not in st.session_state:
        st.session_state["store"], st.session_state["meta"] = load_index(OUT_DIR)
    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    store: Optional[VectorStore] = st.session_state["store"]
    meta: Dict[str, Any] = st.session_state["meta"]

    with st.sidebar:
        st.markdown("### 索引状态")
        if store is not None:
            st.markdown(
                f"- 文档：`{meta.get('pdf', '?')}`\n"
                f"- 切块数：{meta.get('count', store.count())}\n"
                f"- 向量维度：{meta.get('dim', '?')}\n"
                f"- 块大小：{meta.get('chunk_size', '?')}\n"
                f"- 构建时间：{meta.get('created', '?')}"
            )
        else:
            st.warning(
                f"未找到索引目录 `{OUT_DIR}`。\n\n"
                "请先离线建索引（只需一次）：\n\n"
                "`python build_index.py --pdf 手册.pdf --out data`"
            )

        if st.button("重新加载索引"):
            st.session_state["store"], st.session_state["meta"] = load_index(OUT_DIR)
            rerun = getattr(st, "rerun", None) or getattr(st, "experimental_rerun", None)
            if rerun:
                rerun()

        top_k = st.slider("检索条数 top_k", 1, 8, TOP_K)

    # 聊天区（历史消息：文字 + 当时的图示）
    for m in st.session_state["messages"]:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            for fig in m.get("figures", []):
                img_abs = OUT_DIR / fig["image_path"]
                if img_abs.exists():
                    st.image(str(img_abs), caption=fig.get("caption", ""))

    question = st.chat_input("基于文档提问，例如：逆变器过温保护怎么处理？")
    if question:
        st.session_state["messages"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        if st.session_state["store"] is None:
            msg = "请先离线建索引（运行 build_index.py），再刷新本页。"
            with st.chat_message("assistant"):
                st.markdown(msg)
            st.session_state["messages"].append({"role": "assistant", "content": msg})
            return

        with st.chat_message("assistant"):
            with st.spinner("检索中……"):
                try:
                    top = retrieve(question, st.session_state["store"], top_k=top_k)
                except Exception as e:
                    st.error(f"出错了：{e}")
                    st.stop()

            # 闸门：问题太泛、检索命中多类接线 → 先澄清，不硬答（禁止混装）
            candidates = find_ambiguous(question, top)
            if candidates:
                clarify = (
                    "这个问题在手册里对应**多类接线**，直接答容易把不同章节的步骤混在一起。"
                    "先确认你要哪一类，我再给完整步骤："
                )
                st.markdown(clarify)
                for c in candidates[:5]:
                    st.markdown(f"- **{c['label']}**")
                st.caption("也可以问得更具体，例如：交流侧接线步骤 / 保护接地步骤 / RS485 通讯接线。")
                st.session_state["messages"].append({"role": "assistant", "content": clarify})
                return

            # B：问题已明确接线类型 → 只在对应二级章节内补全，禁止跨组拼接
            context = top
            prefixes = _target_prefixes(question)
            if prefixes and any(h in question for h in CLARIFY_HINTS):
                group = st.session_state["store"].chunks_by_prefixes(prefixes)
                if len(group) >= 2:
                    context = group
                    st.caption(f"已锁定章节 {'、'.join(prefixes)}，只在该章节内补全步骤。")

            try:
                answer = generate_answer(question, context)
            except Exception as e:
                st.error(f"出错了：{e}")
                st.stop()

            st.markdown(answer)

            # 命中的图示直接贴在回答下方（不用点折叠面板）
            figs = []
            for chunk, m, score in context:
                if m.get("type") == "figure" and m.get("image_path"):
                    img_abs = OUT_DIR / str(m["image_path"])
                    if img_abs.exists():
                        caption = f"第{_printed_page(m)}页 · {str(m.get('section', '')).strip()}"
                        st.image(str(img_abs), caption=caption)
                        figs.append({"image_path": str(m["image_path"]), "caption": caption})

            with st.expander(f"查看使用的 {len(context)} 个片段（含相似度，可审计）", expanded=True):
                for i, (chunk, m, score) in enumerate(context, 1):
                    st.markdown(f"**来源{i}**（score={score:.3f} · {_loc(m)}）\n\n{chunk}")

            st.session_state["messages"].append({"role": "assistant", "content": answer, "figures": figs})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", action="store_true", help="加载 data/ 索引做检索自检后退出")
    args = parser.parse_args()
    if args.eval:
        cli_eval()
        sys.exit(0)
    main()
