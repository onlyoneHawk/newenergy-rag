# -*- coding: utf-8 -*-
"""
企业知识库问答 (RAG) —— 手写管线版

一条清晰的 RAG 管线，每一步都可解释、可替换：
    文档加载 → 切块(chunk) → 向量化(embed) → 向量库 → 检索(top-k) → 生成(带引用)

设计原则（面试可展开）:
1. 不用 LangChain/LlamaIndex 的黑盒，把管线拆开自己写，清楚每一步在干什么。
2. 切块带 overlap，避免把关键句从中间切开导致上下文断裂。
3. 向量库用轻量 numpy 实现（余弦相似度），生产可换成 FAISS/Chroma/Milvus/pgvector。
4. 生成阶段强制「只依据检索结果 + 标注引用来源」，从机制上抑制幻觉。
5. 检索结果连同相似度分数一起展示，可审计、可评估。

关于长文档：大模型 Context 有限，读不下整本手册；RAG 的做法是「先向量化存库，
检索出相关段落再喂给模型」——相当于前端资源的「按需加载」。
"""

import argparse
import io
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-v3")
CHAT_MODEL = os.getenv("MODEL_NAME", "qwen-plus")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "80"))
TOP_K = int(os.getenv("TOP_K", "3"))
EMBED_BATCH = 10  # text-embedding-v3 单次最多 10 条

SAMPLE_DOC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_docs", "inverter_ops.md")


def _get_client() -> OpenAI:
    key = os.getenv("DASHSCOPE_API_KEY")
    if not key:
        raise RuntimeError("缺少 DASHSCOPE_API_KEY，请在 .env 中配置（见 .env.example）")
    return OpenAI(api_key=key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")


# ---------------------------------------------------------------------------
# 1. 文档加载（txt / md / pdf）
# ---------------------------------------------------------------------------
def extract_text(filename: str, data: bytes) -> str:
    ext = os.path.splitext(filename)[1].lower()
    if ext in (".txt", ".md", ".markdown"):
        return data.decode("utf-8", errors="ignore")
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            raise RuntimeError("处理 PDF 需要 pypdf，请先 pip install pypdf")
        reader = PdfReader(io.BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    raise ValueError(f"不支持的文件类型: {ext}（支持 .txt/.md/.pdf）")


# ---------------------------------------------------------------------------
# 2. 切块（带 overlap）
# ---------------------------------------------------------------------------
def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """按字符切块，相邻块之间保留 overlap 个字符。

    overlap 的作用：一句话如果刚好跨在切块边界上，会被切成两半、各自语义不完整；
    保留重叠能让这句完整地落在至少一个块里，检索时才不会丢上下文。
    """
    text = text.strip()
    if not text:
        return []
    chunks: List[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        chunks.append(text[start:end])
        if end == n:
            break
        start = end - overlap
    return chunks


# ---------------------------------------------------------------------------
# 3. 向量化（embedding）
# ---------------------------------------------------------------------------
def embed_texts(texts: List[str]) -> List[List[float]]:
    """用 embedding 模型把文本转成向量。这里用 DashScope 的 text-embedding-v3。"""
    client = _get_client()
    out: List[List[float]] = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = texts[i:i + EMBED_BATCH]
        resp = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        data = sorted(resp.data, key=lambda d: getattr(d, "index", 0))
        out.extend([d.embedding for d in data])
    return out


# ---------------------------------------------------------------------------
# 4. 向量库（numpy 余弦相似度，可替换成 FAISS/Chroma/Milvus）
# ---------------------------------------------------------------------------
class VectorStore:
    def __init__(self) -> None:
        self._chunks: List[str] = []
        self._matrix: Optional[np.ndarray] = None  # 每行一个向量，已 L2 归一化

    def add(self, chunks: List[str], vectors: List[List[float]]) -> None:
        self._chunks.extend(chunks)
        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        arr = arr / norms  # 归一化后，余弦相似度 = 点积
        self._matrix = arr if self._matrix is None else np.vstack([self._matrix, arr])

    def search(self, query_vec: List[float], top_k: int) -> List[Tuple[str, float]]:
        """返回 [(chunk_text, score), ...]，score 越大越相关。"""
        if self._matrix is None:
            return []
        q = np.asarray(query_vec, dtype=np.float32)
        qn = np.linalg.norm(q)
        q = q / (qn if qn else 1.0)
        scores = self._matrix @ q
        idx = np.argsort(-scores)[:top_k]
        return [(self._chunks[int(i)], float(scores[i])) for i in idx]

    def count(self) -> int:
        return len(self._chunks)


# ---------------------------------------------------------------------------
# 5. 检索 + 6. 生成（强制引用）
# ---------------------------------------------------------------------------
def retrieve(query: str, store: VectorStore, top_k: int = TOP_K) -> List[Tuple[str, float]]:
    qvec = embed_texts([query])[0]
    return store.search(qvec, top_k)


def generate_answer(question: str, retrieved: List[Tuple[str, float]]) -> str:
    if not retrieved:
        return "未检索到相关内容，请确认文档已加载或换一种问法。"
    context = "\n\n".join(f"[来源{i}] {chunk}" for i, (chunk, _) in enumerate(retrieved, 1))
    sys_msg = (
        "你是企业知识库助手。请只依据下面提供的【资料】回答问题：\n"
        "1. 资料里没有的信息，直接说『资料中未提及』，绝不编造。\n"
        "2. 回答中必须标注引用来源，如 [来源1]、[来源2]。\n"
        "3. 用中文、简洁、结构化地回答。"
    )
    client = _get_client()
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": f"【资料】\n{context}\n\n【问题】\n{question}"},
        ],
        temperature=0.0,
    )
    return resp.choices[0].message.content or ""


def build_index(filename: str, data: bytes) -> Tuple[VectorStore, Dict[str, Any]]:
    """完整建索引：加载 → 切块 → 向量化 → 入库，返回 (store, 统计信息)。"""
    text = extract_text(filename, data)
    chunks = chunk_text(text)
    if not chunks:
        raise ValueError("文档内容为空，无法建索引")
    vectors = embed_texts(chunks)
    store = VectorStore()
    store.add(chunks, vectors)
    stats = {
        "chars": len(text),
        "chunks": len(chunks),
        "chunk_size": CHUNK_SIZE,
        "overlap": CHUNK_OVERLAP,
        "embedding_dim": len(vectors[0]),
    }
    return store, stats


# ---------------------------------------------------------------------------
# 检索质量自检（命令行 --eval）
# ---------------------------------------------------------------------------
EVAL_CASES = [
    ("逆变器过温保护怎么处理？", ["过温", "散热", "通风"]),
    ("绝缘阻抗低是什么原因？", ["绝缘", "潮湿", "漏电"]),
    ("日常巡检要检查哪些内容？", ["巡检", "检查"]),
]


def cli_eval() -> None:
    print("== RAG 检索质量自检 ==")
    with open(SAMPLE_DOC, "rb") as f:
        store, stats = build_index(os.path.basename(SAMPLE_DOC), f.read())
    print(f"切块数: {stats['chunks']}，块大小: {stats['chunk_size']}，overlap: {stats['overlap']}")

    hits = 0
    for question, keywords in EVAL_CASES:
        top = retrieve(question, store, top_k=TOP_K)
        joined = " ".join(chunk for chunk, _ in top)
        ok = any(kw in joined for kw in keywords)
        hits += int(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {question} -> top{TOP_K} 命中关键词 {keywords}")

    print(f"命中率: {hits}/{len(EVAL_CASES)}")
    print("说明：这是用关键词命中做的粗粒度召回评估；生产上可用 RAGAS 的"
          "context_relevancy / faithfulness，或人工标注的 golden set 算 top-k 命中率。")


# ---------------------------------------------------------------------------
# Streamlit 界面
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="企业知识库问答 (RAG)", layout="wide")
    st.title("企业知识库问答 (RAG)")
    st.caption("文档 → 切块 → 向量化 → 检索 → 生成（带引用）")

    # 会话状态
    for key in ("store", "stats", "doc_name", "messages"):
        if key not in st.session_state:
            st.session_state[key] = [] if key == "messages" else None

    with st.sidebar:
        st.markdown("### 1. 加载文档")
        uploaded = st.file_uploader("上传 .txt / .md / .pdf", type=["txt", "md", "markdown", "pdf"])
        if st.button("加载示例文档（逆变器运维手册）"):
            try:
                with open(SAMPLE_DOC, "rb") as f:
                    store, stats = build_index(os.path.basename(SAMPLE_DOC), f.read())
                st.session_state["store"] = store
                st.session_state["stats"] = stats
                st.session_state["doc_name"] = os.path.basename(SAMPLE_DOC)
                st.session_state["messages"] = []
                st.success("示例文档已加载")
            except Exception as e:
                st.error(f"加载失败：{e}")

        if uploaded is not None and st.session_state.get("doc_name") != uploaded.name:
            try:
                store, stats = build_index(uploaded.name, uploaded.getvalue())
                st.session_state["store"] = store
                st.session_state["stats"] = stats
                st.session_state["doc_name"] = uploaded.name
                st.session_state["messages"] = []
            except Exception as e:
                st.error(f"加载失败：{e}")

        top_k = st.slider("检索条数 top_k", 1, 8, TOP_K)

        st.markdown("### 2. 索引状态")
        if st.session_state["stats"]:
            s = st.session_state["stats"]
            st.markdown(
                f"- 文档：`{st.session_state['doc_name']}`\n"
                f"- 切块数：{s['chunks']}\n"
                f"- 块大小 / overlap：{s['chunk_size']} / {s['overlap']}\n"
                f"- 向量维度：{s['embedding_dim']}"
            )
        else:
            st.info("尚未加载文档")

    # 聊天区
    for m in st.session_state["messages"]:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    question = st.chat_input("基于文档提问，例如：逆变器过温保护怎么处理？")
    if question:
        st.session_state["messages"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        store: Optional[VectorStore] = st.session_state["store"]
        if store is None:
            with st.chat_message("assistant"):
                st.markdown("请先在左侧加载文档。")
            st.session_state["messages"].append({"role": "assistant", "content": "请先在左侧加载文档。"})
        else:
            with st.chat_message("assistant"):
                with st.spinner("检索中……"):
                    try:
                        top = retrieve(question, store, top_k=top_k)
                        answer = generate_answer(question, top)
                    except Exception as e:
                        st.error(f"出错了：{e}")
                        st.stop()
                st.markdown(answer)
                with st.expander(f"查看检索到的 {len(top)} 个片段（含相似度分数，可审计）"):
                    for i, (chunk, score) in enumerate(top, 1):
                        st.markdown(f"**来源{i}**（score={score:.3f}）\n\n{chunk}")
            st.session_state["messages"].append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", action="store_true", help="运行检索质量自检后退出")
    args = parser.parse_args()
    if args.eval:
        cli_eval()
        sys.exit(0)
    main()
