<div align="center">

# 📚 企业知识库问答 · RAG

**基于检索增强生成（RAG）的企业内部文档问答系统**

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)]()
[![UI](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)]()
[![LLM](https://img.shields.io/badge/LLM-Qwen%20Plus-615ced)]()
[![Embedding](https://img.shields.io/badge/Embedding-text--embedding--v3-615ced)]()
[![License](https://img.shields.io/badge/License-MIT-green)]()

</div>

> 场景：光伏逆变器运维知识手册 —— 对应岗位「知识管理 / 文档处理」。
> 上传 PDF / Markdown / 文本即可提问，回答**只依据检索到的原文**并标注引用来源。

## 一句话原理

```mermaid
flowchart LR
    A[文档 PDF/MD/TXT] --> B[文本抽取]
    B --> C[切块 chunk 带 overlap]
    C --> D[向量化 embedding]
    D --> E[(向量库)]
    F[用户提问] --> G[向量化]
    G --> H[相似度检索 top-k]
    E --> H
    H --> I[拼接上下文]
    I --> J[Qwen 生成 强制引用]
    J --> K[答案 + 来源标注]
```

## ✨ 功能特性

- 支持 PDF / Markdown / TXT 文档上传
- 手写整条 RAG 管线，每步可解释、可替换
- 回答强制标注 `[来源N]`，只依据检索原文
- UI 实时展示命中的检索片段及相似度分数，结论可审计

## 🔧 为什么不用 LangChain / LlamaIndex

这里**手写整条管线**而非调用框架黑盒，是为了在面试里说清楚"每个组件在干什么、为什么这么选"——这是从"我用框架跑通了"升级到"我理解 RAG 每个环节"的关键。

## 管线各环节设计理由

| 环节 | 选择 | 为什么 |
| :--- | :--- | :--- |
| 切块 | 字符切块（500 字符）+ 80 字符 overlap | 块太大丢精度、太小丢上下文；overlap 避免关键句被切断 |
| 向量模型 | DashScope `text-embedding-v3` | 语义相近 → 向量相近，把"文字匹配"升级成"语义匹配" |
| 向量库 | numpy 余弦相似度（演示） | 生产可无缝换 FAISS / Chroma / Milvus / pgvector，接口一致 |
| 生成 | Qwen，`temperature=0` + 强制引用 | 只依据检索原文回答 + 标注 `[来源N]`，从机制上抑制幻觉 |

## 🚀 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置密钥（Windows 用 copy）
cp .env.example .env
#    填入你的 DASHSCOPE_API_KEY（真实密钥只写进 .env，已加入 .gitignore）

# 3. 启动界面
streamlit run rag_demo.py
```

启动后浏览器自动打开 `http://localhost:8501`，上传示例文档即可提问。

## 🧪 检索质量自检（命令行，离线可用）

```bash
python rag_demo.py --eval
```

用一组（问题 → 关键词）用例做粗粒度召回命中率评估。

## 📁 项目结构

```
newenergy-rag/
├── rag_demo.py           # 主程序：完整 RAG 管线 + Streamlit UI + --eval
├── sample_docs/
│   └── inverter_ops.md   # 示例语料：光伏逆变器运维知识手册
├── requirements.txt
├── .env.example          # 环境变量模板（占位符，不含真实密钥）
├── .gitignore
└── README.md
```
## 📄 License

MIT
