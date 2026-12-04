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
> **离线**把 PDF 建成索引，**在线**加载索引即可提问，回答**只依据检索到的原文**并标注引用来源。

## 一句话原理

```mermaid
flowchart LR
    subgraph 离线 build_index.py
      A[PDF 手册] --> B[PyMuPDF 解析]
      B --> C[表格→Markdown / 图片→Qwen-VL 描述]
      C --> D[结构感知切块]
      D --> E[text-embedding-v3 向量化]
      E --> F[(data/ 索引落盘)]
    end
    subgraph 在线 rag_demo.py
      F --> G[加载 data/]
      H[用户提问] --> I[向量化]
      G --> J[余弦检索 top-k]
      I --> J
      J --> K[拼接上下文 + 按需回图]
      K --> L[Qwen 生成 强制引用]
    end
```

## 为什么拆成两个脚本（面试可讲）

- **慢的留在离线**：121 页图文手册、100+ 张图逐张调视觉模型，预处理要 15~25 分钟，不能塞进 Web 请求里同步跑，否则界面会卡二十多分钟。
- **一次构建、反复问答**：索引落盘到 `data/`，之后每次启动秒开。
- **职责单一**：`build_index.py` = 处理引擎（解析/富化/切块/向量化/入库），`rag_assistant.py` = 交互壳（加载/检索/生成）。

## ✨ 功能特性

- 离线建索引，在线问答，启动秒开（不阻塞 UI）
- 结构感知：表格转 Markdown、图片用 Qwen-VL 生成中文描述后入索引，命中可**回原图**
- 回答强制标注 `[来源N]` + 页码/章节，可审计
- 手写整条 RAG 管线，每步可解释、可替换

## 🔧 为什么不用 LangChain / LlamaIndex

这里**手写整条管线**而非调用框架黑盒，是为了在面试里说清楚"每个组件在干什么、为什么这么选"——这是从"我用框架跑通了"升级到"我理解 RAG 每个环节"的关键。

## 管线各环节设计理由

| 环节 | 选择 | 为什么 |
| :--- | :--- | :--- |
| 解析 | PyMuPDF（fitz） | 能拿文本 + 表格 + 图片及其坐标，是"结构感知"的前提 |
| 切块 | 结构感知切块（700 字符 + 100 overlap） | 按章节边界切、表格不拆散；overlap 避免关键句被切断 |
| 向量模型 | DashScope `text-embedding-v3` | 语义相近 → 向量相近，把"文字匹配"升级成"语义匹配" |
| 向量库 | numpy 余弦相似度，落盘 `data/` | 生产可无缝换 FAISS / Chroma / Milvus / pgvector，接口一致 |
| 生成 | Qwen，`temperature=0` + 强制引用 | 只依据检索原文回答 + 标注 `[来源N]`，从机制上抑制幻觉 |

> ⚠️ 常识纠正：`temperature=0` 只让输出更**确定/可复现**，它**不防幻觉**。防幻觉靠的是「检索原文 + 强制标注引用」这套外部依据机制。

## 🚀 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置密钥（Windows 用 copy）
copy .env.example .env
#    填入你的 DASHSCOPE_API_KEY（真实密钥只写进 .env，已加入 .gitignore）

# 3. ① 离线建索引（只需一次；121 页约 15~25 分钟）
python build_index.py --pdf "C:/path/SG320HX-UCN-Ver25-202409.pdf" --out data

# 4. ② 启动在线问答（读 data/，秒开）
streamlit run rag_assistant.py
```

> 索引目录默认是脚本旁的 `data/`，可用环境变量 `RAG_DATA_DIR` 覆盖（`rag_assistant.py` 与 `build_index.py --out` 要指向同一个目录）。

## 🧪 检索质量自检（命令行，加载 data/ 索引）

```bash
python rag_assistant.py --eval
```

对几个固定问题跑 top-k 检索，逐条打印相似度 + 页码/章节，供人工判读。

## 🏗️ 结构感知预处理（真实图文手册 → 索引）

`build_index.py` 把"表格、图片、章节"都变成可检索内容：

```
解析(PyMuPDF) → 富化(表格→Markdown / 图片→Qwen-VL 描述) → 结构感知切块 → 向量化(text-embedding-v3) → 落盘 data/
```

```bash
# 完整构建（会调 qwen3-vl-plus 描述图片 + 向量化，121 页约 15~25 分钟）
python build_index.py --pdf "C:/path/SG320HX-UCN-Ver25-202409.pdf"

# 快速冒烟（只解析前 8 页、跳过图片描述，验证流程）
python build_index.py --pdf "C:/path/x.pdf" --max-pages 8 --no-caption

# 建完库后单次检索测试（不重新构建）
python build_index.py --pdf "C:/path/x.pdf" --query "逆变器如何接线" --top-k 3
```

输出到 `data/`：

- `data/images/`        抽出的真实图片（回答时"回图"给用户看接线图/尺寸图）
- `data/captions.json`  图片 → Qwen-VL 中文描述缓存（断点续跑）
- `data/chunks.json`    切块（text / table / figure 三类，带章节/页码/图片路径元数据）
- `data/embeddings.npy` 向量矩阵（float32，L2 归一化）
- `data/meta.json`      索引元信息

核心亮点：**图片也能被"检索"到**——抽图 → 用视觉模型 `qwen3-vl-plus` 生成中文描述 → 描述入向量库，命中后携带 `image_path` 把原图回给用户，解决"看图题"。

## 📁 项目结构

```
newenergy-rag/
├── rag_demo.py           # 在线问答 UI：加载 data/ 索引 + 检索 + 生成（含 --eval 自检）
├── build_index.py        # 离线处理引擎：解析→富化→切块→向量化→落盘 data/（含 --query 单次检索）
├── sample_docs/          # 示例语料（可选，供演示/文档）
├── data/                 # 构建产物（chunks.json + embeddings.npy + images/，已 .gitignore）
├── requirements.txt
├── .env.example          # 环境变量模板（占位符，不含真实密钥）
├── .gitignore
└── README.md
```
## 📄 License

MIT
