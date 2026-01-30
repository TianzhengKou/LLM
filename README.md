# RAG 智能助教（计算机专业课程）开源实现

本仓库实现了一套可本地部署的 **RAG（Retrieval-Augmented Generation）智能助教**，面向《计算机网络》《操作系统》等计算机专业课程资料的问答。

实现要点（对应论文描述）：
- 文档清洗 + **滑动窗口递归切分**（建议 `chunk_size≈512 tokens` / `overlap≈50 chars`）。
- **混合检索**：BM25 关键词检索 + BGE 中文向量检索（FAISS）。
- **Cross-Encoder 重排序**（如 `bge-reranker`）提升 TopK 精度。
- 基座 LLM：默认支持 **ChatGLM3-6B** / **Qwen**（Transformers 加载，支持 4bit 量化）。

> 论文中强调：混合检索 + 重排序能显著提升召回与生成质量，且 512 token 左右的切分粒度通常更优。（见论文“滑动窗口切分”“混合检索+重排序”“消融实验”部分）

---

## 1. 环境安装

建议 Python 3.10+。

```bash
pip install -r requirements.txt
```

如需 GPU + 4bit：
- 安装与 CUDA 匹配的 `torch`
- `bitsandbytes` 在不同平台支持程度不同（Windows 可能受限）

---

## 2. 快速开始

### 2.1 构建知识库（索引）

将教材/讲义/题库放到 `data/raw/`（支持 `.pdf/.docx/.txt/.md`），然后：

```bash
python -m rag_ta.build_index \
  --data_dir data/raw \
  --index_dir data/index \
  --embed_model BAAI/bge-large-zh-v1.5 \
  --chunk_size 512 \
  --chunk_overlap 50
```

### 2.2 命令行问答

```bash
python -m rag_ta.chat \
  --index_dir data/index \
  --llm_model THUDM/chatglm3-6b \
  --device cuda \
  --top_k 8 \
  --use_reranker
```

### 2.3 Web UI（Gradio）

```bash
python -m rag_ta.webapp \
  --index_dir data/index \
  --llm_model THUDM/chatglm3-6b \
  --device cuda
```

---

## 3. 目录结构

```
rag_ta_open_source/
  rag_ta/
    build_index.py      # 数据清洗、切分、向量化、BM25 & FAISS 索引落盘
    retriever.py        # Hybrid retriever + RRF 融合 + 可选 reranker
    llm.py              # ChatGLM/Qwen 推理封装（支持 4bit）
    prompts.py          # 严谨回答模板（“无依据则说无法回答”）
    chat.py             # CLI 交互
    webapp.py           # Gradio 前端
    docloaders.py       # PDF/DOCX/TXT 加载
    textsplitter.py     # 滑动窗口切分
    utils.py
  data/
    raw/                # 放你的原始资料
    index/              # 构建出的索引会放这里
  LICENSE
  requirements.txt
```

---

## 4. 开源与合规

- 默认 LICENSE：Apache-2.0（可按需改成 MIT）。
- 请确保你拥有教材/讲义/题库的使用与分发授权。
- 如果你要公开发布“索引数据”，建议只发布代码与构建脚本，不发布受版权保护的原文内容。

---

## 5. 复现论文的关键参数建议

- `chunk_size=512`、`chunk_overlap=50`
- `top_k`（初检）= 20；融合后取 `k_final`= 8
- `reranker_top_n` = 10
- Hybrid 融合：Reciprocal Rank Fusion（RRF），`k=60`

---

## 6. 参考

- BGE embedding / reranker：BAAI（智源）
- FAISS：Facebook AI Similarity Search
- ChatGLM/Qwen：Transformers 社区模型
