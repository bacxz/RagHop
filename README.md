# RagHop — 多跳推理医疗知识问答系统

基于 RAG（检索增强生成）的医疗领域智能问答系统，支持多跳推理、混合检索、LLM 重排序，提供 Gradio Web 界面。

## 项目架构

```
RagHop/
├── app.py                    # Gradio Web 界面（DocumentParser + KnowledgeBaseManager + MedicalRAGInterface）
├── config.py                 # 配置类（MedicalRAGConfig / RunConfig）
├── pdf_parsing.py            # PDF 解析（DoclingPDFParser）
├── text_splitter.py          # 医学文本分割（MedicalTextSplitter + MedicalTableSerializer）
├── ingestion.py              # 索引构建（BM25Ingestor + VectorDBIngestor + HybridIngestor）
├── retrieval.py              # 检索引擎（BM25 / Vector / Hybrid / MultiHop + LLMReranker）
├── questions_processing.py   # 问答管线（MedicalQuestionsProcessor + MedicalRAGPipeline）
├── prompts.py                # 提示词模板
├── rag.py                    # 多跳推理 RAG（ReasoningRAG）
├── main.py                   # CLI 入口
├── requirements.txt          # 依赖包
├── src/                      # 重构版子模块（pipeline 架构）
│   ├── pdf_parsing.py
│   ├── text_splitter.py
│   ├── ingestion.py
│   ├── retrieval.py
│   ├── prompts.py
│   ├── questions_processing.py
│   └── pipeline.py
└── 测试PDF/                  # 测试用 PDF 文件
```

## 核心功能

| # | 功能 | 说明 |
|---|------|------|
| 1 | Docling PDF 解析 | OCR（EasyOCR 中英文）+ 表格提取（TableFormer ACCURATE 模式） |
| 2 | 多格式文档支持 | PDF / MD / JSON / DOC / DOCX / TXT |
| 3 | 批量上传 | Gradio 多文件上传，批量解析与索引 |
| 4 | 知识库管理 | 创建 / 删除 / 重命名 / 文件管理，FAISS + BM25 双索引 |
| 5 | LLM 重排序 | combined_score = llm_weight × relevance + vector_weight × distance |
| 6 | 混合检索 | FAISS 向量检索 + BM25 关键词检索，合并去重 |
| 7 | 多跳推理 | 迭代检索+推理，最多 max_hops 轮补充信息缺口 |
| 8 | Gradio Web 界面 | 三个 Tab：知识库管理 / 智能问答 / 系统配置 |

## 完整数据处理流程

```
用户上传文档
    │
    ▼
① Docling 解析 → 提取文本 + 表格（Markdown 格式）
    │
    ▼
② MedicalTableSerializer 序列化表格 → 行级信息块
   "第N行: 列1: 值1, 列2: 值2"
    │
    ▼
③ MedicalTextSplitter 分块
   chunk_size=300, overlap=50
   分隔符优先级：\n\n\n > \n\n > 。 > ； > ，
    │
    ▼
④ 保存 chunks 为 JSON（documents/ 目录）
    │
    ▼
⑤ HybridIngestor 构建双索引
   ├─ VectorDBIngestor → 调用 Embedding API → FAISS 索引
   │   向量数 < 100 用 IndexFlatIP，否则用 IndexIVFFlat
   └─ BM25Ingestor → rank-bm25 → .pkl 文件
    │
    ▼
════════════ 索引构建完成 ════════════
    │
    ▼
用户提问
    │
    ▼
⑥ 问题分类 → LLM 判断类型（symptom / diagnosis / treatment / drug）
    │
    ▼
⑦ HybridRetriever 混合检索
   ├─ VectorRetriever → FAISS 向量相似度 Top-K
   └─ BM25Retriever → 关键词匹配 Top-K
   合并去重
    │
    ▼
⑧ LLMReranker 重排序（advanced / multi_hop 模式）
   LLM 打分 → combined_score = llm_weight × relevance + vector_weight × distance
    │
    ▼
⑨ 带上下文的 Prompt 模板 → LLM 生成回答（支持流式输出）
```

## 三种问答模式

| | standard | advanced | multi_hop |
|---|---|---|---|
| LLM 重排序 | - | Yes | Yes |
| 父文档检索 | - | Yes | Yes |
| 多跳推理 | - | - | Yes（max_hops=3） |
| Top-K | 5 | 10 | 10 |

## 快速启动

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

项目通过环境变量读取 API Key，支持 `.env` 文件：

```bash
# 必填：Embedding API（阿里云 DashScope）
EMBEDDING_API_KEY=sk-your-embedding-api-key
EMBEDDING_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

# 必填：LLM API（阿里云 DashScope）
LLM_API_KEY=sk-your-llm-api-key
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
```

> 如未设置环境变量，将回退到代码中的默认值。

### 3. 启动服务

```bash
python app.py
```

访问 http://localhost:7860

### 4. 使用流程

1. **📚 知识库管理** Tab → 创建知识库 → 上传文档
2. **💬 智能问答** Tab → 选择知识库和模式 → 输入问题 → 获得回答
3. **⚙️ 系统配置** Tab → 调整参数

## 优化历程

### 问题 1：API Key 硬编码（安全风险）

**现象**：`config.py` 中 5 处 API Key 明文写在代码中。

**修复**：新增 `_env(key, default)` 辅助函数，所有敏感配置改为 `os.environ.get()` 读取环境变量，保留原值为 fallback default。

涉及环境变量：`EMBEDDING_API_KEY`、`EMBEDDING_BASE_URL`、`LLM_API_KEY`、`LLM_BASE_URL`。

---

### 问题 2：src/prompts.py 三引号字符串中断（语法错误）

**现象**：4 处 `user_prompt` 的三引号字符串被错误拆分为多段，导致后续代码被当作裸 Python 执行，`src.pipeline` 模块完全无法导入。

**修复**：将每处 `user_prompt` 合并为完整的单段字符串。同时修复 `RerankingPrompt.RetrievalRankingMultipleBlocks` 的嵌套类前向引用问题（`List[RetrievalRankingSingleBlock]` → `List["RerankingPrompt.RetrievalRankingSingleBlock"]`）。

修复后模块导入测试从 7/8 提升到 9/9。

---

### 问题 3：test_upload.py 方法名过时

**现象**：测试代码调用 `upload_document()` 但实际方法名为 `upload_documents()`。

**修复**：更新测试代码为 `upload_documents([path], kb_name)`。

---

### 问题 4：Docling 默认后端内存崩溃（std::bad_alloc）

**现象**：解析 31 页纯文字 PDF（`新冠治疗方案.pdf`）时，第 12-31 页全部 `std::bad_alloc`，Docling 返回 `PARTIAL_SUCCESS`。用户 32GB 内存。

**根因**：Docling 默认的 `DoclingParseV2DocumentBackend`（C++ 实现）在预处理阶段对特定 PDF 触发内存分配异常，与物理内存总量无关，是 Docling 内部的 bug。同时默认配置对纯文字 PDF 也不必要地开启了 OCR + 表格提取，进一步加重内存负担。

**修复**：

| 项目 | 修改前 | 修改后 |
|------|--------|--------|
| PDF 后端 | `DoclingParseV2DocumentBackend`（C++） | `PyPdfiumDocumentBackend`（Python） |
| OCR | 默认开启 | 默认关闭（`enable_ocr=False`，仅扫描件需要开启） |
| 解析器实例 | 全局单例 `_docling_parser` | 每次解析创建独立 converter |
| 数据提取 | `export_to_dict()` → 遍历 `content` 键 | `export_to_markdown()` + `texts` 列表按页分组 |
| 状态处理 | 仅接受 `success` | 接受 `success` 和 `partial_success`，附带警告 |

> `PyPdfiumDocumentBackend` 是 Docling 官方支持的三个后端之一，对纯文字 PDF 解析速度快、内存占用低。需要 OCR 的扫描件 PDF 可通过 `enable_ocr=True` 参数开启。

修复后：31 页全部解析成功，17981 字符，0 错误。

---

### 问题 5：PyMuPDF 备选解析器虚假承诺

**现象**：`app.py` 中 Docling 导入失败时打印"将使用PyMuPDF代替"，但实际没有任何 fallback 实现，`_docling_parser` 保持 `None`，后续调用直接崩溃。

**修复**：去掉虚假 fallback 提示，改为抛出明确的 `ImportError`，告知用户安装 Docling。

---

### 问题 6：上传文档后索引未构建（问答返回 N/A）

**现象**：文档上传显示"解析成功"，但问答时检索不到任何内容，始终返回 N/A。

**根因**：`app.py` 的 `upload_documents` 调用 `self.pipeline.process_document()` 构建索引，但该方法：
1. 只接受 `.pdf` 文件，非 PDF 直接返回错误
2. 内部又重新调用旧版 `parse_pdf_file()` 解析，未复用已解析的数据
3. 异常被外层 try-except 吞掉，界面显示"解析成功"但索引实际为空

**修复**：
- `process_document` 新增 `parsed_data` 参数，支持接收已解析的数据
- 添加 `_convert_parsed_data()` 方法将 `DocumentParser` 的输出格式转换为管线期望的格式
- `app.py` 传入 `parsed_data` 复用解析结果，并显示索引构建的真实状态

---

## 技术栈

| 组件 | 技术 |
|------|------|
| PDF 解析 | Docling（PyPdfiumDocumentBackend） |
| OCR | EasyOCR（中英文，可选） |
| 表格提取 | TableFormer（ACCURATE 模式） |
| 文本分割 | RecursiveCharacterTextSplitter + 医学分隔符 |
| 向量索引 | FAISS（IndexFlatIP / IndexIVFFlat） |
| 关键词检索 | rank-bm25（BM25Okapi） |
| Embedding | 阿里云 DashScope Embedding API |
| LLM | 阿里云 DashScope 兼容 OpenAI API |
| Web 界面 | Gradio 4 |

## 已知遗留问题

| 优先级 | 问题 | 说明 |
|--------|------|------|
| 低 | 多跳推理两套重叠实现 | `retrieval.py` 的 `MultiHopRetriever` 和 `rag.py` 的 `ReasoningRAG` 功能重叠，建议合并 |
| 低 | 缺少数据清洗步骤 | Docling 解析后直接分块，无文本清洗（去噪、去重、格式统一） |
| 低 | 部分特殊 PDF 解析失败 | 格式异常的 PDF（如内部页数不一致）仍可能解析失败 |

## License

MIT
