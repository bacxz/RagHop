import os
import json
import shutil
import argparse
from pathlib import Path
from typing import List, Optional, Union
import gradio as gr
from config import MedicalRAGConfig, RunConfig, medical_standard_config, medical_advanced_config, medical_multi_hop_config
from questions_processing import MedicalRAGPipeline, MedicalQuestionsProcessor


class DocumentParser:
    """使用Docling进行文档解析，支持PDF表格提取和OCR识别"""
    
    _docling_initialized = False
    
    @classmethod
    def _create_converter(cls, enable_ocr: bool = False):
        """创建Docling转换器，使用pypdfium2轻量后端以避免内存问题"""
        import os
        os.environ.setdefault("HUGGINGFACE_ENDPOINT", "https://hf-mirror.com")
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        
        from docling.document_converter import DocumentConverter
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.datamodel.base_models import InputFormat
        from docling.document_converter import PdfFormatOption
        from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
        
        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = enable_ocr
        pipeline_options.do_table_structure = True
        
        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=pipeline_options,
                    backend=PyPdfiumDocumentBackend
                )
            }
        )
        return converter
    
    @staticmethod
    def parse_pdf(file_path: Path, enable_ocr: bool = False) -> dict:
        """解析PDF文件，默认关闭OCR以节省内存。
        
        Args:
            file_path: PDF文件路径
            enable_ocr: 是否启用OCR，仅对扫描件PDF需要开启
        """
        converter = DocumentParser._create_converter(enable_ocr=enable_ocr)
        
        conv_result = converter.convert(str(file_path))
        
        status = conv_result.status.value
        if status in ("success", "partial_success"):
            # 使用 Markdown 导出获取完整文本（最稳定）
            full_text = conv_result.document.export_to_markdown()
            
            # 按页提取文本：从 texts 列表中按 prov 分组
            pages_dict = {}
            for text_item in conv_result.document.texts:
                text = getattr(text_item, 'text', '').strip()
                if not text:
                    continue
                # prov 是 provenance 列表，取第一个的 page_no
                provs = getattr(text_item, 'prov', [])
                page_no = provs[0].page_no if provs else 0
                pages_dict.setdefault(page_no, []).append(text)
            
            pages = []
            for page_no in sorted(pages_dict.keys()):
                page_text = '\n'.join(pages_dict[page_no])
                pages.append({"page": page_no, "text": page_text})
            
            # 提取表格
            tables = []
            for table in conv_result.document.tables:
                table_text = DocumentParser._table_to_text_v2(table)
                if table_text:
                    tables.append(table_text)

            result = {
                "pages": pages,
                "full_text": full_text,
                "tables": tables,
                "parser": "Docling",
                "has_ocr": enable_ocr,
                "has_tables": len(tables) > 0
            }
            if status == "partial_success" and conv_result.errors:
                failed_pages = [e.error_message for e in conv_result.errors]
                result["warnings"] = f"部分页面解析失败（共{len(failed_pages)}页），已提取可解析内容。"
            return result

        raise ValueError(f"Docling解析失败: {conv_result.errors}")
    
    @staticmethod
    def _table_to_text(table_data: dict) -> str:
        try:
            rows = []
            for row in table_data.get('data', {}).get('grid', []):
                row_text = [cell.get('text', '') for cell in row]
                rows.append('\t'.join(row_text))
            return '\n'.join(rows)
        except Exception:
            return ""
    
    @staticmethod
    def _table_to_text_v2(table_obj) -> str:
        """从Docling v2表格对象提取文本"""
        try:
            # 尝试导出为 Markdown 格式
            if hasattr(table_obj, 'export_to_markdown'):
                return table_obj.export_to_markdown()
            # 尝试从 grid 提取
            if hasattr(table_obj, 'data') and hasattr(table_obj.data, 'grid'):
                rows = []
                for row in table_obj.data.grid:
                    row_text = [cell.text if hasattr(cell, 'text') else str(cell) for cell in row]
                    rows.append('\t'.join(row_text))
                return '\n'.join(rows)
            return str(table_obj)
        except Exception:
            return ""
    
    @staticmethod
    def parse_markdown(file_path: Path) -> dict:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        lines = content.split('\n')
        pages = []
        current_page = []
        page_num = 1
        
        for line in lines:
            if line.startswith('#') and current_page:
                pages.append({
                    "page": page_num,
                    "text": '\n'.join(current_page)
                })
                page_num += 1
                current_page = []
            current_page.append(line)
        
        if current_page:
            pages.append({
                "page": page_num,
                "text": '\n'.join(current_page)
            })
        
        if not pages:
            pages.append({"page": 1, "text": content})
        
        return {
            "pages": pages,
            "full_text": content,
            "parser": "TextReader"
        }
    
    @staticmethod
    def parse_json(file_path: Path) -> dict:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if isinstance(data, dict):
            text_content = json.dumps(data, ensure_ascii=False, indent=2)
        elif isinstance(data, list):
            text_content = '\n'.join([
                json.dumps(item, ensure_ascii=False, indent=2) if isinstance(item, dict) else str(item)
                for item in data
            ])
        else:
            text_content = str(data)
        
        return {
            "pages": [{"page": 1, "text": text_content}],
            "full_text": text_content,
            "original_data": data,
            "parser": "JSONParser"
        }
    
    @staticmethod
    def parse_doc(file_path: Path) -> dict:
        try:
            from docx import Document
            doc = Document(str(file_path))
            
            paragraphs = []
            for para in doc.paragraphs:
                if para.text.strip():
                    paragraphs.append(para.text)
            
            tables = []
            for table in doc.tables:
                table_rows = []
                for row in table.rows:
                    row_text = [cell.text for cell in row.cells]
                    table_rows.append('\t'.join(row_text))
                tables.append('\n'.join(table_rows))
            
            full_text = '\n\n'.join(paragraphs)
            if tables:
                full_text += '\n\n--- 表格内容 ---\n' + '\n\n'.join(tables)
            
            lines = full_text.split('\n')
            pages = []
            current_page = []
            page_num = 1
            
            for line in lines:
                if line.startswith('#') and current_page:
                    pages.append({
                        "page": page_num,
                        "text": '\n'.join(current_page)
                    })
                    page_num += 1
                    current_page = []
                current_page.append(line)
            
            if current_page:
                pages.append({
                    "page": page_num,
                    "text": '\n'.join(current_page)
                })
            
            if not pages:
                pages.append({"page": 1, "text": full_text})
            
            return {
                "pages": pages,
                "full_text": full_text,
                "tables": tables,
                "parser": "python-docx"
            }
        except ImportError:
            return {
                "pages": [{"page": 1, "text": "无法解析.doc文件，请安装python-docx库"}],
                "full_text": "缺少python-docx库",
                "parser": "Error"
            }
    
    @staticmethod
    def parse_document(file_path: Path) -> dict:
        suffix = file_path.suffix.lower()
        
        if suffix == '.pdf':
            return DocumentParser.parse_pdf(file_path)
        elif suffix == '.md' or suffix == '.markdown':
            return DocumentParser.parse_markdown(file_path)
        elif suffix == '.json':
            return DocumentParser.parse_json(file_path)
        elif suffix == '.doc' or suffix == '.docx':
            return DocumentParser.parse_doc(file_path)
        elif suffix == '.txt':
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            return {
                "pages": [{"page": 1, "text": content}],
                "full_text": content,
                "parser": "TextReader"
            }
        else:
            raise ValueError(f"不支持的文件格式: {suffix}")


class KnowledgeBaseManager:
    """知识库管理器"""
    
    def __init__(self, kb_base_dir: str = "./knowledge_bases"):
        self.kb_base_dir = Path(kb_base_dir)
        self.kb_base_dir.mkdir(parents=True, exist_ok=True)
    
    def get_all_knowledge_bases(self) -> List[str]:
        """获取所有知识库名称列表"""
        kb_list = []
        if self.kb_base_dir.exists():
            for item in self.kb_base_dir.iterdir():
                if item.is_dir():
                    kb_list.append(item.name)
        return sorted(kb_list)
    
    def get_kb_info(self, kb_name: str) -> dict:
        """获取知识库详细信息"""
        kb_path = self.kb_base_dir / kb_name
        if not kb_path.exists():
            return {}
        
        docs_dir = kb_path / "documents"
        doc_count = len(list(docs_dir.glob("*.json"))) if docs_dir.exists() else 0
        
        try:
            import datetime
            stat = kb_path.stat()
            created = datetime.datetime.fromtimestamp(stat.st_ctime).strftime("%Y-%m-%d %H:%M")
        except:
            created = "未知"
        
        return {
            "name": kb_name,
            "document_count": doc_count,
            "created": created
        }
    
    def create_knowledge_base(self, kb_name: str) -> dict:
        """创建新知识库"""
        if not kb_name or not kb_name.strip():
            return {"success": False, "message": "知识库名称不能为空"}
        
        kb_path = self.kb_base_dir / kb_name.strip()
        
        if kb_path.exists():
            return {"success": False, "message": f"知识库 '{kb_name}' 已存在"}
        
        try:
            kb_path.mkdir(parents=True, exist_ok=True)
            (kb_path / "documents").mkdir(exist_ok=True)
            (kb_path / "vector_dbs").mkdir(exist_ok=True)
            (kb_path / "bm25_dbs").mkdir(exist_ok=True)
            
            return {
                "success": True,
                "message": f"知识库 '{kb_name}' 创建成功",
                "kb_name": kb_name
            }
        except Exception as e:
            return {"success": False, "message": f"创建失败: {str(e)}"}
    
    def delete_knowledge_base(self, kb_name: str) -> dict:
        """删除知识库"""
        if not kb_name:
            return {"success": False, "message": "请选择要删除的知识库"}
        
        kb_path = self.kb_base_dir / kb_name
        
        if not kb_path.exists():
            return {"success": False, "message": f"知识库 '{kb_name}' 不存在"}
        
        try:
            shutil.rmtree(kb_path)
            return {
                "success": True,
                "message": f"知识库 '{kb_name}' 已删除，包含的所有文件已移除"
            }
        except Exception as e:
            return {"success": False, "message": f"删除失败: {str(e)}"}
    
    def rename_knowledge_base(self, old_name: str, new_name: str) -> dict:
        """重命名知识库"""
        if not old_name or not new_name:
            return {"success": False, "message": "旧名称和新名称都不能为空"}
        
        old_path = self.kb_base_dir / old_name
        new_path = self.kb_base_dir / new_name
        
        if not old_path.exists():
            return {"success": False, "message": f"知识库 '{old_name}' 不存在"}
        
        if new_path.exists():
            return {"success": False, "message": f"知识库 '{new_name}' 已存在"}
        
        try:
            old_path.rename(new_path)
            return {
                "success": True,
                "message": f"知识库 '{old_name}' 已重命名为 '{new_name}'",
                "new_name": new_name
            }
        except Exception as e:
            return {"success": False, "message": f"重命名失败: {str(e)}"}
    
    def get_kb_files(self, kb_name: str) -> List[str]:
        """获取知识库中的文件名列表"""
        kb_path = self.kb_base_dir / kb_name / "documents"
        
        if not kb_path.exists():
            return []
        
        files = []
        for json_file in kb_path.glob("*.json"):
            files.append(json_file.stem)
        
        return sorted(files)
    
    def get_file_info(self, kb_name: str, file_name: str) -> dict:
        """获取文件详细信息"""
        file_path = self.kb_base_dir / kb_name / "documents" / f"{file_name}.json"
        
        if not file_path.exists():
            return {}
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            content = data.get("content", {})
            pages = content.get("pages", [])
            chunks = content.get("chunks", [])
            
            size = file_path.stat().st_size
            if size < 1024:
                size_str = f"{size} B"
            elif size < 1024 * 1024:
                size_str = f"{size / 1024:.1f} KB"
            else:
                size_str = f"{size / (1024 * 1024):.1f} MB"
            
            return {
                "name": file_name,
                "pages": len(pages),
                "chunks": len(chunks),
                "tables": len(data.get("tables", [])),
                "size": size_str
            }
        except Exception:
            return {
                "name": file_name,
                "pages": 0,
                "chunks": 0,
                "tables": 0,
                "size": "未知",
                "error": True
            }
    
    def delete_file(self, kb_name: str, file_name: str) -> dict:
        """删除知识库中的文件"""
        if not kb_name or not file_name:
            return {"success": False, "message": "知识库名称和文件名不能为空"}
        
        file_path = self.kb_base_dir / kb_name / "documents" / f"{file_name}.json"
        
        if not file_path.exists():
            return {"success": False, "message": f"文件 '{file_name}' 不存在"}
        
        try:
            file_path.unlink()
            return {
                "success": True,
                "message": f"文件 '{file_name}' 已删除"
            }
        except Exception as e:
            return {"success": False, "message": f"删除失败: {str(e)}"}


class MedicalRAGInterface:
    def __init__(self, kb_base_dir: str = "./knowledge_bases"):
        self.kb_base_dir = Path(kb_base_dir)
        self.kb_base_dir.mkdir(parents=True, exist_ok=True)

        self.config = MedicalRAGConfig()
        self.run_config = RunConfig()
        self.pipeline = None
        self.current_kb = None
        self.kb_manager = KnowledgeBaseManager(str(self.kb_base_dir))

    def initialize_pipeline(self, kb_name: str, config_mode: str = "standard"):
        config_map = {
            "standard": medical_standard_config,
            "advanced": medical_advanced_config,
            "multi_hop": medical_multi_hop_config
        }

        self.run_config = config_map.get(config_mode, medical_standard_config)
        self.config = MedicalRAGConfig(
            llm_reranking=self.run_config.llm_reranking,
            parent_document_retrieval=self.run_config.parent_document_retrieval,
            llm_reranking_sample_size=self.run_config.llm_reranking_sample_size,
            top_n_retrieval=self.run_config.top_n_retrieval,
            max_hops=self.run_config.max_hops
        )

        self.pipeline = MedicalRAGPipeline(
            kb_base_dir=self.kb_base_dir,
            config=self.config,
            run_config=self.run_config
        )
        self.current_kb = kb_name

        kb_dir = self.kb_base_dir / kb_name
        if kb_dir.exists():
            return f"已加载知识库: {kb_name} (配置模式: {config_mode})"
        else:
            return f"知识库 {kb_name} 不存在，请先上传文档"

    def upload_documents(self, file_paths: List[str], kb_name: str):
        if not file_paths:
            return "❌ 请选择要上传的文件"

        if not kb_name:
            return "❌ 请选择知识库"

        if not kb_name.strip():
            return "❌ 请选择知识库"

        supported_formats = ['.pdf', '.md', '.markdown', '.json', '.doc', '.docx', '.txt']
        results = []
        total_files = len(file_paths)
        
        try:
            if not self.pipeline:
                self.initialize_pipeline(kb_name)
            
            for i, file_path in enumerate(file_paths):
                file_path_obj = Path(file_path)
                suffix = file_path_obj.suffix.lower()
                
                if suffix not in supported_formats:
                    results.append(f"⚠️ {file_path_obj.name}: 不支持的文件格式 {suffix}")
                    continue
                
                try:
                    doc_data = DocumentParser.parse_document(file_path_obj)
                    parser_name = doc_data.get("parser", "Unknown")
                    has_tables = doc_data.get("has_tables", False)
                    
                    if self.pipeline:
                        process_result = self.pipeline.process_document(
                            Path(file_path), kb_name, parsed_data=doc_data
                        )
                        # 如果索引构建失败，显示警告
                        if not process_result.startswith("✅"):
                            results.append(f"⚠️ {file_path_obj.name}: 解析成功但索引构建失败 - {process_result}")
                            continue
                    
                    pages_count = len(doc_data.get("pages", []))
                    table_info = f", 检测到 {len(doc_data.get('tables', []))} 个表格" if has_tables else ""
                    results.append(f"✅ {file_path_obj.name}: 解析成功 ({pages_count} 页, 解析器: {parser_name}{table_info})")
                    
                except Exception as e:
                    results.append(f"❌ {file_path_obj.name}: 处理失败 - {str(e)}")
            
            success_count = sum(1 for r in results if r.startswith("✅"))
            return f"处理完成！\n成功: {success_count}/{total_files}\n\n" + "\n".join(results)
            
        except Exception as e:
            import traceback
            error_msg = f"❌ 处理失败: {str(e)}\n\n详细信息: {traceback.format_exc()}"
            print(f"Upload error:\n{traceback.format_exc()}")
            return error_msg

    def answer_question(self, question: str, kb_name: str, config_mode: str = "standard"):
        if not question:
            return "请输入问题", "", ""

        if not kb_name:
            return "请选择知识库", "", ""

        init_result = self.initialize_pipeline(kb_name, config_mode)

        result = self.pipeline.answer_question(question, kb_name)

        answer = result.get("final_answer", result.get("answer", "无法生成回答"))
        reasoning = result.get("step_by_step_analysis", result.get("reasoning_process", ""))
        pages = result.get("relevant_pages", [])

        pages_str = ", ".join([str(p) for p in pages]) if pages else "无"

        return answer, reasoning, f"引用页码: {pages_str}"

    def stream_answer(self, question: str, kb_name: str, config_mode: str = "standard"):
        if not question or not kb_name:
            yield "请输入问题和选择知识库", "", ""
            return

        self.initialize_pipeline(kb_name, config_mode)

        for update in self.pipeline.stream_answer(question, kb_name):
            status = update.get("status", "")
            answer = update.get("answer", "")
            reasoning = update.get("reasoning", "")
            pages = update.get("pages", [])

            pages_str = ", ".join([str(p) for p in pages]) if pages else ""

            yield answer or status, reasoning, f"引用页码: {pages_str}"

    def get_kb_list(self) -> List[str]:
        return self.kb_manager.get_all_knowledge_bases()


def create_interface():
    interface = MedicalRAGInterface()
    kb_manager = interface.kb_manager
    
    def refresh_kb_list():
        return gr.update(choices=kb_manager.get_all_knowledge_bases())
    
    def get_kb_files_list(kb_name):
        if not kb_name:
            return gr.update(choices=[])
        files = kb_manager.get_kb_files(kb_name)
        return gr.update(choices=files)
    
    def get_file_display_info(kb_name, file_name):
        if not kb_name or not file_name:
            return ""
        info = kb_manager.get_file_info(kb_name, file_name)
        if info:
            return f"📄 {info.get('name', '')}\n📑 页数: {info.get('pages', 0)}\n📦 块数: {info.get('chunks', 0)}\n📏 大小: {info.get('size', '未知')}"
        return ""
    
    def create_kb(new_kb_name):
        result = kb_manager.create_knowledge_base(new_kb_name)
        if result["success"]:
            return result["message"], refresh_kb_list(), ""
        return result["message"], gr.update(), ""
    
    def delete_kb(kb_name, confirm_text):
        if not kb_name:
            return "请选择要删除的知识库", gr.update(), gr.update(choices=[])
        if not confirm_text or confirm_text != "确认删除":
            return "请在确认框中输入 '确认删除' 以删除", gr.update(), gr.update()
        result = kb_manager.delete_knowledge_base(kb_name)
        if result["success"]:
            return result["message"], refresh_kb_list(), gr.update(choices=[])
        return result["message"], gr.update(), gr.update()
    
    def rename_kb(old_name, new_name):
        result = kb_manager.rename_knowledge_base(old_name, new_name)
        if result["success"]:
            return result["message"], refresh_kb_list(), "", result["new_name"]
        return result["message"], gr.update(), "", old_name
    
    def delete_file(kb_name, file_name):
        if not file_name:
            return "请选择要删除的文件", gr.update(choices=kb_manager.get_kb_files(kb_name)), ""
        result = kb_manager.delete_file(kb_name, file_name)
        return result["message"], gr.update(choices=kb_manager.get_kb_files(kb_name)), ""

    with gr.Blocks(title="医疗领域RAG系统") as demo:
        gr.Markdown("""
        # 🏥 医疗领域智能问答系统

        基于竞赛方案优化的医疗垂直领域RAG系统，支持：
        - **Docling解析** (PDF表格提取 + OCR识别)
        - **多格式支持** (PDF/Markdown/JSON/DOC/TXT)
        - **批量上传** (支持同时上传多个文件)
        - **知识库管理** (增删改查)
        - **LLM重排序** (LLM Reranking)
        - **混合检索** (向量 + BM25)
        - **多跳推理** (Multi-hop Reasoning)
        """)

        with gr.Tab("📚 知识库管理"):
            
            # 1. 上传文档（最上面）
            gr.Markdown("## 📤 上传文档到知识库")
            with gr.Row():
                upload_kb_dropdown = gr.Dropdown(
                    label="选择知识库",
                    choices=[],
                    interactive=True
                )
                refresh_upload_kb_btn = gr.Button("🔄 刷新知识库列表", size="sm")
            
            with gr.Row():
                upload_config_mode = gr.Dropdown(
                    choices=["standard", "advanced", "multi_hop"],
                    value="standard",
                    label="配置模式"
                )
            
            with gr.Row():
                upload_file_input = gr.File(
                    label="上传文档（支持多选）",
                    file_count="multiple",
                    file_types=[".pdf", ".md", ".markdown", ".json", ".doc", ".docx", ".txt"]
                )
                upload_btn = gr.Button("📤 上传并处理", variant="primary", size="lg")
            
            upload_result = gr.Textbox(label="处理结果", lines=5)
            
            gr.Markdown("---")
            
            # 2. 创建和删除知识库（中间）
            gr.Markdown("## ➕ 创建与删除知识库")
            
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 创建新知识库")
                    new_kb_input = gr.Textbox(label="新知识库名称", placeholder="输入名称")
                    create_kb_btn = gr.Button("➕ 创建知识库", variant="primary")
                    create_kb_result = gr.Textbox(label="创建结果", interactive=False, lines=2)
                
                with gr.Column(scale=1):
                    gr.Markdown("### 删除知识库")
                    gr.Markdown("⚠️ **警告：删除知识库将同时删除内部所有文件，此操作不可恢复！**")
                    delete_kb_dropdown = gr.Dropdown(
                        label="选择要删除的知识库",
                        choices=[],
                        interactive=True
                    )
                    delete_confirm_input = gr.Textbox(
                        label="二次确认：请输入 '确认删除'",
                        placeholder="输入 '确认删除' 以确认"
                    )
                    delete_kb_btn = gr.Button("🗑️ 删除知识库", variant="stop")
                    delete_kb_result = gr.Textbox(label="删除结果", interactive=False, lines=2)
            
            gr.Markdown("---")
            
            # 3. 重命名和文件管理（最下边）
            gr.Markdown("## 📝 知识库管理")
            
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 重命名知识库")
                    rename_old_dropdown = gr.Dropdown(
                        label="选择要重命名的知识库",
                        choices=[],
                        interactive=True
                    )
                    rename_new_input = gr.Textbox(label="新名称", placeholder="输入新名称")
                    rename_kb_btn = gr.Button("✏️ 重命名", variant="secondary")
                    rename_kb_result = gr.Textbox(label="重命名结果", interactive=False, lines=2)
                
                with gr.Column(scale=1):
                    gr.Markdown("### 知识库文件管理")
                    file_kb_dropdown = gr.Dropdown(
                        label="选择知识库",
                        choices=[],
                        interactive=True
                    )
                    file_dropdown = gr.Dropdown(
                        label="选择文件",
                        choices=[],
                        interactive=True
                    )
                    file_info = gr.Textbox(label="文件信息", interactive=False, lines=5)
                    with gr.Row():
                        delete_file_btn = gr.Button("🗑️ 删除文件", variant="stop")
                        refresh_files_btn = gr.Button("🔄 刷新", size="sm")
                    file_operation_result = gr.Textbox(label="操作结果", interactive=False, lines=2)

        with gr.Tab("💬 智能问答"):
            with gr.Row():
                qa_kb_dropdown = gr.Dropdown(
                    choices=interface.get_kb_list(),
                    label="选择知识库",
                    interactive=True
                )
                refresh_qa_kb_btn = gr.Button("🔄 刷新", size="sm")

            refresh_qa_kb_btn.click(
                lambda: gr.update(choices=interface.get_kb_list()),
                outputs=[qa_kb_dropdown]
            )

            with gr.Row():
                question_config = gr.Dropdown(
                    choices=["standard", "advanced", "multi_hop"],
                    value="standard",
                    label="问答配置模式"
                )

            question_input = gr.Textbox(
                label="输入医疗问题",
                placeholder="例如：患者出现持续性头痛3天，伴有恶心和轻微发热，请问可能是什么原因？",
                lines=3
            )

            with gr.Row():
                ask_btn = gr.Button("🚀 提交问题", variant="primary")
                stream_btn = gr.Button("💨 流式回答", variant="secondary")

            with gr.Row():
                answer_output = gr.Textbox(label="回答", lines=6)
                reasoning_output = gr.Textbox(label="推理过程", lines=10)

            pages_output = gr.Textbox(label="引用页码")

            ask_btn.click(
                interface.answer_question,
                inputs=[question_input, qa_kb_dropdown, question_config],
                outputs=[answer_output, reasoning_output, pages_output]
            )

            stream_btn.click(
                interface.stream_answer,
                inputs=[question_input, qa_kb_dropdown, question_config],
                outputs=[answer_output, reasoning_output, pages_output]
            )

        with gr.Tab("⚙️ 系统配置"):
            gr.Markdown("""
            ### 当前配置参数

            **解析配置：**
            - PDF解析器：Docling (支持OCR + 表格提取)
            - OCR语言：英文、中文

            **检索配置：**
            - 父文档检索：启用
            - LLM重排序：启用
            - 混合检索：向量 + BM25

            **问答配置模式说明：**
            - **standard**: 标准模式，适合一般问答，响应速度快
            - **advanced**: 高级模式，使用更强模型，适合复杂问题
            - **multi_hop**: 多跳推理模式，适合需要多步推理的复杂问题
            """)

            with gr.Row():
                api_key_input = gr.Textbox(
                    label="LLM API Key",
                    type="password",
                    placeholder="输入API密钥"
                )
                base_url_input = gr.Textbox(
                    label="LLM Base URL",
                    value="https://dashscope.aliyuncs.com/compatible-mode/v1",
                    placeholder="输入API基础URL"
                )

            save_config_btn = gr.Button("💾 保存配置", variant="primary")
            config_result = gr.Textbox(label="配置状态")

            def save_config(api_key, base_url):
                if api_key:
                    os.environ["LLM_API_KEY"] = api_key
                    interface.config.llm_api_key = api_key
                if base_url:
                    interface.config.llm_base_url = base_url
                return "✅ 配置已保存"

            save_config_btn.click(
                save_config,
                inputs=[api_key_input, base_url_input],
                outputs=[config_result]
            )
        
        def init_kb_list():
            return gr.update(choices=kb_manager.get_all_knowledge_bases())
        
        # 初始化所有知识库下拉框
        demo.load(
            fn=init_kb_list,
            outputs=[upload_kb_dropdown]
        )
        
        demo.load(
            fn=init_kb_list,
            outputs=[delete_kb_dropdown]
        )
        
        demo.load(
            fn=init_kb_list,
            outputs=[rename_old_dropdown]
        )
        
        demo.load(
            fn=init_kb_list,
            outputs=[file_kb_dropdown]
        )
        
        demo.load(
            fn=lambda: gr.update(choices=interface.get_kb_list()),
            outputs=[qa_kb_dropdown]
        )
        
        # 刷新按钮事件
        refresh_upload_kb_btn.click(
            fn=refresh_kb_list,
            outputs=[upload_kb_dropdown]
        )
        
        refresh_upload_kb_btn.click(
            fn=refresh_kb_list,
            outputs=[delete_kb_dropdown]
        )
        
        refresh_upload_kb_btn.click(
            fn=refresh_kb_list,
            outputs=[rename_old_dropdown]
        )
        
        refresh_upload_kb_btn.click(
            fn=refresh_kb_list,
            outputs=[file_kb_dropdown]
        )
        
        # 文件管理下拉框选择事件
        file_kb_dropdown.select(
            get_kb_files_list,
            inputs=[file_kb_dropdown],
            outputs=[file_dropdown]
        )
        
        file_kb_dropdown.change(
            get_kb_files_list,
            inputs=[file_kb_dropdown],
            outputs=[file_dropdown]
        )
        
        file_dropdown.select(
            get_file_display_info,
            inputs=[file_kb_dropdown, file_dropdown],
            outputs=[file_info]
        )
        
        file_dropdown.change(
            get_file_display_info,
            inputs=[file_kb_dropdown, file_dropdown],
            outputs=[file_info]
        )
        
        # 上传按钮事件
        upload_btn.click(
            fn=interface.upload_documents,
            inputs=[upload_file_input, upload_kb_dropdown],
            outputs=[upload_result]
        )
        
        # 创建知识库按钮事件
        create_kb_btn.click(
            fn=create_kb,
            inputs=[new_kb_input],
            outputs=[create_kb_result, upload_kb_dropdown, new_kb_input]
        )
        
        create_kb_btn.click(
            fn=refresh_kb_list,
            outputs=[delete_kb_dropdown]
        )
        
        create_kb_btn.click(
            fn=refresh_kb_list,
            outputs=[rename_old_dropdown]
        )
        
        create_kb_btn.click(
            fn=refresh_kb_list,
            outputs=[file_kb_dropdown]
        )
        
        # 删除知识库按钮事件
        delete_kb_btn.click(
            fn=delete_kb,
            inputs=[delete_kb_dropdown, delete_confirm_input],
            outputs=[delete_kb_result, upload_kb_dropdown, delete_kb_dropdown]
        )
        
        delete_kb_btn.click(
            fn=refresh_kb_list,
            outputs=[rename_old_dropdown]
        )
        
        delete_kb_btn.click(
            fn=refresh_kb_list,
            outputs=[file_kb_dropdown]
        )
        
        # 重命名知识库按钮事件
        rename_kb_btn.click(
            fn=rename_kb,
            inputs=[rename_old_dropdown, rename_new_input],
            outputs=[rename_kb_result, upload_kb_dropdown, rename_new_input, rename_old_dropdown]
        )
        
        rename_kb_btn.click(
            fn=refresh_kb_list,
            outputs=[delete_kb_dropdown]
        )
        
        rename_kb_btn.click(
            fn=refresh_kb_list,
            outputs=[file_kb_dropdown]
        )
        
        # 删除文件按钮事件
        delete_file_btn.click(
            fn=delete_file,
            inputs=[file_kb_dropdown, file_dropdown],
            outputs=[file_operation_result, file_dropdown, file_info]
        )
        
        refresh_files_btn.click(
            fn=get_kb_files_list,
            inputs=[file_kb_dropdown],
            outputs=[file_dropdown]
        )

    return demo


def launch_interface(port: int = 7860, share: bool = False, max_file_size: int = 500):
    print(f"Starting Gradio interface on port {port}...")
    demo = create_interface()
    print("Interface created, launching...")
    max_size_str = f"{max_file_size}MB"
    demo.launch(
        server_port=port,
        share=share,
        server_name="0.0.0.0",
        inbrowser=False,
        max_file_size=max_size_str
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="医疗领域RAG系统")
    parser.add_argument("--port", type=int, default=7860, help="服务端口")
    parser.add_argument("--share", action="store_true", help="是否共享")
    args = parser.parse_args()
    
    launch_interface(port=args.port, share=args.share)
