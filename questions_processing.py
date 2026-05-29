import json
from typing import Union, Dict, List, Optional
from pathlib import Path
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor
import threading
from config import MedicalRAGConfig, RunConfig
from retrieval import HybridRetriever, MultiHopRetriever, format_retrieval_results
from prompts import get_prompt_for_question_type, QuestionTypeRouterPrompt


class MedicalQuestionsProcessor:
    def __init__(
        self,
        vector_db_dir: Union[str, Path],
        documents_dir: Union[str, Path],
        bm25_db_path: Optional[Union[str, Path]] = None,
        config: MedicalRAGConfig = None,
        run_config: RunConfig = None
    ):
        self.config = config or MedicalRAGConfig()
        self.run_config = run_config or RunConfig()
        self.documents_dir = Path(documents_dir)
        self.vector_db_dir = Path(vector_db_dir)
        self.bm25_db_path = Path(bm25_db_path) if bm25_db_path else None

        self.llm = OpenAI(
            api_key=self.config.llm_api_key,
            base_url=self.config.llm_base_url
        )

        self.retriever = HybridRetriever(
            vector_db_dir=self.vector_db_dir,
            documents_dir=self.documents_dir,
            bm25_db_path=self.bm25_db_path,
            config=self.config
        )

        self.multi_hop_retriever = MultiHopRetriever(
            vector_db_dir=self.vector_db_dir,
            documents_dir=self.documents_dir,
            config=self.config
        )

        self.answer_details = []
        self._lock = threading.Lock()

    def classify_question(self, question: str) -> Dict:
        system_prompt = QuestionTypeRouterPrompt.system_prompt
        schema = QuestionTypeRouterPrompt.QuestionTypeSchema

        user_prompt = f"请分析以下医疗问题：\n{question}"

        try:
            response = self.llm.chat.completions.create(
                model=self.config.answering_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"}
            )

            result = json.loads(response.choices[0].message.content)
            return result

        except Exception as e:
            return {
                "question_type": "general",
                "medical_entities": [],
                "complexity_level": "中等",
                "requires_multi_hop": False
            }

    def retrieve_context(self, kb_name: str, question: str, use_multi_hop: bool = False) -> List[Dict]:
        if use_multi_hop:
            retrieval_result = self.multi_hop_retriever.retrieve_with_reasoning(
                kb_name=kb_name,
                query=question,
                max_hops=self.config.max_hops
            )
            return retrieval_result.get("chunks", [])
        else:
            return self.retriever.retrieve(
                kb_name=kb_name,
                query=question,
                llm_reranking_sample_size=self.run_config.llm_reranking_sample_size,
                documents_batch_size=self.run_config.llm_reranking_batch_size,
                top_n=self.run_config.top_n_retrieval,
                llm_weight=self.run_config.llm_weight,
                return_parent_pages=self.run_config.parent_document_retrieval,
                use_bm25=self.run_config.use_bm25_db
            )

    def get_answer_for_question(self, kb_name: str, question: str, question_type: str = None) -> Dict:
        if not question_type:
            classification = self.classify_question(question)
            question_type = classification.get("question_type", "general")
            use_multi_hop = classification.get("requires_multi_hop", False)
        else:
            use_multi_hop = False

        retrieval_results = self.retrieve_context(kb_name, question, use_multi_hop)

        if not retrieval_results:
            return {
                "error": "No relevant context found",
                "step_by_step_analysis": None,
                "final_answer": "N/A"
            }

        rag_context = format_retrieval_results(retrieval_results)

        system_prompt, user_prompt_template, schema = get_prompt_for_question_type(question_type)
        user_prompt = user_prompt_template.format(context=rag_context, question=question)

        try:
            response = self.llm.chat.completions.create(
                model=self.config.answering_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"}
            )

            answer_dict = json.loads(response.choices[0].message.content)

            pages = answer_dict.get("relevant_pages", [])
            validated_pages = self._validate_page_references(pages, retrieval_results)
            answer_dict["relevant_pages"] = validated_pages

            return answer_dict

        except Exception as e:
            return {
                "error": str(e),
                "step_by_step_analysis": None,
                "final_answer": "N/A"
            }

    def _validate_page_references(self, claimed_pages: list, retrieval_results: list) -> list:
        if not claimed_pages:
            claimed_pages = []

        retrieved_pages = [result.get('page') for result in retrieval_results if result.get('page')]
        validated_pages = [page for page in claimed_pages if page in retrieved_pages]

        if len(validated_pages) < 2 and retrieval_results:
            for result in retrieval_results[:3]:
                page = result.get('page')
                if page and page not in validated_pages:
                    validated_pages.append(page)

        return validated_pages[:8]

    def process_single_question(self, question_data: Dict, kb_name: str) -> Dict:
        question_text = question_data.get("text", question_data.get("question", ""))
        question_type = question_data.get("kind", question_data.get("type", None))

        try:
            answer_dict = self.get_answer_for_question(kb_name, question_text, question_type)

            if "error" in answer_dict:
                return {
                    "question": question_text,
                    "answer": None,
                    "error": answer_dict["error"],
                    "reasoning_process": None
                }

            return {
                "question": question_text,
                "answer": answer_dict.get("final_answer"),
                "reasoning_process": answer_dict.get("step_by_step_analysis"),
                "relevant_pages": answer_dict.get("relevant_pages", []),
                "confidence_score": answer_dict.get("confidence_score", 0.5)
            }

        except Exception as e:
            return {
                "question": question_text,
                "answer": None,
                "error": str(e),
                "reasoning_process": None
            }

    def process_questions_batch(
        self,
        questions: List[Dict],
        kb_name: str,
        parallel_requests: int = 10
    ) -> List[Dict]:
        results = []

        if parallel_requests <= 1:
            for question_data in questions:
                result = self.process_single_question(question_data, kb_name)
                results.append(result)
        else:
            with ThreadPoolExecutor(max_workers=parallel_requests) as executor:
                futures = [executor.submit(self.process_single_question, q, kb_name) for q in questions]
                for future in futures:
                    result = future.result()
                    results.append(result)

        return results

    def calculate_statistics(self, processed_questions: List[Dict]) -> Dict:
        total = len(processed_questions)
        errors = sum(1 for q in processed_questions if "error" in q)
        na_answers = sum(1 for q in processed_questions if q.get("answer") == "N/A")
        success = total - errors - na_answers

        return {
            "total_questions": total,
            "error_count": errors,
            "na_count": na_answers,
            "success_count": success,
            "success_rate": round(success / total * 100, 2) if total > 0 else 0
        }


class MedicalRAGPipeline:
    def __init__(self, kb_base_dir: Path, config: MedicalRAGConfig = None, run_config: RunConfig = None):
        self.config = config or MedicalRAGConfig()
        self.run_config = run_config or RunConfig()
        self.kb_base_dir = Path(kb_base_dir)

        self._ensure_directories()

    def _ensure_directories(self):
        self.kb_base_dir.mkdir(parents=True, exist_ok=True)

    def get_kb_paths(self, kb_name: str) -> Dict[str, Path]:
        kb_dir = self.kb_base_dir / kb_name
        return {
            "kb_dir": kb_dir,
            "documents_dir": kb_dir / "documents",
            "vector_db_dir": kb_dir / "vector_dbs",
            "bm25_db_dir": kb_dir / "bm25_dbs"
        }

    def process_document(self, file_path: Path, kb_name: str, parsed_data: dict = None) -> str:
        """处理文档并构建索引。支持传入已解析的数据以避免重复解析。"""
        import traceback
        from pdf_parsing import parse_pdf_file
        from text_splitter import MedicalTextSplitter, MedicalTableSerializer
        from ingestion import HybridIngestor

        try:
            kb_paths = self.get_kb_paths(kb_name)
            for path in kb_paths.values():
                path.mkdir(parents=True, exist_ok=True)

            if parsed_data:
                # 使用已解析的数据（来自 app.py 的 DocumentParser）
                print(f"Step 1/4: Using pre-parsed document data...")
                document = self._convert_parsed_data(parsed_data, file_path.name)
            else:
                if not file_path.exists():
                    return f"❌ 文件不存在: {file_path.name}"

                if file_path.suffix.lower() != '.pdf':
                    return f"❌ 只支持PDF文件，当前文件类型: {file_path.suffix}"

                print(f"Step 1/4: Parsing PDF document...")
                document = parse_pdf_file(file_path, use_docling=True, config=self.config)
                if not document:
                    return f"❌ 无法解析文档: {file_path.name}。可能文件已损坏或格式不正确。"

                if 'content' not in document or 'pages' not in document['content']:
                    return f"❌ 文档解析结果异常: {file_path.name}"

            document["kb_name"] = kb_name

            print(f"Step 2/4: Processing tables...")
            serializer = MedicalTableSerializer()
            document = serializer.process_document_tables(document)

            print(f"Step 3/4: Splitting text into chunks...")
            splitter = MedicalTextSplitter(self.config)
            document = splitter.split_document(document)

            document_path = kb_paths["documents_dir"] / f"{file_path.stem}.json"
            with open(document_path, 'w', encoding='utf-8') as f:
                json.dump(document, f, indent=2, ensure_ascii=False)

            print(f"Step 4/4: Creating vector and BM25 indices...")
            ingestor = HybridIngestor(self.config)
            ingestor.process_documents(
                kb_paths["documents_dir"],
                kb_paths["vector_db_dir"],
                kb_paths["bm25_db_dir"]
            )

            return f"✅ 成功处理文档: {file_path.name}\n- 创建文本块: {len(document.get('content', {}).get('chunks', []))}\n- 发现表格: {len(document.get('tables', []))}"

        except PermissionError as e:
            error_msg = f"❌ 权限错误: 无法写入文件。{str(e)}"
            print(f"Permission error:\n{traceback.format_exc()}")
            return error_msg
        except OSError as e:
            error_msg = f"❌ 系统错误: 磁盘空间不足或路径无效。{str(e)}"
            print(f"OS error:\n{traceback.format_exc()}")
            return error_msg
        except Exception as e:
            error_msg = f"❌ 处理文档时发生错误: {str(e)}"
            print(f"Error details:\n{traceback.format_exc()}")
            return error_msg

    def _convert_parsed_data(self, parsed_data: dict, file_name: str) -> dict:
        """将 app.py DocumentParser 的解析结果转换为 questions_processing 期望的格式。"""
        pages = parsed_data.get("pages", [])
        tables = parsed_data.get("tables", [])
        full_text = parsed_data.get("full_text", "")

        # 转换为旧格式期望的结构
        content = {
            "pages": [
                {
                    "page": p.get("page", i + 1),
                    "text": p.get("text", ""),
                    "images": []
                }
                for i, p in enumerate(pages)
            ],
            "full_text": full_text,
            "chunks": []
        }

        return {
            "file_name": file_name,
            "content": content,
            "tables": tables,
            "metadata": {
                "parser": parsed_data.get("parser", "DocumentParser"),
                "has_ocr": parsed_data.get("has_ocr", False),
                "has_tables": len(tables) > 0
            }
        }

    def answer_question(self, question: str, kb_name: str) -> Dict:
        kb_paths = self.get_kb_paths(kb_name)

        processor = MedicalQuestionsProcessor(
            vector_db_dir=kb_paths["vector_db_dir"],
            documents_dir=kb_paths["documents_dir"],
            bm25_db_path=kb_paths["bm25_db_dir"],
            config=self.config,
            run_config=self.run_config
        )

        return processor.get_answer_for_question(kb_name, question)

    def stream_answer(self, question: str, kb_name: str):
        kb_paths = self.get_kb_paths(kb_name)

        yield {"status": "正在分类问题类型...", "answer": None}

        processor = MedicalQuestionsProcessor(
            vector_db_dir=kb_paths["vector_db_dir"],
            documents_dir=kb_paths["documents_dir"],
            bm25_db_path=kb_paths["bm25_db_dir"],
            config=self.config,
            run_config=self.run_config
        )

        classification = processor.classify_question(question)
        question_type = classification.get("question_type", "general")
        use_multi_hop = classification.get("requires_multi_hop", False)

        yield {
            "status": f"问题类型: {question_type}, 正在检索相关内容...",
            "answer": None,
            "classification": classification
        }

        retrieval_results = processor.retrieve_context(kb_name, question, use_multi_hop)

        if not retrieval_results:
            yield {
                "status": "未找到相关内容",
                "answer": "抱歉，未找到与您问题相关的医疗信息。",
                "chunks": []
            }
            return

        chunks_preview = "\n".join([
            f"- 页面{r.get('page')}: {r.get('text', '')[:100]}..."
            for r in retrieval_results[:3]
        ])

        yield {
            "status": f"找到{len(retrieval_results)}个相关内容块，正在生成回答...",
            "answer": None,
            "chunks_preview": chunks_preview
        }

        answer_dict = processor.get_answer_for_question(kb_name, question, question_type)

        yield {
            "status": "回答已生成",
            "answer": answer_dict.get("final_answer"),
            "reasoning": answer_dict.get("step_by_step_analysis"),
            "pages": answer_dict.get("relevant_pages", [])
        }