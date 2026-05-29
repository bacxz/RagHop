import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import os
from dotenv import load_dotenv

from src.pdf_parsing import PDFParser
from src.text_splitter import TextSplitter
from src.ingestion import Ingestion
from src.retrieval import HybridRetriever, MultiHopRetriever, format_retrieval_results
from src.questions_processing import QuestionProcessing, MultiDocumentQA
from config import configs, MedicalRAGConfig

_log = logging.getLogger(__name__)


class RAGPipeline:
    def __init__(self, config_name: str = "medical_standard"):
        load_dotenv()
        
        self.config_name = config_name
        self.run_config = configs.get(config_name, configs["medical_standard"])
        self.medical_config = MedicalRAGConfig()
        
        self.pdf_parser = None
        self.text_splitter = None
        self.ingestion = None
        self.retriever = None
        self.question_processor = None
        self.multi_doc_qa = None
        
        self._init_components()

    def _init_components(self):
        self.pdf_parser = PDFParser(
            output_dir=Path(self.medical_config.output_dir) / "parsed_pdfs",
            num_threads=self.run_config.parallel_requests
        )
        
        self.text_splitter = TextSplitter(
            chunk_size=self.medical_config.chunk_size,
            chunk_overlap=self.medical_config.chunk_overlap
        )
        
        self.ingestion = Ingestion(
            vector_db_dir=Path(self.medical_config.output_dir) / "vector_dbs",
            bm25_db_path=Path(self.medical_config.output_dir) / "bm25_dbs",
            documents_dir=Path(self.medical_config.output_dir) / "parsed_pdfs",
            config=self.medical_config
        )
        
        self.retriever = HybridRetriever(
            vector_db_dir=Path(self.medical_config.output_dir) / "vector_dbs",
            documents_dir=Path(self.medical_config.output_dir) / "parsed_pdfs",
            bm25_db_path=Path(self.medical_config.output_dir) / "bm25_dbs",
            config=self.medical_config
        )
        
        self.question_processor = QuestionProcessing(config=self.medical_config)
        self.multi_doc_qa = MultiDocumentQA(
            retriever=self.retriever,
            question_processor=self.question_processor,
            config=self.medical_config
        )

    def parse_pdfs(self, pdf_paths: List[Path], parallel: bool = False):
        _log.info(f"Starting PDF parsing for {len(pdf_paths)} files")
        
        if parallel:
            self.pdf_parser.parse_and_export_parallel(
                input_doc_paths=pdf_paths,
                optimal_workers=self.run_config.parallel_requests,
                chunk_size=2
            )
        else:
            self.pdf_parser.parse_and_export(input_doc_paths=pdf_paths)
        
        _log.info("PDF parsing completed")

    def process_reports(self):
        _log.info("Starting report processing")
        
        parsed_dir = Path(self.medical_config.output_dir) / "parsed_pdfs"
        report_paths = list(parsed_dir.glob("*.json"))
        
        if not report_paths:
            _log.warning("No parsed reports found")
            return
        
        for report_path in report_paths:
            _log.info(f"Processing report: {report_path.name}")
            
            with open(report_path, 'r', encoding='utf-8') as f:
                report_data = json.load(f)
            
            chunks = self.text_splitter.split_report(report_data)
            
            kb_name = report_data.get("metainfo", {}).get("company_name", report_path.stem)
            
            self.ingestion.ingest_knowledge_base(kb_name, chunks, report_data)
        
        _log.info("Report processing completed")

    def process_questions(self, questions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        _log.info(f"Processing {len(questions)} questions")
        
        results = []
        for question_item in questions:
            question = question_item.get("question", "")
            kb_names = question_item.get("kb_names", [self.medical_config.default_kb])
            
            try:
                result = self.multi_doc_qa.process_question(question, kb_names)
                results.append({
                    "question": question,
                    "kb_names": kb_names,
                    "result": result
                })
            except Exception as e:
                _log.error(f"Error processing question '{question}': {e}")
                results.append({
                    "question": question,
                    "kb_names": kb_names,
                    "result": {
                        "type": "error",
                        "error": str(e)
                    }
                })
        
        _log.info("Question processing completed")
        return results

    def process_single_question(self, question: str, kb_name: str = None) -> Dict[str, Any]:
        if kb_name is None:
            kb_name = self.medical_config.default_kb
        
        return self.multi_doc_qa.process_question(question, [kb_name])

    def process_comparative_question(self, question: str, kb_names: List[str]) -> Dict[str, Any]:
        return self.multi_doc_qa.process_question(question, kb_names)

    def get_knowledge_base_list(self) -> List[str]:
        kb_dir = Path(self.medical_config.kb_base_dir)
        if not kb_dir.exists():
            return []
        
        return [d.name for d in kb_dir.iterdir() if d.is_dir()]

    def create_knowledge_base(self, kb_name: str) -> str:
        kb_path = Path(self.medical_config.kb_base_dir) / kb_name
        kb_path.mkdir(parents=True, exist_ok=True)
        return f"Knowledge base '{kb_name}' created successfully"

    def delete_knowledge_base(self, kb_name: str) -> str:
        if kb_name == self.medical_config.default_kb:
            return f"Cannot delete default knowledge base '{kb_name}'"
        
        kb_path = Path(self.medical_config.kb_base_dir) / kb_name
        if not kb_path.exists():
            return f"Knowledge base '{kb_name}' does not exist"
        
        import shutil
        shutil.rmtree(kb_path)
        return f"Knowledge base '{kb_name}' deleted successfully"


class MultiHopPipeline(RAGPipeline):
    def __init__(self, config_name: str = "medical_multi_hop"):
        super().__init__(config_name)
        self.multi_hop_retriever = MultiHopRetriever(
            vector_db_dir=Path(self.medical_config.output_dir) / "vector_dbs",
            documents_dir=Path(self.medical_config.output_dir) / "parsed_pdfs",
            config=self.medical_config
        )

    def process_single_question_with_reasoning(self, question: str, kb_name: str = None) -> Dict[str, Any]:
        if kb_name is None:
            kb_name = self.medical_config.default_kb
        
        _log.info(f"Processing question with multi-hop reasoning: {question}")
        
        retrieval_result = self.multi_hop_retriever.retrieve_with_reasoning(
            kb_name=kb_name,
            query=question,
            max_hops=self.run_config.max_hops
        )
        
        context = format_retrieval_results(retrieval_result["chunks"])
        
        question_type = self.question_processor.determine_question_type(question)
        answer = self.question_processor.process_single_question(question, context, question_type)
        
        return {
            "type": "multi_hop",
            "result": answer,
            "reasoning_steps": retrieval_result["reasoning_steps"],
            "all_queries": retrieval_result["queries"],
            "all_chunks": retrieval_result["chunks"]
        }


def download_models():
    _log.info("Downloading required models...")
    
    try:
        from docling.backend.docling_parse_v2_backend import DoclingParseV2DocumentBackend
        from docling.document_converter import DocumentConverter
        
        converter = DocumentConverter()
        _log.info("Docling models downloaded successfully")
    except Exception as e:
        _log.error(f"Error downloading models: {e}")


def main():
    logging.basicConfig(level=logging.INFO)
    
    pipeline = RAGPipeline(config_name="medical_standard")
    
    pdf_dir = Path("./test_pdfs")
    pdf_paths = list(pdf_dir.glob("*.pdf"))
    
    if pdf_paths:
        pipeline.parse_pdfs(pdf_paths, parallel=True)
        pipeline.process_reports()
    
    questions = [
        {
            "question": "什么是多囊卵巢综合征？",
            "kb_names": ["medical_kb"]
        },
        {
            "question": "肝癌的治疗方法有哪些？",
            "kb_names": ["medical_kb"]
        }
    ]
    
    results = pipeline.process_questions(questions)
    
    for result in results:
        print(f"Question: {result['question']}")
        print(f"Result: {json.dumps(result['result'], ensure_ascii=False, indent=2)}")
        print("-" * 50)


if __name__ == "__main__":
    main()