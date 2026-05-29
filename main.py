import argparse
import logging
from pathlib import Path
from src.pipeline import RAGPipeline, MultiHopPipeline, download_models

logging.basicConfig(level=logging.INFO)
_log = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="RAG医疗知识问答系统")
    parser.add_argument("command", choices=["download-models", "parse-pdfs", "process-reports", "process-questions", "query"],
                        help="要执行的命令")
    parser.add_argument("--pdf-dir", type=str, default="test_pdfs",
                        help="PDF文件目录")
    parser.add_argument("--config", type=str, default="medical_standard",
                        help="配置名称")
    parser.add_argument("--question", type=str, help="要查询的问题")
    parser.add_argument("--kb-name", type=str, help="知识库名称")
    parser.add_argument("--parallel", action="store_true", default=False,
                        help="是否并行处理")
    parser.add_argument("--chunk-size", type=int, default=2,
                        help="并行处理时每个进程处理的PDF数量")
    parser.add_argument("--max-workers", type=int, default=10,
                        help="最大并行工作进程数")
    
    args = parser.parse_args()
    
    if args.command == "download-models":
        _log.info("下载模型...")
        download_models()
        _log.info("模型下载完成")
    
    elif args.command == "parse-pdfs":
        _log.info("解析PDF文件...")
        pdf_dir = Path(args.pdf_dir)
        pdf_paths = list(pdf_dir.glob("*.pdf"))
        
        if not pdf_paths:
            _log.warning(f"在目录 {pdf_dir} 中没有找到PDF文件")
            return
        
        pipeline = RAGPipeline(config_name=args.config)
        pipeline.parse_pdfs(pdf_paths, parallel=args.parallel)
        _log.info("PDF解析完成")
    
    elif args.command == "process-reports":
        _log.info("处理报告...")
        pipeline = RAGPipeline(config_name=args.config)
        pipeline.process_reports()
        _log.info("报告处理完成")
    
    elif args.command == "process-questions":
        _log.info("处理问题...")
        pipeline = RAGPipeline(config_name=args.config)
        
        questions = [
            {"question": "什么是多囊卵巢综合征？", "kb_names": ["medical_kb"]},
            {"question": "肝癌的治疗方法有哪些？", "kb_names": ["medical_kb"]},
            {"question": "幽门螺杆菌感染的治疗方案是什么？", "kb_names": ["medical_kb"]}
        ]
        
        results = pipeline.process_questions(questions)
        
        for result in results:
            print(f"\n问题: {result['question']}")
            print(f"结果: {result['result']}")
        
        _log.info("问题处理完成")
    
    elif args.command == "query":
        if not args.question:
            parser.error("查询命令需要提供 --question 参数")
        
        kb_name = args.kb_name if args.kb_name else "medical_kb"
        
        _log.info(f"查询问题: {args.question}")
        _log.info(f"知识库: {kb_name}")
        
        pipeline = RAGPipeline(config_name=args.config)
        result = pipeline.process_single_question(args.question, kb_name)
        
        print(f"\n问题: {args.question}")
        print(f"结果类型: {result['type']}")
        print(f"答案: {result['result']}")


if __name__ == "__main__":
    main()