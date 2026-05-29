import os
import time
import logging
import json
from pathlib import Path
from typing import List, Dict, Optional
from config import MedicalRAGConfig

_log = logging.getLogger(__name__)


class DoclingPDFParser:
    def __init__(self, config: MedicalRAGConfig = None):
        self.config = config or MedicalRAGConfig()

    def parse_pdf(self, pdf_path: Path) -> Dict:
        return self._parse_with_docling(pdf_path)

    def _parse_with_docling(self, pdf_path: Path) -> Dict:
        import os
        
        os.environ.setdefault("HUGGINGFACE_ENDPOINT", "https://hf-mirror.com")
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        
        from docling.document_converter import DocumentConverter

        converter = DocumentConverter()
        result = converter.convert(pdf_path)

        document = self._convert_docling_result(result, pdf_path)
        return document

    def _convert_docling_result(self, result, pdf_path: Path) -> Dict:
        doc_data = result.document.export_to_dict()

        pages = []
        for page_data in doc_data.get('pages', []):
            page_num = page_data.get('page_no', 0) + 1
            text = self._extract_page_text(doc_data, page_num)
            pages.append({
                "page": page_num,
                "text": text
            })

        tables = []
        for table_idx, table in enumerate(result.document.tables):
            table_data = self._process_docling_table(table, table_idx)
            tables.append(table_data)

        document = {
            "kb_name": pdf_path.stem,
            "metainfo": {
                "source_file": pdf_path.name,
                "pages_amount": len(pages),
                "tables_amount": len(tables)
            },
            "content": {
                "pages": pages
            },
            "tables": tables,
            "pictures": []
        }

        return document

    def _extract_page_text(self, doc_data: Dict, page_num: int) -> str:
        text_parts = []
        for text_item in doc_data.get('texts', []):
            prov = text_item.get('prov', [])
            if prov and prov[0].get('page_no', -1) + 1 == page_num:
                text_parts.append(text_item.get('text', ''))

        return '\n'.join(text_parts)

    def _process_docling_table(self, table, table_idx: int) -> Dict:
        table_md = table.export_to_markdown()
        table_data = table.model_dump()

        grid = table_data.get('data', {}).get('grid', [])
        headers = [cell.get('text', '') for cell in grid[0]] if grid else []
        rows = [[cell.get('text', '') for cell in row] for row in grid[1:]] if len(grid) > 1 else []

        prov = table_data.get('prov', [])
        page_num = prov[0].get('page_no', 0) + 1 if prov else 1

        return {
            "table_id": table_idx,
            "page": page_num,
            "markdown": table_md,
            "headers": headers,
            "rows": rows
        }


def parse_pdf_file(pdf_path: Path, use_docling: bool = True, config: MedicalRAGConfig = None) -> Dict:
    config = config or MedicalRAGConfig()
    parser = DoclingPDFParser(config)
    return parser.parse_pdf(pdf_path)


from tqdm import tqdm