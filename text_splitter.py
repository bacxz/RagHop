import json
import re
from pathlib import Path
from typing import List, Dict, Optional
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import MedicalRAGConfig


class MedicalTextSplitter:
    def __init__(self, config: MedicalRAGConfig = None):
        self.config = config or MedicalRAGConfig()
        self.chunk_size = self.config.chunk_size
        self.chunk_overlap = self.config.chunk_overlap

    def count_tokens(self, text: str) -> int:
        try:
            import tiktoken
            encoding = tiktoken.get_encoding("o200k_base")
            tokens = encoding.encode(text)
            return len(tokens)
        except ImportError:
            return len(text) // 4

    def _split_page(self, page: Dict, chunk_size: int = None, chunk_overlap: int = None) -> List[Dict]:
        chunk_size = chunk_size or self.chunk_size
        chunk_overlap = chunk_overlap or self.chunk_overlap

        medical_separators = [
            "\n\n\n",
            "\n\n",
            "\n",
            "。",
            "；",
            "，",
            " ",
            ""
        ]

        text_splitter = RecursiveCharacterTextSplitter(
            separators=medical_separators,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=self.count_tokens,
            is_separator_regex=False
        )

        text = page.get('text', '')
        if not text:
            return []

        chunks = text_splitter.split_text(text)
        chunks_with_meta = []

        for i, chunk in enumerate(chunks):
            chunks_with_meta.append({
                "page": page.get('page', 0),
                "chunk_index": i,
                "length_tokens": self.count_tokens(chunk),
                "text": chunk.strip(),
                "type": "content"
            })

        return chunks_with_meta

    def _get_serialized_tables_by_page(self, tables: List[Dict]) -> Dict[int, List[Dict]]:
        tables_by_page = {}
        for table in tables:
            if 'serialized' not in table:
                continue

            page = table.get('page', 0)
            if page not in tables_by_page:
                tables_by_page[page] = []

            table_text = "\n".join(
                block.get("information_block", "")
                for block in table.get("serialized", {}).get("information_blocks", [])
            )

            tables_by_page[page].append({
                "page": page,
                "text": table_text,
                "table_id": table.get("table_id"),
                "length_tokens": self.count_tokens(table_text),
                "type": "serialized_table"
            })

        return tables_by_page

    def split_document(self, document: Dict, serialized_tables: Optional[List[Dict]] = None) -> Dict:
        chunks = []
        chunk_id = 0

        tables_by_page = {}
        if serialized_tables:
            tables_by_page = self._get_serialized_tables_by_page(serialized_tables)

        pages = document.get('content', {}).get('pages', [])
        for page in pages:
            page_chunks = self._split_page(page)
            for chunk in page_chunks:
                chunk['id'] = chunk_id
                chunk['kb_name'] = document.get('kb_name', 'default')
                chunks.append(chunk)
                chunk_id += 1

            if tables_by_page and page.get('page') in tables_by_page:
                for table in tables_by_page[page['page']]:
                    table['id'] = chunk_id
                    table['kb_name'] = document.get('kb_name', 'default')
                    chunks.append(table)
                    chunk_id += 1

        document['content']['chunks'] = chunks
        return document

    def split_all_documents(self, documents_dir: Path, output_dir: Path, serialized_tables_dir: Optional[Path] = None):
        output_dir.mkdir(parents=True, exist_ok=True)
        all_document_paths = list(documents_dir.glob("*.json"))

        for document_path in all_document_paths:
            serialized_tables = None
            if serialized_tables_dir:
                serialized_tables_path = serialized_tables_dir / document_path.name
                if serialized_tables_path.exists():
                    with open(serialized_tables_path, 'r', encoding='utf-8') as f:
                        parsed_doc = json.load(f)
                        serialized_tables = parsed_doc.get('tables', [])

            with open(document_path, 'r', encoding='utf-8') as f:
                document_data = json.load(f)

            updated_document = self.split_document(document_data, serialized_tables)

            with open(output_dir / document_path.name, 'w', encoding='utf-8') as f:
                json.dump(updated_document, f, indent=2, ensure_ascii=False)

        print(f"Split {len(all_document_paths)} documents")


class MedicalTableSerializer:
    def __init__(self):
        pass

    def serialize_table(self, table_data: Dict) -> Dict:
        if 'markdown' not in table_data:
            return table_data

        markdown_table = table_data.get('markdown', '')
        headers = table_data.get('headers', [])
        rows = table_data.get('rows', [])

        information_blocks = []

        if headers and rows:
            for row_idx, row in enumerate(rows):
                row_info = {}
                for col_idx, cell in enumerate(row):
                    if col_idx < len(headers):
                        header = headers[col_idx]
                        row_info[header] = cell

                if row_info:
                    information_block = self._format_row_as_text(row_info, row_idx)
                    information_blocks.append({
                        "row_index": row_idx,
                        "information_block": information_block,
                        "raw_data": row_info
                    })

        if not information_blocks and markdown_table:
            lines = markdown_table.split('\n')
            for line in lines:
                if line.strip() and not line.startswith('|--') and not line.startswith('| --'):
                    information_blocks.append({
                        "row_index": len(information_blocks),
                        "information_block": line.strip(),
                        "raw_data": {}
                    })

        table_data['serialized'] = {
            "information_blocks": information_blocks,
            "serialization_method": "row_based"
        }

        return table_data

    def _format_row_as_text(self, row_info: Dict, row_idx: int) -> str:
        parts = []
        for key, value in row_info.items():
            if value:
                parts.append(f"{key}: {value}")

        if parts:
            return f"第{row_idx + 1}行数据: " + ", ".join(parts)
        return ""

    def process_document_tables(self, document: Dict) -> Dict:
        tables = document.get('tables', [])
        serialized_tables = []

        for table in tables:
            serialized_table = self.serialize_table(table)
            serialized_tables.append(serialized_table)

        document['tables'] = serialized_tables
        return document

    def process_directory(self, documents_dir: Path, output_dir: Path):
        output_dir.mkdir(parents=True, exist_ok=True)
        all_document_paths = list(documents_dir.glob("*.json"))

        for document_path in all_document_paths:
            with open(document_path, 'r', encoding='utf-8') as f:
                document_data = json.load(f)

            updated_document = self.process_document_tables(document_data)

            with open(output_dir / document_path.name, 'w', encoding='utf-8') as f:
                json.dump(updated_document, f, indent=2, ensure_ascii=False)

        print(f"Serialized tables in {len(all_document_paths)} documents")


def create_chunks_from_text(text: str, kb_name: str = "default", chunk_size: int = 300, chunk_overlap: int = 50) -> List[Dict]:
    splitter = MedicalTextSplitter(MedicalRAGConfig(chunk_size=chunk_size, chunk_overlap=chunk_overlap))

    page_data = {"page": 1, "text": text}
    chunks = splitter._split_page(page_data)

    for i, chunk in enumerate(chunks):
        chunk['id'] = i
        chunk['kb_name'] = kb_name

    return chunks


def create_document_structure(text: str, kb_name: str = "default", source_file: str = "") -> Dict:
    splitter = MedicalTextSplitter()

    page_data = {"page": 1, "text": text}
    chunks = splitter._split_page(page_data)

    for i, chunk in enumerate(chunks):
        chunk['id'] = i
        chunk['kb_name'] = kb_name

    document = {
        "kb_name": kb_name,
        "metainfo": {
            "source_file": source_file,
            "pages_amount": 1,
            "chunks_amount": len(chunks)
        },
        "content": {
            "pages": [page_data],
            "chunks": chunks
        },
        "tables": [],
        "pictures": []
    }

    return document