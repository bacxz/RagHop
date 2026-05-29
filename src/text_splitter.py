import json
import logging
from typing import List, Dict, Any
from pathlib import Path

_log = logging.getLogger(__name__)


class TextSplitter:
    def __init__(self, chunk_size: int = 300, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _split_text(self, text: str) -> List[str]:
        sentences = self._split_into_sentences(text)
        
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence_length = len(sentence)
            
            if current_length + sentence_length <= self.chunk_size:
                current_chunk.append(sentence)
                current_length += sentence_length
            else:
                if current_chunk:
                    chunks.append(" ".join(current_chunk))
                
                if sentence_length > self.chunk_size:
                    sub_chunks = self._split_long_sentence(sentence)
                    chunks.extend(sub_chunks)
                    current_chunk = []
                    current_length = 0
                else:
                    overlap = self.chunk_overlap
                    if len(current_chunk) > 0 and overlap > 0:
                        current_chunk = current_chunk[-overlap:]
                        current_length = sum(len(s) for s in current_chunk)
                    else:
                        current_chunk = []
                        current_length = 0
                    current_chunk.append(sentence)
                    current_length += sentence_length
        
        if current_chunk:
            chunks.append(" ".join(current_chunk))
        
        return chunks

    def _split_into_sentences(self, text: str) -> List[str]:
        import re
        pattern = r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|\!)\s'
        sentences = re.split(pattern, text)
        return [s.strip() for s in sentences if s.strip()]

    def _split_long_sentence(self, sentence: str) -> List[str]:
        chunks = []
        words = sentence.split()
        
        for i in range(0, len(words), self.chunk_size // 10):
            chunk = " ".join(words[i:i + self.chunk_size // 10])
            chunks.append(chunk)
        
        return chunks

    def split_report(self, report_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        chunks = []
        chunk_id = 0
        
        content = report_data.get("content", [])
        tables = report_data.get("tables", [])
        
        for page in content:
            page_num = page.get("page", 0)
            page_content = page.get("content", [])
            
            page_text = ""
            for item in page_content:
                if item.get("type") == "text":
                    page_text += item.get("text", "") + "\n"
                elif item.get("type") == "table":
                    table_id = item.get("table_id")
                    table = next((t for t in tables if t.get("table_id") == table_id), None)
                    if table:
                        table_markdown = table.get("markdown", "")
                        page_text += table_markdown + "\n\n"
            
            page_text = page_text.strip()
            
            if page_text:
                text_chunks = self._split_text(page_text)
                for chunk_text in text_chunks:
                    if len(chunk_text) > 20:
                        chunks.append({
                            "id": f"chunk_{chunk_id}",
                            "text": chunk_text,
                            "page": page_num,
                            "chunk_type": "text"
                        })
                        chunk_id += 1
        
        _log.info(f"Generated {len(chunks)} chunks from the report")
        return chunks

    def split_text_file(self, file_path: Path) -> List[Dict[str, Any]]:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            
            chunks = []
            text_chunks = self._split_text(text)
            
            for i, chunk_text in enumerate(text_chunks):
                if len(chunk_text) > 20:
                    chunks.append({
                        "id": f"chunk_{i}",
                        "text": chunk_text,
                        "page": 0,
                        "chunk_type": "text",
                        "source": str(file_path.name)
                    })
            
            return chunks
        except Exception as e:
            _log.error(f"Error splitting text file {file_path}: {e}")
            return []

    def split_pdf_content(self, pdf_text: str, source_name: str = "unknown") -> List[Dict[str, Any]]:
        chunks = []
        text_chunks = self._split_text(pdf_text)
        
        for i, chunk_text in enumerate(text_chunks):
            if len(chunk_text) > 20:
                chunks.append({
                    "id": f"chunk_{i}",
                    "text": chunk_text,
                    "page": 0,
                    "chunk_type": "text",
                    "source": source_name
                })
        
        return chunks