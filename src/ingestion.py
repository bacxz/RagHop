import json
import logging
from pathlib import Path
from typing import List, Dict, Any
import pickle
import faiss
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv
import os
from rank_bm25 import BM25Okapi

_log = logging.getLogger(__name__)


class Ingestion:
    def __init__(self, vector_db_dir: Path, bm25_db_path: Path, documents_dir: Path, config=None):
        self.vector_db_dir = vector_db_dir
        self.bm25_db_path = bm25_db_path
        self.documents_dir = documents_dir
        self.config = config or self._get_default_config()
        
        self.vector_db_dir.mkdir(parents=True, exist_ok=True)
        self.bm25_db_path.mkdir(parents=True, exist_ok=True)
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        
        self.llm = self._set_up_llm()

    def _get_default_config(self):
        from config import MedicalRAGConfig
        return MedicalRAGConfig()

    def _set_up_llm(self):
        load_dotenv()
        api_key = os.getenv("EMBEDDING_API_KEY", self.config.embedding_api_key)
        base_url = os.getenv("EMBEDDING_BASE_URL", self.config.embedding_base_url)
        
        llm = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=None,
            max_retries=2
        )
        return llm

    def _get_embedding(self, text: str) -> np.ndarray:
        embedding = self.llm.embeddings.create(
            input=text,
            model=self.config.embedding_model,
            dimensions=self.config.embedding_dimensions
        )
        return np.array(embedding.data[0].embedding, dtype=np.float32)

    def _create_bm25_index(self, chunks: List[Dict[str, Any]]) -> BM25Okapi:
        tokenized_corpus = [chunk["text"].split() for chunk in chunks]
        bm25 = BM25Okapi(tokenized_corpus)
        return bm25

    def ingest_knowledge_base(self, kb_name: str, chunks: List[Dict[str, Any]], report_data: Dict[str, Any] = None):
        _log.info(f"Ingesting knowledge base: {kb_name}")
        
        if not chunks:
            _log.warning(f"No chunks to ingest for knowledge base: {kb_name}")
            return
        
        vectors = []
        for chunk in chunks:
            text = chunk.get("text", "")
            if text:
                embedding = self._get_embedding(text)
                vectors.append(embedding)
        
        if not vectors:
            _log.warning(f"No vectors generated for knowledge base: {kb_name}")
            return
        
        vectors_array = np.array(vectors, dtype=np.float32)
        
        dim = vectors_array.shape[1]
        n_vectors = vectors_array.shape[0]
        
        if n_vectors >= 39:
            nlist = min(n_vectors // 39, 128)
            quantizer = faiss.IndexFlatIP(dim)
            index = faiss.IndexIVFFlat(quantizer, dim, nlist)
            index.train(vectors_array)
            index.add(vectors_array)
        else:
            index = faiss.IndexFlatIP(dim)
            index.add(vectors_array)
        
        vector_db_path = self.vector_db_dir / f"{kb_name}.faiss"
        faiss.write_index(index, str(vector_db_path))
        _log.info(f"Vector DB saved to: {vector_db_path}")
        
        if self.config.use_bm25:
            bm25_index = self._create_bm25_index(chunks)
            bm25_path = self.bm25_db_path / f"{kb_name}.pkl"
            with open(bm25_path, 'wb') as f:
                pickle.dump(bm25_index, f)
            _log.info(f"BM25 index saved to: {bm25_path}")
        
        document_data = {
            "kb_name": kb_name,
            "chunks": chunks,
            "pages": report_data.get("content", []) if report_data else [],
            "tables": report_data.get("tables", []) if report_data else [],
            "metainfo": report_data.get("metainfo", {}) if report_data else {}
        }
        
        document_path = self.documents_dir / f"{kb_name}.json"
        with open(document_path, 'w', encoding='utf-8') as f:
            json.dump(document_data, f, ensure_ascii=False, indent=2)
        _log.info(f"Document data saved to: {document_path}")
        
        _log.info(f"Successfully ingested {n_vectors} vectors for knowledge base: {kb_name}")

    def update_knowledge_base(self, kb_name: str, new_chunks: List[Dict[str, Any]]):
        _log.info(f"Updating knowledge base: {kb_name}")
        
        vector_db_path = self.vector_db_dir / f"{kb_name}.faiss"
        document_path = self.documents_dir / f"{kb_name}.json"
        
        existing_chunks = []
        if document_path.exists():
            with open(document_path, 'r', encoding='utf-8') as f:
                document_data = json.load(f)
                existing_chunks = document_data.get("chunks", [])
        
        existing_ids = {chunk["id"] for chunk in existing_chunks}
        
        new_unique_chunks = [chunk for chunk in new_chunks if chunk["id"] not in existing_ids]
        
        if not new_unique_chunks:
            _log.info("No new chunks to add")
            return
        
        all_chunks = existing_chunks + new_unique_chunks
        
        vectors = []
        for chunk in all_chunks:
            text = chunk.get("text", "")
            if text:
                embedding = self._get_embedding(text)
                vectors.append(embedding)
        
        vectors_array = np.array(vectors, dtype=np.float32)
        
        dim = vectors_array.shape[1]
        n_vectors = vectors_array.shape[0]
        
        if n_vectors >= 39:
            nlist = min(n_vectors // 39, 128)
            quantizer = faiss.IndexFlatIP(dim)
            index = faiss.IndexIVFFlat(quantizer, dim, nlist)
            index.train(vectors_array)
            index.add(vectors_array)
        else:
            index = faiss.IndexFlatIP(dim)
            index.add(vectors_array)
        
        faiss.write_index(index, str(vector_db_path))
        
        if self.config.use_bm25:
            bm25_index = self._create_bm25_index(all_chunks)
            bm25_path = self.bm25_db_path / f"{kb_name}.pkl"
            with open(bm25_path, 'wb') as f:
                pickle.dump(bm25_index, f)
        
        document_data = {
            "kb_name": kb_name,
            "chunks": all_chunks
        }
        with open(document_path, 'w', encoding='utf-8') as f:
            json.dump(document_data, f, ensure_ascii=False, indent=2)
        
        _log.info(f"Updated knowledge base: {kb_name} with {len(new_unique_chunks)} new chunks")

    def delete_knowledge_base(self, kb_name: str):
        _log.info(f"Deleting knowledge base: {kb_name}")
        
        vector_db_path = self.vector_db_dir / f"{kb_name}.faiss"
        bm25_path = self.bm25_db_path / f"{kb_name}.pkl"
        document_path = self.documents_dir / f"{kb_name}.json"
        
        if vector_db_path.exists():
            vector_db_path.unlink()
        
        if bm25_path.exists():
            bm25_path.unlink()
        
        if document_path.exists():
            document_path.unlink()
        
        _log.info(f"Deleted knowledge base: {kb_name}")

    def list_knowledge_bases(self) -> List[str]:
        kb_names = []
        for path in self.documents_dir.glob("*.json"):
            kb_names.append(path.stem)
        return sorted(kb_names)