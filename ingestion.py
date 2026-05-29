import os
import json
import pickle
from typing import List, Union
from pathlib import Path
from tqdm import tqdm

from openai import OpenAI
from rank_bm25 import BM25Okapi
import faiss
import numpy as np
from tenacity import retry, wait_fixed, stop_after_attempt
from config import MedicalRAGConfig


class BM25Ingestor:
    def __init__(self):
        pass

    def create_bm25_index(self, chunks: List[str]) -> BM25Okapi:
        tokenized_chunks = [chunk.split() for chunk in chunks]
        return BM25Okapi(tokenized_chunks)

    def process_documents(self, documents_dir: Path, output_dir: Path):
        output_dir.mkdir(parents=True, exist_ok=True)
        all_document_paths = list(documents_dir.glob("*.json"))

        for document_path in tqdm(all_document_paths, desc="Creating BM25 indices"):
            with open(document_path, 'r', encoding='utf-8') as f:
                document_data = json.load(f)

            text_chunks = [chunk['text'] for chunk in document_data.get('content', {}).get('chunks', [])]
            if not text_chunks:
                continue

            bm25_index = self.create_bm25_index(text_chunks)

            kb_name = document_data.get("kb_name", document_path.stem)
            output_file = output_dir / f"{kb_name}.pkl"
            with open(output_file, 'wb') as f:
                pickle.dump(bm25_index, f)

        print(f"Created BM25 indices for {len(all_document_paths)} documents")


class VectorDBIngestor:
    def __init__(self, config: MedicalRAGConfig = None):
        self.config = config or MedicalRAGConfig()
        self.llm = self._set_up_llm()

    def _set_up_llm(self):
        llm = OpenAI(
            api_key=self.config.embedding_api_key,
            base_url=self.config.embedding_base_url,
            timeout=30,
            max_retries=2
        )
        return llm

    def _get_embeddings(self, texts: Union[str, List[str]]) -> List[List[float]]:
        if isinstance(texts, str) and not texts.strip():
            raise ValueError("Input text cannot be empty")

        if isinstance(texts, list):
            text_batches = [texts[i:i + self.config.batch_size] for i in range(0, len(texts), self.config.batch_size)]
        else:
            text_batches = [[texts]]

        all_embeddings = []
        for batch_idx, batch in enumerate(text_batches):
            try:
                response = self.llm.embeddings.create(
                    input=batch,
                    model=self.config.embedding_model,
                    dimensions=self.config.embedding_dimensions
                )
                embeddings = [embedding.embedding for embedding in response.data]
                all_embeddings.extend(embeddings)
            except Exception as e:
                print(f"Error getting embeddings for batch {batch_idx}: {e}")
                raise RuntimeError(f"Failed to get embeddings for batch {batch_idx}: {str(e)}")

        return all_embeddings

    def _create_vector_index(self, embeddings: List[List[float]]) -> faiss.Index:
        embeddings_array = np.array(embeddings, dtype=np.float32)
        dimension = len(embeddings[0])
        n_vectors = len(embeddings)

        if n_vectors < 100:
            index = faiss.IndexFlatIP(dimension)
        else:
            nlist = min(n_vectors // 10, 100)
            quantizer = faiss.IndexFlatIP(dimension)
            index = faiss.IndexIVFFlat(quantizer, dimension, nlist)
            if not index.is_trained:
                index.train(embeddings_array)

        faiss.normalize_L2(embeddings_array)
        index.add(embeddings_array)
        return index

    def _process_document(self, document: dict) -> faiss.Index:
        text_chunks = [chunk['text'] for chunk in document.get('content', {}).get('chunks', [])]
        if not text_chunks:
            return None

        embeddings = self._get_embeddings(text_chunks)
        if not embeddings:
            return None

        index = self._create_vector_index(embeddings)
        return index

    def process_documents(self, documents_dir: Path, output_dir: Path):
        all_document_paths = list(documents_dir.glob("*.json"))

        for document_path in tqdm(all_document_paths, desc="Creating vector indices"):
            with open(document_path, 'r', encoding='utf-8') as f:
                document_data = json.load(f)

            index = self._process_document(document_data)
            if index is None:
                continue

            kb_name = document_data.get("kb_name", document_path.stem)
            
            import hashlib
            safe_kb_name = hashlib.md5(kb_name.encode('utf-8')).hexdigest()
            
            vector_db_root = Path("vector_databases")
            safe_output_dir = vector_db_root / safe_kb_name
            safe_output_dir.mkdir(parents=True, exist_ok=True)
            
            faiss_file_path = safe_output_dir / "index.faiss"
            
            faiss.write_index(index, str(faiss_file_path))
            
            kb_info_path = safe_output_dir / "kb_info.json"
            with open(kb_info_path, 'w', encoding='utf-8') as f:
                json.dump({"kb_name": kb_name, "safe_name": safe_kb_name}, f)

        print(f"Created vector indices for {len(all_document_paths)} documents")


class HybridIngestor:
    def __init__(self, config: MedicalRAGConfig = None):
        self.config = config or MedicalRAGConfig()
        self.vector_ingestor = VectorDBIngestor(config)
        self.bm25_ingestor = BM25Ingestor()

    def process_documents(self, documents_dir: Path, vector_output_dir: Path, bm25_output_dir: Path):
        vector_output_dir.mkdir(parents=True, exist_ok=True)
        bm25_output_dir.mkdir(parents=True, exist_ok=True)
        
        print("Creating vector indices...")
        self.vector_ingestor.process_documents(documents_dir, vector_output_dir)

        print("Creating BM25 indices...")
        self.bm25_ingestor.process_documents(documents_dir, bm25_output_dir)

        print("Hybrid indices created successfully")


def build_indices_for_kb(kb_dir: Path, config: MedicalRAGConfig = None):
    config = config or MedicalRAGConfig()

    documents_dir = kb_dir / "documents"
    vector_db_dir = kb_dir / "vector_dbs"
    bm25_db_dir = kb_dir / "bm25_dbs"

    documents_dir.mkdir(parents=True, exist_ok=True)
    vector_db_dir.mkdir(parents=True, exist_ok=True)
    bm25_db_dir.mkdir(parents=True, exist_ok=True)

    ingestor = HybridIngestor(config)
    ingestor.process_documents(documents_dir, vector_db_dir, bm25_db_dir)

    return {
        "vector_db_dir": vector_db_dir,
        "bm25_db_dir": bm25_db_dir,
        "documents_dir": documents_dir
    }