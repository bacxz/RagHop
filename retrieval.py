import json
import logging
from typing import List, Tuple, Dict, Union
from rank_bm25 import BM25Okapi
import pickle
from pathlib import Path
import faiss
from openai import OpenAI
import os
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from config import MedicalRAGConfig, RunConfig
from prompts import RerankingPrompt

_log = logging.getLogger(__name__)


class BM25Retriever:
    def __init__(self, bm25_db_path: Path, documents_dir: Path):
        self.bm25_db_path = bm25_db_path
        self.documents_dir = documents_dir

    def retrieve(self, kb_name: str, query: str, top_n: int = 5, return_parent_pages: bool = False) -> List[Dict]:
        document_path = None
        for path in self.documents_dir.glob("*.json"):
            with open(path, 'r', encoding='utf-8') as f:
                doc = json.load(f)
                if doc.get("kb_name") == kb_name:
                    document_path = path
                    document = doc
                    break

        if document_path is None:
            _log.warning(f"No document found for knowledge base '{kb_name}'")
            return []

        chunks = document.get("content", {}).get("chunks", [])
        pages = document.get("content", {}).get("pages", [])

        if not chunks:
            _log.warning(f"No chunks found for knowledge base '{kb_name}'")
            return []

        bm25_path = self.bm25_db_path / f"{kb_name}.pkl"
        if not bm25_path.exists():
            _log.warning(f"No BM25 index found for '{kb_name}'")
            return []

        with open(bm25_path, 'rb') as f:
            bm25_index = pickle.load(f)

        tokenized_query = query.split()
        scores = bm25_index.get_scores(tokenized_query)

        actual_top_n = min(top_n, len(scores), len(chunks))
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:actual_top_n]

        retrieval_results = []
        seen_pages = set()

        for index in top_indices:
            if index < 0 or index >= len(chunks):
                _log.warning(f"Invalid index {index} for chunks list of length {len(chunks)}")
                continue
            
            score = round(float(scores[index]), 4)
            chunk = chunks[index]
            parent_page = next((page for page in pages if page["page"] == chunk["page"]), None)

            if return_parent_pages:
                if parent_page and parent_page["page"] not in seen_pages:
                    seen_pages.add(parent_page["page"])
                    result = {
                        "distance": score,
                        "page": parent_page["page"],
                        "text": parent_page["text"],
                        "chunk_id": chunk.get("id"),
                        "type": "parent_page"
                    }
                    retrieval_results.append(result)
            else:
                result = {
                    "distance": score,
                    "page": chunk["page"],
                    "text": chunk["text"],
                    "chunk_id": chunk.get("id"),
                    "type": "chunk"
                }
                retrieval_results.append(result)

        return retrieval_results


class VectorRetriever:
    def __init__(self, vector_db_dir: Path, documents_dir: Path, config: MedicalRAGConfig = None):
        self.vector_db_dir = vector_db_dir
        self.documents_dir = documents_dir
        self.config = config or MedicalRAGConfig()
        self.llm = self._set_up_llm()
        self.all_dbs = self._load_dbs()

    def _set_up_llm(self):
        llm = OpenAI(
            api_key=self.config.embedding_api_key,
            base_url=self.config.embedding_base_url,
            timeout=None,
            max_retries=2
        )
        return llm

    def _load_dbs(self):
        all_dbs = []
        all_documents_paths = list(self.documents_dir.glob('*.json'))
        
        import hashlib
        vector_db_root = Path("vector_databases")
        
        for document_path in all_documents_paths:
            try:
                with open(document_path, 'r', encoding='utf-8') as f:
                    document = json.load(f)
            except Exception as e:
                _log.error(f"Error loading JSON from {document_path.name}: {e}")
                continue

            if not (isinstance(document, dict) and "content" in document):
                _log.warning(f"Skipping {document_path.name}: does not match expected schema.")
                continue

            kb_name = document.get("kb_name", document_path.stem)
            safe_kb_name = hashlib.md5(kb_name.encode('utf-8')).hexdigest()
            
            faiss_path = vector_db_root / safe_kb_name / "index.faiss"
            
            if not faiss_path.exists():
                _log.warning(f"No matching vector DB found for document {document_path.name}")
                continue

            try:
                vector_db = faiss.read_index(str(faiss_path))
            except Exception as e:
                _log.error(f"Error reading vector DB for {document_path.name}: {e}")
                continue

            report = {
                "name": kb_name,
                "vector_db": vector_db,
                "document": document
            }
            all_dbs.append(report)
        return all_dbs

    def _get_embedding(self, text: str) -> np.ndarray:
        embedding = self.llm.embeddings.create(
            input=text,
            model=self.config.embedding_model,
            dimensions=self.config.embedding_dimensions
        )
        return np.array(embedding.data[0].embedding, dtype=np.float32)

    def retrieve_by_kb_name(self, kb_name: str, query: str, top_n: int = 10, return_parent_pages: bool = False) -> List[Dict]:
        target_report = None
        for report in self.all_dbs:
            document = report.get("document", {})
            if document.get("kb_name") == kb_name:
                target_report = report
                break

        if target_report is None:
            _log.warning(f"No report found for knowledge base '{kb_name}'")
            return []

        document = target_report["document"]
        vector_db = target_report["vector_db"]
        chunks = document.get("content", {}).get("chunks", [])
        pages = document.get("content", {}).get("pages", [])

        if not chunks:
            _log.warning(f"No chunks found for knowledge base '{kb_name}'")
            return []

        actual_top_n = min(top_n, len(chunks), vector_db.ntotal)

        if actual_top_n == 0:
            _log.warning(f"No vectors available for knowledge base '{kb_name}'")
            return []

        embedding = self._get_embedding(query)
        embedding_array = embedding.reshape(1, -1)
        distances, indices = vector_db.search(x=embedding_array, k=actual_top_n)

        retrieval_results = []
        seen_pages = set()

        for distance, index in zip(distances[0], indices[0]):
            distance = round(float(distance), 4)
            if index < 0 or index >= len(chunks):
                _log.warning(f"Invalid index {index} for chunks list of length {len(chunks)}")
                continue
            chunk = chunks[index]
            parent_page = next((page for page in pages if page["page"] == chunk["page"]), None)

            if return_parent_pages:
                if parent_page and parent_page["page"] not in seen_pages:
                    seen_pages.add(parent_page["page"])
                    result = {
                        "distance": distance,
                        "page": parent_page["page"],
                        "text": parent_page["text"],
                        "chunk_id": chunk.get("id"),
                        "type": "parent_page"
                    }
                    retrieval_results.append(result)
            else:
                result = {
                    "distance": distance,
                    "page": chunk["page"],
                    "text": chunk["text"],
                    "chunk_id": chunk.get("id"),
                    "type": "chunk"
                }
                retrieval_results.append(result)

        return retrieval_results

    def retrieve_all(self, kb_name: str) -> List[Dict]:
        target_report = None
        for report in self.all_dbs:
            document = report.get("document", {})
            if document.get("kb_name") == kb_name:
                target_report = report
                break

        if target_report is None:
            return []

        document = target_report["document"]
        pages = document.get("content", {}).get("pages", [])

        all_pages = []
        for page in sorted(pages, key=lambda p: p["page"]):
            result = {
                "distance": 0.5,
                "page": page["page"],
                "text": page["text"],
                "type": "full_page"
            }
            all_pages.append(result)

        return all_pages


class LLMReranker:
    def __init__(self, config: MedicalRAGConfig = None):
        self.config = config or MedicalRAGConfig()
        self.llm = OpenAI(
            api_key=self.config.llm_api_key,
            base_url=self.config.llm_base_url
        )
        self.system_prompt_single = RerankingPrompt.system_prompt_rerank_single_block
        self.system_prompt_multiple = RerankingPrompt.system_prompt_rerank_multiple_blocks
        self.schema_single = RerankingPrompt.RetrievalRankingSingleBlock
        self.schema_multiple = RerankingPrompt.RetrievalRankingMultipleBlocks

    def get_rank_for_single_block(self, query: str, retrieved_document: str) -> dict:
        user_prompt = f'\nHere is the query:\n"{query}"\n\nHere is the retrieved text block:\n"""\n{retrieved_document}\n"""\n\nPlease provide your response as a JSON object with "relevance_score" and "reasoning" fields.'

        completion = self.llm.chat.completions.create(
            model="qwen-plus",
            temperature=0,
            messages=[
                {"role": "system", "content": self.system_prompt_single},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"}
        )

        response_text = completion.choices[0].message.content
        try:
            import json
            response_dict = json.loads(response_text)
            return response_dict
        except json.JSONDecodeError:
            return {"relevance_score": 0.5, "reasoning": "Failed to parse response"}

    def get_rank_for_multiple_blocks(self, query: str, retrieved_documents: List[str]) -> dict:
        formatted_blocks = "\n\n---\n\n".join([f'Block {i+1}:\n\n"""\n{text}\n"""' for i, text in enumerate(retrieved_documents)])
        user_prompt = (
            f"Here is the query: \"{query}\"\n\n"
            "Here are the retrieved text blocks:\n"
            f"{formatted_blocks}\n\n"
            f"You should provide exactly {len(retrieved_documents)} rankings, in order.\n\n"
            'Please provide your response as a JSON object with "block_rankings" array containing objects with "relevance_score" and "reasoning" fields.'
        )

        completion = self.llm.chat.completions.create(
            model="qwen-plus",
            temperature=0,
            messages=[
                {"role": "system", "content": self.system_prompt_multiple},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"}
        )

        response_text = completion.choices[0].message.content
        try:
            import json
            response_dict = json.loads(response_text)
            return response_dict
        except json.JSONDecodeError:
            return {"block_rankings": [{"relevance_score": 0.5, "reasoning": "Failed to parse"} for _ in retrieved_documents]}

    def rerank_documents(self, query: str, documents: list, documents_batch_size: int = 4, llm_weight: float = 0.7) -> list:
        doc_batches = [documents[i:i + documents_batch_size] for i in range(0, len(documents), documents_batch_size)]
        vector_weight = 1 - llm_weight

        if documents_batch_size == 1:
            def process_single_doc(doc):
                ranking = self.get_rank_for_single_block(query, doc['text'])
                doc_with_score = doc.copy()
                doc_with_score["relevance_score"] = ranking.get("relevance_score", 0.5)
                doc_with_score["combined_score"] = round(
                    llm_weight * ranking.get("relevance_score", 0.5) +
                    vector_weight * doc['distance'],
                    4
                )
                return doc_with_score

            with ThreadPoolExecutor() as executor:
                all_results = list(executor.map(process_single_doc, documents))
        else:
            def process_batch(batch):
                texts = [doc['text'] for doc in batch]
                rankings = self.get_rank_for_multiple_blocks(query, texts)
                results = []
                block_rankings = rankings.get('block_rankings', [])

                if len(block_rankings) < len(batch):
                    for _ in range(len(batch) - len(block_rankings)):
                        block_rankings.append({
                            "relevance_score": 0.0,
                            "reasoning": "Default ranking due to missing response"
                        })

                for doc, rank in zip(batch, block_rankings):
                    doc_with_score = doc.copy()
                    doc_with_score["relevance_score"] = rank.get("relevance_score", 0.5)
                    doc_with_score["combined_score"] = round(
                        llm_weight * rank.get("relevance_score", 0.5) +
                        vector_weight * doc['distance'],
                        4
                    )
                    results.append(doc_with_score)
                return results

            with ThreadPoolExecutor() as executor:
                batch_results = list(executor.map(process_batch, doc_batches))

            all_results = []
            for batch in batch_results:
                all_results.extend(batch)

        all_results.sort(key=lambda x: x["combined_score"], reverse=True)
        return all_results


class HybridRetriever:
    def __init__(self, vector_db_dir: Path, documents_dir: Path, bm25_db_path: Path = None, config: MedicalRAGConfig = None):
        self.config = config or MedicalRAGConfig()
        self.vector_retriever = VectorRetriever(vector_db_dir, documents_dir, config)
        self.reranker = LLMReranker(config)
        self.bm25_retriever = None
        if bm25_db_path and self.config.use_bm25:
            self.bm25_retriever = BM25Retriever(bm25_db_path, documents_dir)

    def retrieve(
        self,
        kb_name: str,
        query: str,
        llm_reranking_sample_size: int = 20,
        documents_batch_size: int = 4,
        top_n: int = 10,
        llm_weight: float = 0.7,
        return_parent_pages: bool = True,
        use_bm25: bool = False
    ) -> List[Dict]:
        vector_results = self.vector_retriever.retrieve_by_kb_name(
            kb_name=kb_name,
            query=query,
            top_n=llm_reranking_sample_size,
            return_parent_pages=return_parent_pages
        )

        if use_bm25 and self.bm25_retriever:
            bm25_results = self.bm25_retriever.retrieve(
                kb_name=kb_name,
                query=query,
                top_n=llm_reranking_sample_size // 2,
                return_parent_pages=return_parent_pages
            )
            vector_results.extend(bm25_results)
            seen_texts = set()
            unique_results = []
            for result in vector_results:
                text_key = result['text'][:100]
                if text_key not in seen_texts:
                    seen_texts.add(text_key)
                    unique_results.append(result)
            vector_results = unique_results

        if self.config.llm_reranking:
            reranked_results = self.reranker.rerank_documents(
                query=query,
                documents=vector_results,
                documents_batch_size=documents_batch_size,
                llm_weight=llm_weight
            )
            return reranked_results[:top_n]

        return vector_results[:top_n]


class MultiHopRetriever:
    def __init__(self, vector_db_dir: Path, documents_dir: Path, config: MedicalRAGConfig = None):
        self.config = config or MedicalRAGConfig()
        self.hybrid_retriever = HybridRetriever(vector_db_dir, documents_dir, config=config)

    def retrieve_with_reasoning(self, kb_name: str, query: str, max_hops: int = 3) -> Dict:
        all_chunks = []
        all_queries = [query]
        reasoning_steps = []

        initial_chunks = self.hybrid_retriever.retrieve(
            kb_name=kb_name,
            query=query,
            llm_reranking_sample_size=self.config.llm_reranking_sample_size,
            top_n=self.config.top_n_retrieval,
            return_parent_pages=self.config.parent_document_retrieval
        )
        all_chunks.extend(initial_chunks)

        reasoning = self._generate_reasoning(query, initial_chunks, hop_number=0)
        reasoning_steps.append(reasoning)

        hop = 1
        while hop < max_hops and not reasoning.get("is_sufficient", False) and reasoning.get("follow_up_queries"):
            hop_chunks = []

            for follow_up_query in reasoning["follow_up_queries"]:
                all_queries.append(follow_up_query)
                follow_up_chunks = self.hybrid_retriever.retrieve(
                    kb_name=kb_name,
                    query=follow_up_query,
                    top_n=self.config.refined_candidates,
                    return_parent_pages=self.config.parent_document_retrieval
                )
                hop_chunks.extend(follow_up_chunks)
                all_chunks.extend(follow_up_chunks)

            reasoning = self._generate_reasoning(query, hop_chunks, all_queries[:-1], hop)
            reasoning_steps.append(reasoning)
            hop += 1

        return {
            "chunks": all_chunks,
            "queries": all_queries,
            "reasoning_steps": reasoning_steps
        }

    def _generate_reasoning(self, query: str, chunks: List[Dict], previous_queries: List[str] = None, hop_number: int = 0) -> Dict:
        llm = OpenAI(
            api_key=self.config.llm_api_key,
            base_url=self.config.llm_base_url
        )

        chunks_text = "\n\n".join([f"[Chunk {i+1}]: {chunk['text'][:500]}" for i, chunk in enumerate(chunks[:5])])
        previous_queries_text = "\n".join([f"Q{i+1}: {q}" for i, q in enumerate(previous_queries or [])])

        system_prompt = """
你是医疗信息检索的专家分析系统。
你的任务是分析检索到的信息，识别缺失内容，并提出后续查询来填补信息缺口。

重点关注医疗领域知识，如疾病诊断、治疗方法、药物信息、医学研究等。
"""

        user_prompt = f"""
## 原始查询
{query}

## 先前查询（如果有）
{previous_queries_text if previous_queries else "无"}

## 检索到的信息（跳数 {hop_number}）
{chunks_text if chunks_text else "未检索到信息"}

## 你的任务
1. 分析已检索到的信息与原始查询的关系
2. 确定能够更完整回答查询的特定缺失信息
3. 提出1-3个针对性的后续查询
4. 确定当前信息是否足够回答原始查询

以JSON格式回答，包含以下字段:
- analysis: 对当前信息的详细分析
- missing_info: 特定缺失信息的列表
- follow_up_queries: 1-3个具体的后续查询
- is_sufficient: 表示信息是否足够的布尔值
"""

        try:
            response = llm.chat.completions.create(
                model=self.config.answering_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"}
            )
            reasoning_text = response.choices[0].message.content.strip()
            import json
            reasoning = json.loads(reasoning_text)
            required_keys = ["analysis", "missing_info", "follow_up_queries", "is_sufficient"]
            for key in required_keys:
                if key not in reasoning:
                    reasoning[key] = [] if key != "is_sufficient" else False
            return reasoning
        except Exception as e:
            _log.error(f"Reasoning generation error: {e}")
            return {
                "analysis": "分析过程出错",
                "missing_info": [],
                "follow_up_queries": [],
                "is_sufficient": False
            }


def format_retrieval_results(retrieval_results: List[Dict]) -> str:
    if not retrieval_results:
        return ""

    context_parts = []
    for result in retrieval_results:
        page_number = result.get('page', '未知')
        text = result.get('text', '')
        chunk_type = result.get('type', 'chunk')
        context_parts.append(f'[{chunk_type}] 来自页面 {page_number}: \n"""\n{text}\n"""')

    return "\n\n---\n\n".join(context_parts)