from dataclasses import dataclass, field
from typing import Literal, Optional
from pathlib import Path
import os


def _env(key: str, default: str = "") -> str:
    """从环境变量读取值，未设置时返回 default"""
    return os.environ.get(key, default)

class Config():
    retriever_topd = 3
    retriever_topt = 6
    retriever_maxlen = 128
    retriever_topk = 5
    bert_path = '/workspace/model/embedding/tao-8k'
    recall_way = 'embed'

    generator_max_source_length = 767
    generator_max_target_length = 256
    generator_model_max_length = 1024

    use_api = True
    api_key = _env("EMBEDDING_API_KEY", "")
    base_url = _env("EMBEDDING_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    model_name = "text-embedding-v3"
    dimensions = 1024
    batch_size = 10

    llm_api_key = _env("LLM_API_KEY", "")
    llm_base_url = _env("LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    llm_model = "qwen-plus"

    kb_base_dir = "knowledge_bases"
    default_kb = "default"
    output_dir = "output_files"


@dataclass
class MedicalRAGConfig:
    parent_document_retrieval: bool = True
    llm_reranking: bool = True
    llm_reranking_sample_size: int = 20
    llm_reranking_batch_size: int = 4
    llm_weight: float = 0.7
    top_n_retrieval: int = 10
    use_bm25: bool = True
    use_vector_db: bool = True
    use_serialized_tables: bool = True
    chunk_size: int = 300
    chunk_overlap: int = 50
    parallel_requests: int = 10
    api_provider: str = "openai"
    answering_model: str = "qwen-plus"
    full_context: bool = False
    max_hops: int = 3
    initial_candidates: int = 5
    refined_candidates: int = 3
    verbose: bool = False
    batch_size: int = 10

    embedding_api_key: str = _env("EMBEDDING_API_KEY", "")
    embedding_base_url: str = _env("EMBEDDING_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    embedding_model: str = "text-embedding-v3"
    embedding_dimensions: int = 1024

    llm_api_key: str = _env("LLM_API_KEY", "")
    llm_base_url: str = _env("LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")

    kb_base_dir: str = "knowledge_bases"
    default_kb: str = "medical_kb"
    output_dir: str = "output_files"
    debug_data_dir: str = "debug_data"

    medical_domain: str = "general"
    enable_medical_reasoning: bool = True
    enable_symptom_analysis: bool = True
    enable_drug_interaction_check: bool = True
    enable_diagnosis_support: bool = True


@dataclass
class RunConfig:
    use_serialized_tables: bool = False
    parent_document_retrieval: bool = True
    use_vector_dbs: bool = True
    use_bm25_db: bool = True
    llm_reranking: bool = True
    llm_reranking_sample_size: int = 20
    llm_reranking_batch_size: int = 4
    llm_weight: float = 0.7
    top_n_retrieval: int = 10
    parallel_requests: int = 10
    answering_model: str = "qwen-plus"
    api_provider: str = "openai"
    full_context: bool = False
    config_suffix: str = ""
    max_hops: int = 3
    medical_domain_specific: bool = True


base_config = RunConfig(
    parallel_requests=10,
    config_suffix="_base"
)

medical_standard_config = RunConfig(
    parent_document_retrieval=True,
    llm_reranking=True,
    parallel_requests=15,
    answering_model="qwen-plus",
    config_suffix="_medical_standard"
)

medical_advanced_config = RunConfig(
    use_serialized_tables=True,
    parent_document_retrieval=True,
    llm_reranking=True,
    llm_reranking_sample_size=30,
    top_n_retrieval=15,
    parallel_requests=20,
    answering_model="qwen-max",
    config_suffix="_medical_advanced"
)

medical_multi_hop_config = RunConfig(
    use_serialized_tables=True,
    parent_document_retrieval=True,
    llm_reranking=True,
    llm_reranking_sample_size=30,
    top_n_retrieval=15,
    parallel_requests=20,
    answering_model="qwen-max",
    max_hops=3,
    config_suffix="_medical_multi_hop"
)

configs = {
    "base": base_config,
    "medical_standard": medical_standard_config,
    "medical_advanced": medical_advanced_config,
    "medical_multi_hop": medical_multi_hop_config
}


@dataclass
class MedicalPromptConfig:
    domain: str = "medical"
    enable_cot: bool = True
    enable_structured_output: bool = True
    min_analysis_steps: int = 5
    min_analysis_words: int = 150
    enable_page_reference: bool = True
    enable_confidence_score: bool = True


MEDICAL_QUESTION_TYPES = {
    "symptom": "症状相关问题",
    "diagnosis": "诊断相关问题",
    "treatment": "治疗相关问题",
    "drug": "药物相关问题",
    "prognosis": "预后相关问题",
    "prevention": "预防相关问题",
    "comparison": "比较类问题",
    "general": "一般医疗问题"
}

MEDICAL_ENTITIES = {
    "disease": "疾病名称",
    "symptom": "症状描述",
    "drug": "药物名称",
    "dosage": "剂量信息",
    "procedure": "医疗程序/手术",
    "test": "检查/检验项目",
    "body_part": "身体部位",
    "patient_group": "患者群体"
}