import json
import logging
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

from src.prompts import (
    RephrasedQuestionsPrompt,
    AnswerWithRAGContextNamePrompt,
    AnswerWithRAGContextNumberPrompt,
    AnswerWithRAGContextBooleanPrompt,
    AnswerWithRAGContextNamesPrompt,
    ComparativeAnswerPrompt,
    AnswerSchemaFixPrompt,
    MedicalQuestionPrompt
)

_log = logging.getLogger(__name__)


class QuestionProcessing:
    def __init__(self, config=None):
        self.config = config or self._get_default_config()
        self.llm = OpenAI(
            api_key=os.getenv("LLM_API_KEY", self.config.llm_api_key),
            base_url=os.getenv("LLM_BASE_URL", self.config.llm_base_url)
        )

    def _get_default_config(self):
        from config import MedicalRAGConfig
        return MedicalRAGConfig()

    def extract_companies_from_question(self, question: str) -> List[str]:
        import re
        pattern = r'"([^"]+)"'
        matches = re.findall(pattern, question)
        return matches

    def rephrase_question(self, question: str, companies: List[str]) -> Dict[str, str]:
        if not companies:
            return {}

        system_prompt = RephrasedQuestionsPrompt.system_prompt_with_schema
        user_prompt = RephrasedQuestionsPrompt.user_prompt.format(
            question=question,
            companies=", ".join(f'"{c}"' for c in companies)
        )

        try:
            response = self.llm.chat.completions.create(
                model=self.config.answering_model,
                temperature=0,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"}
            )

            response_text = response.choices[0].message.content.strip()
            result = json.loads(response_text)
            
            rephrased_dict = {}
            for item in result.get("questions", []):
                company_name = item.get("company_name")
                rephrased_question = item.get("question")
                if company_name and rephrased_question:
                    rephrased_dict[company_name] = rephrased_question
            
            return rephrased_dict
        except Exception as e:
            _log.error(f"Error rephrasing question: {e}")
            return {company: question.replace(f'"{company}"', company) for company in companies}

    def determine_question_type(self, question: str) -> str:
        lower_question = question.lower()
        
        if "多少" in lower_question or "金额" in lower_question or "数值" in lower_question or "数量" in lower_question:
            return "number"
        elif "谁" in lower_question or "姓名" in lower_question or "名称" in lower_question:
            return "name"
        elif "是否" in lower_question or "有没有" in lower_question or "是否存在" in lower_question:
            return "boolean"
        elif "哪些" in lower_question or "哪些人" in lower_question or "哪些职位" in lower_question:
            return "names"
        elif '"' in question and ("哪个" in lower_question or "哪家" in lower_question or "比较" in lower_question):
            return "comparative"
        
        return "general"

    def process_single_question(
        self,
        question: str,
        context: str,
        question_type: str = "general"
    ) -> Dict[str, Any]:
        prompts = {
            "name": AnswerWithRAGContextNamePrompt,
            "number": AnswerWithRAGContextNumberPrompt,
            "boolean": AnswerWithRAGContextBooleanPrompt,
            "names": AnswerWithRAGContextNamesPrompt,
            "general": MedicalQuestionPrompt
        }

        prompt_class = prompts.get(question_type, MedicalQuestionPrompt)
        
        system_prompt = prompt_class.system_prompt_with_schema
        user_prompt = prompt_class.user_prompt.format(
            context=context,
            question=question
        )

        try:
            response = self.llm.chat.completions.create(
                model=self.config.answering_model,
                temperature=0,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"}
            )

            response_text = response.choices[0].message.content.strip()
            result = self._fix_json_schema(response_text, system_prompt)
            return result
        except Exception as e:
            _log.error(f"Error processing question: {e}")
            return {
                "step_by_step_analysis": "处理问题时出错",
                "reasoning_summary": "处理问题时出错",
                "relevant_pages": [],
                "final_answer": "N/A"
            }

    def _fix_json_schema(self, response_text: str, system_prompt: str) -> Dict[str, Any]:
        try:
            response_text = response_text.strip()
            if response_text.startswith("```"):
                response_text = response_text[3:]
            if response_text.endswith("```"):
                response_text = response_text[:-3]
            
            return json.loads(response_text.strip())
        except json.JSONDecodeError:
            _log.warning("Failed to parse JSON, attempting to fix...")
            try:
                fix_prompt = AnswerSchemaFixPrompt.user_prompt.format(
                    system_prompt=system_prompt,
                    response=response_text
                )
                
                response = self.llm.chat.completions.create(
                    model=self.config.answering_model,
                    temperature=0,
                    messages=[
                        {"role": "system", "content": AnswerSchemaFixPrompt.system_prompt},
                        {"role": "user", "content": fix_prompt}
                    ],
                    response_format={"type": "json_object"}
                )
                
                return json.loads(response.choices[0].message.content.strip())
            except Exception as e:
                _log.error(f"Failed to fix JSON schema: {e}")
                return {
                    "step_by_step_analysis": "JSON解析失败",
                    "reasoning_summary": "JSON解析失败",
                    "relevant_pages": [],
                    "final_answer": "N/A"
                }

    def process_comparative_question(
        self,
        original_question: str,
        company_answers: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        context = "\n\n".join([
            f"公司: {company}\n答案: {json.dumps(answer, ensure_ascii=False, indent=2)}"
            for company, answer in company_answers.items()
        ])

        system_prompt = ComparativeAnswerPrompt.system_prompt_with_schema
        user_prompt = ComparativeAnswerPrompt.user_prompt.format(
            context=context,
            question=original_question
        )

        try:
            response = self.llm.chat.completions.create(
                model=self.config.answering_model,
                temperature=0,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"}
            )

            response_text = response.choices[0].message.content.strip()
            result = self._fix_json_schema(response_text, system_prompt)
            return result
        except Exception as e:
            _log.error(f"Error processing comparative question: {e}")
            return {
                "step_by_step_analysis": "处理比较问题时出错",
                "reasoning_summary": "处理比较问题时出错",
                "relevant_pages": [],
                "final_answer": "N/A"
            }


class MultiDocumentQA:
    def __init__(self, retriever, question_processor, config=None):
        self.retriever = retriever
        self.question_processor = question_processor
        self.config = config or self._get_default_config()

    def _get_default_config(self):
        from config import MedicalRAGConfig
        return MedicalRAGConfig()

    def retrieve_context(self, kb_name: str, question: str) -> str:
        retrieval_results = self.retriever.retrieve(
            kb_name=kb_name,
            query=question,
            llm_reranking_sample_size=self.config.llm_reranking_sample_size,
            top_n=self.config.top_n_retrieval,
            return_parent_pages=self.config.parent_document_retrieval
        )
        
        context_parts = []
        for result in retrieval_results:
            page_number = result.get('page', '未知')
            text = result.get('text', '')
            chunk_type = result.get('type', 'chunk')
            context_parts.append(f'[{chunk_type}] 来自页面 {page_number}: \n"""\n{text}\n"""')
        
        return "\n\n---\n\n".join(context_parts)

    def process_question_for_single_kb(self, kb_name: str, question: str) -> Dict[str, Any]:
        context = self.retrieve_context(kb_name, question)
        
        if not context:
            return {
                "step_by_step_analysis": f"未找到知识库 '{kb_name}' 的相关信息",
                "reasoning_summary": f"知识库 '{kb_name}' 检索结果为空",
                "relevant_pages": [],
                "final_answer": "N/A"
            }
        
        question_type = self.question_processor.determine_question_type(question)
        answer = self.question_processor.process_single_question(question, context, question_type)
        return answer

    def process_comparative_question(
        self,
        original_question: str,
        kb_names: List[str]
    ) -> Dict[str, Any]:
        companies = self.question_processor.extract_companies_from_question(original_question)
        
        if not companies:
            companies = kb_names

        rephrased_questions = self.question_processor.rephrase_question(original_question, companies)
        
        company_answers = {}
        with ThreadPoolExecutor(max_workers=self.config.parallel_requests) as executor:
            futures = {}
            for company in companies:
                rephrased_question = rephrased_questions.get(company, original_question)
                kb_name = company if company in kb_names else kb_names[0]
                futures[executor.submit(self.process_question_for_single_kb, kb_name, rephrased_question)] = company

            for future in as_completed(futures):
                company = futures[future]
                try:
                    answer = future.result()
                    company_answers[company] = answer
                except Exception as e:
                    _log.error(f"Error processing company {company}: {e}")
                    company_answers[company] = {
                        "step_by_step_analysis": "处理失败",
                        "reasoning_summary": "处理失败",
                        "relevant_pages": [],
                        "final_answer": "N/A"
                    }

        if not company_answers:
            return {
                "step_by_step_analysis": "无法获取任何公司的答案",
                "reasoning_summary": "无法获取任何公司的答案",
                "relevant_pages": [],
                "final_answer": "N/A"
            }

        comparative_answer = self.question_processor.process_comparative_question(
            original_question,
            company_answers
        )
        
        return {
            "comparative_result": comparative_answer,
            "individual_results": company_answers,
            "original_question": original_question,
            "companies": companies
        }

    def process_question(self, question: str, kb_names: List[str]) -> Dict[str, Any]:
        if len(kb_names) == 1:
            return {
                "type": "single",
                "result": self.process_question_for_single_kb(kb_names[0], question)
            }
        
        question_type = self.question_processor.determine_question_type(question)
        
        if question_type == "comparative" or len(kb_names) > 1:
            return {
                "type": "comparative",
                "result": self.process_comparative_question(question, kb_names)
            }
        
        return {
            "type": "single",
            "result": self.process_question_for_single_kb(kb_names[0], question)
        }