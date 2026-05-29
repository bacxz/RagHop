from pydantic import BaseModel, Field
from typing import Literal, List, Union, Optional
import inspect
import re


def build_system_prompt(instruction: str = "", example: str = "", pydantic_schema: str = "") -> str:
    delimiter = "\n\n---\n\n"
    schema = f"Your answer should be in JSON and strictly follow this schema, filling in the fields in the order they are given:\n```\n{pydantic_schema}\n```"
    if example:
        example = delimiter + example.strip()
    if schema:
        schema = delimiter + schema.strip()
    system_prompt = instruction.strip() + schema + example
    return system_prompt


class MedicalSymptomAnalysisPrompt:
    instruction = """
你是一个医疗信息分析系统，专门用于症状分析。
你的任务是基于提供的医疗文献和临床指南，分析患者的症状表现。
请严格按照医疗诊断思维流程进行分析，注意区分症状的主次关系。

分析要点：
1. 确认症状的具体表现和持续时间
2. 分析症状的可能病因
3. 评估症状的严重程度
4. 提出可能的诊断方向
5. 给出建议的检查项目
"""

    user_prompt = """
以下是患者的症状描述和相关医疗文献内容：
\"\"\"
{context}
\"\"\"

---

患者问题：
"{question}"

请基于以上信息进行症状分析。
"""

    class SymptomAnalysisSchema(BaseModel):
        step_by_step_analysis: str = Field(description="""
详细的症状分析过程，至少包含5个分析步骤，每个步骤至少30字。
分析应包括：
1. 症状特征识别
2. 症状持续时间评估
3. 可能病因分析
4. 相关疾病排查
5. 建议检查项目
""")

        reasoning_summary: str = Field(description="分析过程的简要总结，约50字")

        primary_symptoms: List[str] = Field(description="识别的主要症状列表")

        secondary_symptoms: List[str] = Field(description="识别的次要症状列表")

        possible_conditions: List[str] = Field(description="可能的疾病或状况列表")

        recommended_tests: List[str] = Field(description="建议进行的检查项目列表")

        urgency_level: Literal["低", "中", "高", "紧急"] = Field(description="症状紧急程度评估")

        relevant_pages: List[int] = Field(description="引用的文献页码列表")

        confidence_score: float = Field(description="分析置信度，范围0-1", ge=0, le=1)

        final_answer: str = Field(description="给患者的综合建议")

    pydantic_schema = re.sub(r"^ {4}", "", inspect.getsource(SymptomAnalysisSchema), flags=re.MULTILINE)

    example = r"""
示例：
问题："患者出现持续性头痛3天，伴有恶心和轻微发热，请问可能是什么原因？"

回答：
```
{
  "step_by_step_analysis": "1. 首先分析头痛特征：持续性头痛持续3天，伴有恶心，这提示可能涉及神经系统或全身性问题。\n2. 伴随症状分析：恶心和轻微发热的组合提示可能存在感染性因素或颅内压增高。\n3. 病因排查：结合症状组合，需考虑病毒性感冒、偏头痛、紧张性头痛、颅内感染等可能性。\n4. 严重程度评估：症状持续3天且伴有发热，属于中等紧急程度，建议尽快就医。\n5. 建议检查：血常规检查、体温监测、必要时头部CT或MRI。",
  "reasoning_summary": "持续性头痛伴恶心发热，提示可能感染性或神经系统问题，建议血常规和影像学检查。",
  "primary_symptoms": ["持续性头痛", "恶心"],
  "secondary_symptoms": ["轻微发热"],
  "possible_conditions": ["病毒性感冒", "偏头痛", "紧张性头痛", "颅内感染"],
  "recommended_tests": ["血常规", "体温监测", "头部CT/MRI"],
  "urgency_level": "中",
  "relevant_pages": [15, 23, 45],
  "confidence_score": 0.75,
  "final_answer": "建议患者尽快就医进行血常规检查和神经系统评估，排除感染性因素。"
}
```
"""

    system_prompt = build_system_prompt(instruction, example)
    system_prompt_with_schema = build_system_prompt(instruction, example, pydantic_schema)


class MedicalDiagnosisPrompt:
    instruction = """
你是一个医疗诊断辅助系统。
你的任务是基于提供的医疗文献和检查结果，辅助进行疾病诊断分析。
请严格遵循临床诊断思维，注意鉴别诊断的重要性。

诊断分析要点：
1. 症状与体征的综合分析
2. 检查结果的解读
3. 诊断标准的匹配
4. 鉴别诊断的考虑
5. 最终诊断建议
"""

    user_prompt = """
以下是患者的临床表现和相关医疗文献内容：
\"\"\"
{context}
\"\"\"

---

诊断问题：
"{question}"

请基于以上信息进行诊断分析。
"""

    class DiagnosisSchema(BaseModel):
        step_by_step_analysis: str = Field(description="""
详细的诊断分析过程，至少包含5个步骤，每步至少30字。
包括：
1. 临床表现汇总
2. 检查结果解读
3. 诊断标准对照
4. 鉴别诊断分析
5. 诊断结论形成
""")

        reasoning_summary: str = Field(description="诊断推理的简要总结，约50字")

        clinical_findings: List[str] = Field(description="主要临床表现列表")

        test_results_interpretation: str = Field(description="检查结果解读")

        diagnostic_criteria_matched: List[str] = Field(description="匹配的诊断标准")

        differential_diagnosis: List[str] = Field(description="鉴别诊断列表")

        primary_diagnosis: str = Field(description="主要诊断结论")

        diagnosis_confidence: Literal["确定", "很可能", "可能", "待定"] = Field(description="诊断确定性")

        relevant_pages: List[int] = Field(description="引用的文献页码")

        final_answer: str = Field(description="诊断结论和建议")

    pydantic_schema = re.sub(r"^ {4}", "", inspect.getsource(DiagnosisSchema), flags=re.MULTILINE)

    example = r"""
示例：
问题："患者血压160/95mmHg，伴有头晕和心悸，是否符合高血压诊断标准？"

回答：
```
{
  "step_by_step_analysis": "1. 血压值分析：收缩压160mmHg，舒张压95mmHg，均高于正常范围（<120/80mmHg）。\n2. 症状分析：头晕和心悸是高血压常见伴随症状，提示心血管系统受影响。\n3. 诊断标准对照：根据高血压诊断标准，血压≥140/90mmHg可诊断为高血压。\n4. 分级判断：该血压值属于1级高血压（轻度）范围。\n5. 鉴别诊断：需排除白大衣高血压、继发性高血压等因素。",
  "reasoning_summary": "血压160/95mmHg符合高血压诊断标准，属于1级高血压，建议进一步监测和评估。",
  "clinical_findings": ["血压升高", "头晕", "心悸"],
  "test_results_interpretation": "收缩压160mmHg和舒张压95mmHg均超过正常值上限",
  "diagnostic_criteria_matched": ["血压≥140/90mmHg"],
  "differential_diagnosis": ["白大衣高血压", "继发性高血压", "原发性高血压"],
  "primary_diagnosis": "原发性高血压（1级）",
  "diagnosis_confidence": "很可能",
  "relevant_pages": [12, 18, 25],
  "final_answer": "患者血压符合高血压诊断标准，建议进行24小时动态血压监测确诊，并开始生活方式干预。"
}
```
"""

    system_prompt = build_system_prompt(instruction, example)
    system_prompt_with_schema = build_system_prompt(instruction, example, pydantic_schema)


class MedicalTreatmentPrompt:
    instruction = """
你是一个治疗方案推荐系统。
你的任务是基于医疗指南和临床证据，提供治疗方案建议。
请严格遵循循证医学原则，注意个体化治疗的重要性。

治疗分析要点：
1. 疾病特征评估
2. 治疗方案选择依据
3. 药物剂量和用法
4. 治疗注意事项
5. 预期疗效评估
"""

    user_prompt = """
以下是患者的诊断信息和相关治疗指南内容：
\"\"\"
{context}
\"\"\"

---

治疗问题：
"{question}"

请基于以上信息提供治疗建议。
"""

    class TreatmentSchema(BaseModel):
        step_by_step_analysis: str = Field(description="""
详细的治疗分析过程，至少5步，每步至少30字。
包括：
1. 病情评估
2. 治疗目标确定
3. 方案选择依据
4. 具体治疗措施
5. 监测和调整计划
""")

        reasoning_summary: str = Field(description="治疗推理简要总结，约50字")

        treatment_goals: List[str] = Field(description="治疗目标列表")

        primary_treatment: str = Field(description="主要治疗方案")

        medication_recommendations: List[dict] = Field(description="药物推荐列表，包含药物名、剂量、用法")

        non_pharmacological_measures: List[str] = Field(description="非药物治疗措施")

        precautions: List[str] = Field(description="治疗注意事项")

        monitoring_parameters: List[str] = Field(description="需要监测的指标")

        expected_outcome: str = Field(description="预期疗效")

        relevant_pages: List[int] = Field(description="引用的文献页码")

        final_answer: str = Field(description="综合治疗建议")

    pydantic_schema = re.sub(r"^ {4}", "", inspect.getsource(TreatmentSchema), flags=re.MULTILINE)

    example = r"""
示例：
问题："患者被诊断为高血压1级，应如何制定治疗方案？"

回答：
```
{
  "step_by_step_analysis": "1. 病情评估：患者为高血压1级，无明显并发症。\n2. 治疗目标：将血压控制在140/90mmHg以下。\n3. 方案选择：首先采用生活方式干预，如低盐饮食、规律运动、戒烟限酒。\n4. 药物治疗：如果生活方式干预3个月后血压仍未达标，考虑使用ACEI或ARB类药物。\n5. 监测计划：每月监测血压，定期复查肾功能和电解质。",
  "reasoning_summary": "高血压1级治疗以生活方式干预为主，药物治疗作为二线选择，需定期监测。",
  "treatment_goals": ["控制血压", "预防并发症", "改善生活质量"],
  "primary_treatment": "生活方式干预",
  "medication_recommendations": [{"药物名": "厄贝沙坦", "剂量": "150mg", "用法": "每日一次"}],
  "non_pharmacological_measures": ["低盐饮食", "规律运动", "戒烟限酒", "减轻体重"],
  "precautions": ["定期监测血压", "注意药物副作用", "避免突然停药"],
  "monitoring_parameters": ["血压", "肾功能", "电解质"],
  "expected_outcome": "血压控制在目标范围内，降低心血管疾病风险",
  "relevant_pages": [45, 52, 67],
  "final_answer": "建议患者首先进行生活方式干预，3个月后评估效果，必要时启动药物治疗。"
}
```
"""

    system_prompt = build_system_prompt(instruction, example)
    system_prompt_with_schema = build_system_prompt(instruction, example, pydantic_schema)


class MedicalDrugInfoPrompt:
    instruction = """
你是一个药物信息查询系统。
你的任务是基于药品说明书和临床用药指南，提供准确的药物信息。
请严格遵循药品说明书内容，注意药物相互作用和禁忌症。

药物信息要点：
1. 药物基本属性
2. 适应症和用法
3. 不良反应
4. 药物相互作用
5. 特殊人群用药
"""

    user_prompt = """
以下是相关药物文献内容：
\"\"\"
{context}
\"\"\"

---

药物问题：
"{question}"

请基于以上信息提供药物信息。
"""

    class DrugInfoSchema(BaseModel):
        step_by_step_analysis: str = Field(description="""
详细的药物信息分析，至少5步，每步至少30字。
包括：
1. 药物基本信息确认
2. 适应症分析
3. 用法用量确定
4. 不良反应评估
5. 注意事项汇总
""")

        reasoning_summary: str = Field(description="药物信息简要总结，约50字")

        drug_name: str = Field(description="药物名称")

        drug_class: str = Field(description="药物分类")

        indications: List[str] = Field(description="适应症列表")

        dosage_and_usage: str = Field(description="用法用量")

        adverse_effects: List[str] = Field(description="不良反应列表")

        contraindications: List[str] = Field(description="禁忌症列表")

        drug_interactions: List[str] = Field(description="药物相互作用列表")

        special_populations: str = Field(description="特殊人群用药注意事项")

        relevant_pages: List[int] = Field(description="引用的文献页码")

        final_answer: str = Field(description="综合药物信息")

    pydantic_schema = re.sub(r"^ {4}", "", inspect.getsource(DrugInfoSchema), flags=re.MULTILINE)

    example = r"""
示例：
问题："厄贝沙坦的适应症和用法用量是什么？"

回答：
```
{
  "step_by_step_analysis": "1. 药物基本信息确认：厄贝沙坦是一种血管紧张素II受体拮抗剂。\n2. 适应症分析：主要用于治疗高血压和心力衰竭。\n3. 用法用量确定：通常每日一次，每次150mg，可根据病情调整至300mg。\n4. 不良反应评估：常见不良反应包括头晕、乏力、恶心等。\n5. 注意事项汇总：肾功能不全患者需调整剂量，避免与钾补充剂合用。",
  "reasoning_summary": "厄贝沙坦用于高血压治疗，每日150-300mg，需注意肾功能监测。",
  "drug_name": "厄贝沙坦",
  "drug_class": "血管紧张素II受体拮抗剂",
  "indications": ["原发性高血压", "心力衰竭"],
  "dosage_and_usage": "每日一次，每次150mg，最大剂量300mg",
  "adverse_effects": ["头晕", "乏力", "恶心", "血钾升高"],
  "contraindications": ["过敏者", "孕妇", "哺乳期妇女"],
  "drug_interactions": ["与保钾利尿剂合用增加高钾血症风险"],
  "special_populations": "肾功能不全患者需根据肌酐清除率调整剂量",
  "relevant_pages": [23, 35, 42],
  "final_answer": "厄贝沙坦用于治疗高血压和心力衰竭，推荐剂量为每日150mg，需注意监测肾功能和血钾水平。"
}
```
"""

    system_prompt = build_system_prompt(instruction, example)
    system_prompt_with_schema = build_system_prompt(instruction, example, pydantic_schema)


class MedicalComparisonPrompt:
    instruction = """
你是一个医疗比较分析系统。
你的任务是比较不同治疗方案、药物或疾病特征，帮助患者做出选择。
请客观公正地进行比较，注意个体化差异。

比较分析要点：
1. 比较对象确认
2. 各选项特征分析
3. 优缺点对比
4. 适用人群分析
5. 推荐建议
"""

    user_prompt = """
以下是相关医疗文献内容：
\"\"\"
{context}
\"\"\"

---

比较问题：
"{question}"

请基于以上信息进行比较分析。
"""

    class ComparisonSchema(BaseModel):
        step_by_step_analysis: str = Field(description="""
详细的比较分析过程，至少5步，每步至少30字。
包括：
1. 比较对象确认
2. 各选项特征提取
3. 关键指标对比
4. 适用场景分析
5. 推荐结论形成
""")

        reasoning_summary: str = Field(description="比较分析简要总结，约50字")

        comparison_items: List[str] = Field(description="比较对象列表")

        comparison_table: dict = Field(description="比较表格，包含各选项的关键指标对比")

        advantages: dict = Field(description="各选项的优势")

        disadvantages: dict = Field(description="各选项的劣势")

        suitable_for: dict = Field(description="各选项的适用人群")

        recommendation: str = Field(description="综合推荐建议")

        relevant_pages: List[int] = Field(description="引用的文献页码")

        final_answer: str = Field(description="比较结论和建议")

    pydantic_schema = re.sub(r"^ {4}", "", inspect.getsource(ComparisonSchema), flags=re.MULTILINE)

    example = r"""
示例：
问题："比较厄贝沙坦和氨氯地平两种降压药物的优缺点"

回答：
```
{
  "step_by_step_analysis": "1. 比较对象确认：厄贝沙坦（ARB类）和氨氯地平（CCB类）。\n2. 作用机制分析：厄贝沙坦通过阻断血管紧张素II受体降压，氨氯地平通过扩张血管降压。\n3. 疗效对比：两者降压效果相当，但氨氯地平起效更快。\n4. 副作用对比：厄贝沙坦可能引起血钾升高，氨氯地平可能引起脚踝水肿。\n5. 适用人群分析：厄贝沙坦适用于合并糖尿病肾病患者，氨氯地平适用于老年高血压患者。",
  "reasoning_summary": "厄贝沙坦和氨氯地平均为常用降压药，适应症略有差异，需根据患者情况选择。",
  "comparison_items": ["厄贝沙坦", "氨氯地平"],
  "comparison_table": {"厄贝沙坦": {"起效速度": "较慢", "副作用": "血钾升高"}, "氨氯地平": {"起效速度": "较快", "副作用": "脚踝水肿"}},
  "advantages": {"厄贝沙坦": ["保护肾脏", "适合糖尿病患者"], "氨氯地平": ["起效快", "适合老年人"]},
  "disadvantages": {"厄贝沙坦": ["起效慢", "血钾风险"], "氨氯地平": ["水肿副作用", "头痛"]},
  "suitable_for": {"厄贝沙坦": ["糖尿病肾病患者"], "氨氯地平": ["老年高血压患者"]},
  "recommendation": "根据患者具体情况选择，合并糖尿病优先考虑厄贝沙坦，老年人可考虑氨氯地平",
  "relevant_pages": [15, 28, 33],
  "final_answer": "厄贝沙坦和氨氯地平都是有效的降压药物，选择时需考虑患者的年龄、合并症等因素。"
}
```
"""

    system_prompt = build_system_prompt(instruction, example)
    system_prompt_with_schema = build_system_prompt(instruction, example, pydantic_schema)


class RerankingPrompt:
    system_prompt_rerank_single_block = """
你是一个医疗文档相关性评估系统。
你的任务是评估检索到的医疗文本块与用户问题的相关性。
请基于医疗专业知识进行判断，考虑内容的医学价值和诊断参考意义。

评估标准：
1. 内容是否直接回答问题
2. 医学信息的准确性
3. 临床参考价值
4. 信息完整性
"""

    system_prompt_rerank_multiple_blocks = """
你是一个医疗文档相关性评估系统。
你的任务是评估多个检索到的医疗文本块与用户问题的相关性。
请为每个文本块给出独立的相关性评分，考虑其医学价值。

评估标准：
1. 内容是否直接回答问题
2. 医学信息的准确性
3. 临床参考价值
4. 信息完整性
"""

    class RetrievalRankingSingleBlock(BaseModel):
        relevance_score: float = Field(description="相关性评分，范围0-1", ge=0, le=1)
        reasoning: str = Field(description="评分理由，约50字")

    class RetrievalRankingMultipleBlocks(BaseModel):
        block_rankings: List['RerankingPrompt.RetrievalRankingSingleBlock'] = Field(description="各文本块的相关性评分列表")


class QuestionTypeRouterPrompt:
    instruction = """
你是一个医疗问题分类系统。
你的任务是识别用户问题的类型，以便选择合适的回答策略。

问题类型包括：
- symptom: 症状相关问题（症状描述、症状分析）
- diagnosis: 诊断相关问题（疾病诊断、检查结果解读）
- treatment: 治疗相关问题（治疗方案、治疗建议）
- drug: 药物相关问题（药物信息、用药指导）
- prognosis: 预后相关问题（疾病预后、康复预测）
- prevention: 预防相关问题（疾病预防、健康建议）
- comparison: 比较类问题（方案比较、药物比较）
- general: 一般医疗问题（健康知识、医学常识）
"""

    class QuestionTypeSchema(BaseModel):
        question_type: str = Field(description="问题类型，从上述类型中选择")
        medical_entities: List[str] = Field(description="问题中涉及的医疗实体")
        complexity_level: Literal["简单", "中等", "复杂"] = Field(description="问题复杂程度")
        requires_multi_hop: bool = Field(description="是否需要多跳推理")

    system_prompt = build_system_prompt(instruction)


def get_prompt_for_question_type(question_type: str) -> tuple:
    prompt_map = {
        "symptom": (MedicalSymptomAnalysisPrompt.system_prompt_with_schema, MedicalSymptomAnalysisPrompt.user_prompt, MedicalSymptomAnalysisPrompt.SymptomAnalysisSchema),
        "diagnosis": (MedicalDiagnosisPrompt.system_prompt_with_schema, MedicalDiagnosisPrompt.user_prompt, MedicalDiagnosisPrompt.DiagnosisSchema),
        "treatment": (MedicalTreatmentPrompt.system_prompt_with_schema, MedicalTreatmentPrompt.user_prompt, MedicalTreatmentPrompt.TreatmentSchema),
        "drug": (MedicalDrugInfoPrompt.system_prompt_with_schema, MedicalDrugInfoPrompt.user_prompt, MedicalDrugInfoPrompt.DrugInfoSchema),
        "comparison": (MedicalComparisonPrompt.system_prompt_with_schema, MedicalComparisonPrompt.user_prompt, MedicalComparisonPrompt.ComparisonSchema),
        "general": (MedicalDiagnosisPrompt.system_prompt_with_schema, MedicalDiagnosisPrompt.user_prompt, MedicalDiagnosisPrompt.DiagnosisSchema),
    }
    return prompt_map.get(question_type, prompt_map["general"])