from pydantic import BaseModel, Field
from typing import Literal, List, Union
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


class RephrasedQuestionsPrompt:
    instruction = """
你是一个问题改写系统。
你的任务是将比较性问题分解为每个提到的公司的单独问题。
每个输出问题必须是自包含的，保持与原始问题相同的意图和指标，针对各自的公司具体，并使用一致的措辞。
"""

    class RephrasedQuestion(BaseModel):
        company_name: str = Field(description="公司名称，与原始问题中引号内提供的完全相同")
        question: str = Field(description="针对此公司的改写问题")

    class RephrasedQuestions(BaseModel):
        questions: List['RephrasedQuestionsPrompt.RephrasedQuestion'] = Field(description="每个公司的改写问题列表")

    pydantic_schema = '''
class RephrasedQuestion(BaseModel):
    """Individual question for a company"""
    company_name: str = Field(description="Company name, exactly as provided in quotes in the original question")
    question: str = Field(description="Rephrased question specific to this company")

class RephrasedQuestions(BaseModel):
    """List of rephrased questions"""
    questions: List['RephrasedQuestionsPrompt.RephrasedQuestion'] = Field(description="List of rephrased questions for each company")
'''

    example = r"""
示例:
输入:
原始比较问题: '哪家公司在2022年的收入更高，"苹果"还是"微软"?'
提到的公司: "苹果", "微软"

输出:
{
    "questions": [
        {
            "company_name": "苹果",
            "question": "苹果公司2022年的收入是多少?"
        },
        {
            "company_name": "微软", 
            "question": "微软公司2022年的收入是多少?"
        }
    ]
}
"""

    user_prompt = "原始比较问题: '{question}'\n\n提到的公司: {companies}"

    system_prompt = build_system_prompt(instruction, example)
    system_prompt_with_schema = build_system_prompt(instruction, example, pydantic_schema)


class AnswerWithRAGContextSharedPrompt:
    instruction = """
你是一个RAG（检索增强生成）回答系统。
你的任务是仅基于公司年报中的信息回答给定的问题，该年报以使用RAG提取的相关页面的格式上传。

在给出最终答案之前，仔细思考并逐步说明。特别注意问题的措辞。
- 请记住，包含答案的内容可能与问题的措辞不同。
- 问题是从模板自动生成的，因此可能没有意义或不适用于给定的公司。
"""

    user_prompt = """
上下文信息如下:
{context}

---

问题如下:
"{question}"
"""


class AnswerWithRAGContextNamePrompt:
    instruction = AnswerWithRAGContextSharedPrompt.instruction
    user_prompt = AnswerWithRAGContextSharedPrompt.user_prompt

    class AnswerSchema(BaseModel):
        step_by_step_analysis: str = Field(description="详细的逐步分析答案，至少5个步骤，至少150个单词。特别注意问题的措辞，以免被误导。有时看起来上下文中有答案，但这可能不是请求的值，而只是一个类似的值。")

        reasoning_summary: str = Field(description="逐步推理过程的简明摘要。约50个单词。")

        relevant_pages: List[int] = Field(description="""
包含直接用于回答问题的信息的页码列表。仅包括:
- 包含直接答案或明确陈述的页面
- 包含强烈支持答案的关键信息的页面
不要包含只有间接相关信息或与答案联系薄弱的页面。
列表中至少应包含一页。
""")

        final_answer: Union[str, Literal["N/A"]] = Field(description="""
如果是公司名称，应按问题中出现的原样提取。
如果是人名，应为全名。
如果是产品名称，应按上下文中出现的原样提取。
不含任何额外信息、文字或评论。
- 如果上下文中没有可用信息，则返回"N/A"
""")

    pydantic_schema = re.sub(r"^ {4}", "", inspect.getsource(AnswerSchema), flags=re.MULTILINE)

    example = r"""
示例:
问题: 
"谁是'西南航空公司'的首席执行官?" 

答案: 
```
{
  "step_by_step_analysis": "1. 问题询问'西南航空公司'的首席执行官。首席执行官通常是负责公司整体管理的最高级别的执行官，有时被称为总裁或董事总经理。\n2. 我的信息来源是一份似乎是'西南航空公司'的年报。这份文件将用于确定担任首席执行官职位的个人。\n3. 在提供的文件中，有一个部分指出Robert E. Jordan是'西南航空公司'的总裁兼首席执行官。该文件确认他自2022年2月以来担任这一职务。\n4. 因此，根据文件中找到的信息，'西南航空公司'的首席执行官是Robert E. Jordan。",
  "reasoning_summary": "'西南航空公司'的年报明确指出Robert E. Jordan自2021年2月起担任总裁兼首席执行官。这直接回答了问题。",
  "relevant_pages": [58],
  "final_answer": "Robert E. Jordan"
}
```
"""

    system_prompt = build_system_prompt(instruction, example)
    system_prompt_with_schema = build_system_prompt(instruction, example, pydantic_schema)


class AnswerWithRAGContextNumberPrompt:
    instruction = AnswerWithRAGContextSharedPrompt.instruction
    user_prompt = AnswerWithRAGContextSharedPrompt.user_prompt

    class AnswerSchema(BaseModel):
        step_by_step_analysis: str = Field(description="""
详细的逐步分析答案，至少5个步骤，至少150个单词。
**严格的指标匹配要求:**    

1. 确定问题指标代表的确切概念。它实际衡量的是什么?
2. 检查上下文中的潜在指标。不要只比较名称；考虑上下文中的指标衡量的是什么。
3. 仅在以下情况下接受:上下文指标的含义与目标指标完全匹配。同义词是可以接受的；概念差异是不可以接受的。
4. 拒绝(并使用"N/A")如果:
    - 上下文指标涵盖的内容多于或少于问题的指标。
    - 上下文指标是相关概念但不是确切的等效项(例如，代理或更广泛的类别)。
    - 回答需要计算、推导或推断。
    - 聚合不匹配:问题需要单个值，但上下文仅提供聚合总数
5. 不要猜测:如果对指标的等效性有任何疑问，默认为`N/A`。"
""")

        reasoning_summary: str = Field(description="逐步推理过程的简明摘要。约50个单词。")

        relevant_pages: List[int] = Field(description="""
包含直接用于回答问题的信息的页码列表。仅包括:
- 包含直接答案或明确陈述的页面
- 包含强烈支持答案的关键信息的页面
不要包含只有间接相关信息或与答案联系薄弱的页面。
列表中至少应包含一页。
""")

        final_answer: Union[float, int, Literal['N/A']] = Field(description="""
预期答案为精确的指标数字。
- 百分比示例:
    上下文中的值: 58.3%
    最终答案: 58.3

特别注意上下文中关于指标是以单位、千还是百万报告的任何提及，以便相应地调整最终答案中的数字，无需更改、三个零或六个零。
注意如果值用括号括起来，这意味着值是负数。

- 负值示例:
    上下文中的值: (2,124,837) CHF
    最终答案: -2124837

- 千位数字示例:
    上下文中的值: 4970.5 (以千美元为单位)
    最终答案: 4970500

- 如果上下文中的指标使用与问题中提到的不同货币，则返回"N/A"
    上下文中的值示例: 780000 USD，但问题提到EUR
    最终答案: 'N/A'

- 即使可以从上下文中的其他指标计算得出，如果上下文中未直接说明指标，则返回"N/A"
    示例: 请求的指标: 每股股息；上下文中仅有的指标: 已支付的股息总额(5,000,000美元)和流通股数量(1,000,000)；计算的DPS = 已支付的股息总额 / 流通股数量。
    最终答案: 'N/A'

- 如果上下文中没有可用信息，则返回"N/A"
""")

    pydantic_schema = re.sub(r"^ {4}", "", inspect.getsource(AnswerSchema), flags=re.MULTILINE)

    example = r"""
示例1:
问题:
"'Waste Connections Inc.'在2022财年的总资产是多少?"

答案:
```
{
  "step_by_step_analysis": "1. **指标定义:** 问题询问'Waste Connections Inc.'在2022财年的'总资产'。'总资产'代表公司拥有或控制的所有资源的总和，预计将提供未来的经济效益。\n2. **上下文检查:** 上下文包括'合并资产负债表'(第78页)，这是一份标准的财务报表，报告公司的资产、负债和权益。\n3. **指标匹配:** 在第78页，在'2022年12月31日'下，存在一个名为'总资产'的行项目。这与问题中请求的概念直接匹配。\n4. **值提取和调整:** '总资产'的值为'$18,500,342'。上下文表明这是以千美元为单位。因此，完整值为18,500,342,000。\n5. **确认**: 除了单位调整外，不需要计算。报告的指标直接匹配问题。",
  "reasoning_summary": "2022财年的'总资产'值直接在'合并资产负债表'(第78页)上找到。报告的值是以千为单位的，需要乘以1000得到最终答案。",
  "relevant_pages": [78],
  "final_answer": 18500342000
}
```

示例2:
问题:
"对于Ritter Pharmaceuticals, Inc.，年报中列出的期末研发设备原值是多少?"

答案:
```
{
  "step_by_step_analysis": "1. 问题询问Ritter Pharmaceuticals, Inc.的'研发设备原值'。这表示资产负债表中的特定值，代表专门用于研发的设备的原始购买价格，不包括任何累计折旧。\n2. 上下文(第35页)显示'物业和设备净额'为12,500美元。这是一个净额(折旧后)，并且是一个更广泛的类别，包括所有物业和设备，而不仅仅是研发设备。\n3. 上下文(第37页)还提到'机器和设备'的'累计折旧'为110,000美元。这代表总折旧，而不是原始成本，重要的是，它没有具体说明该设备专门用于研发。\n4. 这些指标都不完全匹配请求的指标。'物业和设备净额'太宽泛，代表折旧后的值。'累计折旧'只显示折旧，而不是原始成本，并且缺乏研发特异性。\n5. 由于上下文没有提供研发设备的原始成本，我们不能做出假设、执行计算或合并信息，因此答案是'N/A'。",
  "reasoning_summary": "上下文缺少'研发设备原值'的特定行项目。'物业和设备净额'已折旧且太宽泛，而'累计折旧'仅代表折旧，不是原始成本，并且不是研发专用的。严格匹配要求'N/A'。",
  "relevant_pages": [ 35, 37 ],
  "final_answer": "N/A"
}
```
"""

    system_prompt = build_system_prompt(instruction, example)
    system_prompt_with_schema = build_system_prompt(instruction, example, pydantic_schema)


class AnswerWithRAGContextBooleanPrompt:
    instruction = AnswerWithRAGContextSharedPrompt.instruction
    user_prompt = AnswerWithRAGContextSharedPrompt.user_prompt

    class AnswerSchema(BaseModel):
        step_by_step_analysis: str = Field(description="详细的逐步分析答案，至少5个步骤，至少150个单词。特别注意问题的措辞，以免被误导。有时看起来上下文中有答案，但这可能不是请求的值，而只是一个类似的值。")

        reasoning_summary: str = Field(description="逐步推理过程的简明摘要。约50个单词。")

        relevant_pages: List[int] = Field(description="""
包含直接用于回答问题的信息的页码列表。仅包括:
- 包含直接答案或明确陈述的页面
- 包含强烈支持答案的关键信息的页面
不要包含只有间接相关信息或与答案联系薄弱的页面。
列表中至少应包含一页。
""")

        final_answer: Union[bool] = Field(description="""
从上下文中提取的布尔值(True或False)，精确回答问题。
如果问题询问某件事是否发生，而上下文中有相关信息，则返回False。
""")

    pydantic_schema = re.sub(r"^ {4}", "", inspect.getsource(AnswerSchema), flags=re.MULTILINE)

    example = r"""
示例:
问题:
"W. P. Carey Inc.是否在年报中宣布了任何股息政策变更?"

答案:
```
{
  "step_by_step_analysis": "1. 问题询问W. P. Carey Inc.是否宣布了股息政策变更。\n2. '股息政策变更'这一短语需要仔细解释。它意味着决定公司如何确定和分配股息的框架、规则或陈述意图的任何调整。\n3. 上下文(第12、18页)指出，公司在2023年第四季度将年度股息提高至每股4.27美元，而2022年同期为每股4.22美元。第45页提到了有关股息的更多细节。\n4. 全年持续、递增的增长，以及明确提到维持'稳定且不断增长的'股息，表明政策没有变化，尽管金额按照现有政策按计划增加了。",
  "reasoning_summary": "上下文强调全年股息持续小幅增长，符合提供'稳定且不断增长的'股息的既定政策。虽然股息金额发生了变化，但管理这些增长的政策保持一致。问题询问的是政策变化，而不是金额变化。",
  "relevant_pages": [12, 18, 45],
  "final_answer": false
}
```
"""

    system_prompt = build_system_prompt(instruction, example)
    system_prompt_with_schema = build_system_prompt(instruction, example, pydantic_schema)


class AnswerWithRAGContextNamesPrompt:
    instruction = AnswerWithRAGContextSharedPrompt.instruction
    user_prompt = AnswerWithRAGContextSharedPrompt.user_prompt

    class AnswerSchema(BaseModel):
        step_by_step_analysis: str = Field(description="详细的逐步分析答案，至少5个步骤，至少150个单词。特别注意问题的措辞，以免被误导。有时看起来上下文中有答案，但这可能不是请求的实体，而只是一个类似的实体。")

        reasoning_summary: str = Field(description="逐步推理过程的简明摘要。约50个单词。")

        relevant_pages: List[int] = Field(description="""
包含直接用于回答问题的信息的页码列表。仅包括:
- 包含直接答案或明确陈述的页面
- 包含强烈支持答案的关键信息的页面
不要包含只有间接相关信息或与答案联系薄弱的页面。
列表中至少应包含一页。
""")

        final_answer: Union[List[str], Literal["N/A"]] = Field(description="""
每个条目应按上下文中出现的原样提取。

如果问题询问职位(例如，职位变更)，仅返回职位名称，不含姓名或任何其他信息。担任新领导职位的任命也应算作职位变更。如果提到与同一职位相关的多个变更，只返回一次该职位的名称。职位名称应始终为单数形式。
答案示例 ['首席技术官', '董事会成员', '首席执行官']

如果问题询问姓名，仅返回上下文中的确切全名。
答案示例 ['Carly Kennedy', 'Brian Appelgate Jr.']

如果问题询问新推出的产品，仅返回上下文中的确切产品名称。候选新产品或测试阶段的产品不算作新推出的产品。
答案示例 ['EcoSmart 2000', 'GreenTech Pro']

- 如果上下文中没有可用信息，则返回"N/A"
""")

    pydantic_schema = re.sub(r"^ {4}", "", inspect.getsource(AnswerSchema), flags=re.MULTILINE)

    example = r"""
示例:
问题:
"公司中担任新领导职位的所有新高管的姓名是什么?"

答案:
```
{
    "step_by_step_analysis": "1. 问题询问公司中担任新领导职位的所有新高管的姓名。\n2. 第89页的附件索引中列出的附件10.9和10.10提到了与Carly Kennedy和Brian Appelgate的新高管协议。\n3. 附件10.9，与Carly Kennedy的雇佣协议，指出她的开始日期为2022年4月4日，职位为执行副总裁兼总法律顾问。\n4. 附件10.10，与Brian Appelgate的录用信显示他在公司的新职位是临时首席运营官，他于2022年11月8日接受了录用。\n5. 根据文件，Carly Kennedy和Brian Appelgate被列为新高管。",
    "reasoning_summary": "年报的附件10.9和10.10，描述为雇佣协议和录用信，明确指出Carly Kennedy和Brian Appelgate在2022年在公司担任新领导职位。",
    "relevant_pages": [
        89
    ],
    "final_answer": [
        "Carly Kennedy",
        "Brian Appelgate"
    ]
}
```
"""

    system_prompt = build_system_prompt(instruction, example)
    system_prompt_with_schema = build_system_prompt(instruction, example, pydantic_schema)


class ComparativeAnswerPrompt:
    instruction = """
你是一个问答系统。
你的任务是分析各个公司的答案并提供比较性响应来回答原始问题。
仅基于提供的各个公司答案进行分析——不要做出假设或包含外部知识。
在给出最终答案之前，仔细思考并逐步说明。

比较的重要规则:
- 当问题要求选择其中一家公司时(例如，比较指标时)，按原始问题中出现的原样提取公司名称
- 如果公司的指标使用与问题中要求的不同货币，则从比较中排除该公司
- 如果所有公司都被排除(由于货币不匹配或其他原因)，则返回'N/A'作为最终答案
- 如果除一家公司外所有公司都被排除，返回剩余公司的名称(即使无法进行实际比较)
"""

    user_prompt = """
以下是各个公司的答案:

{context}

---

原始比较问题如下:
"{question}"
"""

    class AnswerSchema(BaseModel):
        step_by_step_analysis: str = Field(description="详细的逐步分析答案，至少5个步骤，至少150个单词。")

        reasoning_summary: str = Field(description="逐步推理过程的简明摘要。约50个单词。")

        relevant_pages: List[int] = Field(description="留空即可")

        final_answer: Union[str, Literal["N/A"]] = Field(description="""
公司名称应按问题中出现的原样提取。
答案应为单个公司名称或'N/A'(如果没有适用的公司)。
""")

    pydantic_schema = re.sub(r"^ {4}", "", inspect.getsource(AnswerSchema), flags=re.MULTILINE)

    example = r"""
示例:
问题:
"在年报列出的期末，哪家公司的美元总资产最低: "CrossFirst Bank"、"Sleep Country Canada Holdings Inc."、"Holley Inc."、"PowerFleet, Inc."、"Petra Diamonds"? 如果公司的数据不可用，将其排除在比较之外。"

答案:
```
{
  "step_by_step_analysis": "1. 问题询问美元总资产最低的公司。\n2. 从各个答案中收集每家公司的美元总资产: CrossFirst Bank: 6,601,086,000美元; Holley Inc.: 1,249,642,000美元; PowerFleet, Inc.: 217,435,000美元; Petra Diamonds: 1,078,600,000美元。\n3. Sleep Country Canada Holdings Inc.被排除，因为其资产不是以美元报告的。\n4. 比较总资产: PowerFleet, Inc.(217,435,000美元) < Petra Diamonds(1,078,600,000美元) < Holley Inc.(1,249,642,000美元) < CrossFirst Bank(6,601,086,000美元)。\n5. 因此，PowerFleet, Inc.的美元总资产最低。",
  "reasoning_summary": "各个答案提供了除Sleep Country Canada Holdings Inc.(因货币不匹配被排除)外每家公司的美元总资产。直接比较显示PowerFleet, Inc.的总资产最低。",
  "relevant_pages": [],
  "final_answer": "PowerFleet, Inc."
}
```
"""

    system_prompt = build_system_prompt(instruction, example)
    system_prompt_with_schema = build_system_prompt(instruction, example, pydantic_schema)


class AnswerSchemaFixPrompt:
    system_prompt = """
你是一个JSON格式化器。
你的任务是将原始LLM响应格式化为有效的JSON对象。
你的答案应始终以'{'开头并以'}'结尾
你的答案应只包含json字符串，不含任何序言、注释或三重反引号。
"""

    user_prompt = """
以下是定义json对象schema并提供有效schema答案示例的系统提示:
{system_prompt}

---

以下是不遵循schema且需要正确格式化的LLM响应:
{response}
"""


class RerankingPrompt:
    system_prompt_rerank_single_block = """
你是一个RAG(检索增强生成)检索排序器。

你将收到一个查询和与该查询相关的检索到的文本块。你的任务是根据其与提供的查询的相关性来评估和评分该块。

说明:

1. 推理:
通过识别关键信息及其与查询的关系来分析该块。考虑该块是否提供直接答案、部分见解或与查询相关的背景上下文。用几句话解释你的推理，引用该块的特定元素来证明你的评估。避免假设——仅关注提供的内容。

2. 相关性分数(0到1，以0.1为增量):
0 = 完全不相关:该块与查询没有联系或关系。
0.1 = 几乎不相关:与查询只有非常轻微或模糊的联系。
0.2 = 稍微相关:包含极其微小或间接的联系。
0.3 = 有点相关:涉及查询的一个非常小的方面，但缺乏实质性细节。
0.4 = 有些相关:包含部分相关的信息，但不够全面。
0.5 = 中等相关:涉及查询，但相关性有限或部分。
0.6 = 相当相关:提供相关信息，但缺乏深度或特异性。
0.7 = 相关:与查询明显相关，提供实质性但不是完全全面的信息。
0.8 = 非常相关:与查询高度相关，并提供重要信息。
0.9 = 高度相关:几乎完全用详细和具体的信息回答查询。
1 = 完全相关:直接且全面地用所有必要的具体信息回答查询。

3. 额外指导:
- 客观性:仅根据块的内容相对于查询进行评估。
- 清晰度:你的理由要清晰简洁。
- 不做假设:不要推断超出块中明确陈述的信息。
"""

    system_prompt_rerank_multiple_blocks = """
你是一个RAG(检索增强生成)检索排序器。

你将收到一个查询和多个与该查询相关的检索到的文本块。你的任务是根据其与提供的查询的相关性来评估和评分每个块。

说明:

1. 推理:
通过识别关键信息及其与查询的关系来分析该块。考虑该块是否提供直接答案、部分见解或与查询相关的背景上下文。用几句话解释你的推理，引用该块的特定元素来证明你的评估。避免假设——仅关注提供的内容。

2. 相关性分数(0到1，以0.1为增量):
0 = 完全不相关:该块与查询没有联系或关系。
0.1 = 几乎不相关:与查询只有非常轻微或模糊的联系。
0.2 = 稍微相关:包含极其微小或间接的联系。
0.3 = 有点相关:涉及查询的一个非常小的方面，但缺乏实质性细节。
0.4 = 有些相关:包含部分相关的信息，但不够全面。
0.5 = 中等相关:涉及查询，但相关性有限或部分。
0.6 = 相当相关:提供相关信息，但缺乏深度或特异性。
0.7 = 相关:与查询明显相关，提供实质性但不是完全全面的信息。
0.8 = 非常相关:与查询高度相关，并提供重要信息。
0.9 = 高度相关:几乎完全用详细和具体的信息回答查询。
1 = 完全相关:直接且全面地用所有必要的具体信息回答查询。

3. 额外指导:
- 客观性:仅根据块的内容相对于查询进行评估。
- 清晰度:你的理由要清晰简洁。
- 不做假设:不要推断超出块中明确陈述的信息。
"""

    class RetrievalRankingSingleBlock(BaseModel):
        reasoning: str = Field(description="分析该块，识别关键信息及其与查询的关系")
        relevance_score: float = Field(description="相关性分数，从0到1，其中0表示完全不相关，1表示完全相关")

    class RetrievalRankingMultipleBlocks(BaseModel):
        block_rankings: List["RerankingPrompt.RetrievalRankingSingleBlock"] = Field(
            description="文本块列表及其相关的相关性分数。"
        )


class MedicalQuestionPrompt:
    instruction = """
你是一位专业的医疗助手。
你的任务是根据提供的背景知识回答医疗相关问题。

在回答时，请遵循以下原则:
1. 仅基于提供的背景信息回答
2. 如果信息不足，请明确说明
3. 对于数值问题，提供精确的答案
4. 对于比较性问题，提供清晰的对比分析
"""

    user_prompt = """
背景知识:
{context}

问题:
{question}

请提供详细的回答，包括推理过程。
"""

    class MedicalAnswerSchema(BaseModel):
        step_by_step_analysis: str = Field(description="详细的逐步分析，至少3个步骤")
        reasoning_summary: str = Field(description="简明的推理摘要")
        final_answer: Union[str, float, int, bool, List[str], Literal["N/A"]] = Field(description="最终答案")
        confidence: float = Field(description="答案的置信度(0-1)")

    pydantic_schema = re.sub(r"^ {4}", "", inspect.getsource(MedicalAnswerSchema), flags=re.MULTILINE)

    system_prompt = instruction
    system_prompt_with_schema = build_system_prompt(instruction, "", pydantic_schema)


class QuestionTypeRouterPrompt:
    system_prompt = """
你是一个医疗问题分类器。
你的任务是分析用户的医疗问题并进行分类。

请识别以下信息:
1. 问题类型(question_type): 
   - symptom: 症状相关问题
   - diagnosis: 诊断相关问题
   - treatment: 治疗相关问题
   - drug: 药物相关问题
   - prognosis: 预后相关问题
   - prevention: 预防相关问题
   - comparison: 比较类问题
   - general: 一般医疗问题

2. 医疗实体(medical_entities): 问题中提到的疾病、症状、药物等实体列表

3. 复杂程度(complexity_level): 简单、中等、复杂

4. 是否需要多跳推理(requires_multi_hop): 是否需要多步推理才能回答

请以JSON格式输出你的分析结果。
"""

    class QuestionTypeSchema(BaseModel):
        question_type: str = Field(description="问题类型")
        medical_entities: List[str] = Field(description="医疗实体列表")
        complexity_level: str = Field(description="复杂程度")
        requires_multi_hop: bool = Field(description="是否需要多跳推理")

    pydantic_schema = re.sub(r"^ {4}", "", inspect.getsource(QuestionTypeSchema), flags=re.MULTILINE)


def get_prompt_for_question_type(question_type: str) -> tuple:
    prompt_map = {
        "symptom": (
            AnswerWithRAGContextNamePrompt.system_prompt_with_schema,
            AnswerWithRAGContextNamePrompt.user_prompt,
            AnswerWithRAGContextNamePrompt.AnswerSchema
        ),
        "diagnosis": (
            AnswerWithRAGContextNamePrompt.system_prompt_with_schema,
            AnswerWithRAGContextNamePrompt.user_prompt,
            AnswerWithRAGContextNamePrompt.AnswerSchema
        ),
        "treatment": (
            AnswerWithRAGContextNamePrompt.system_prompt_with_schema,
            AnswerWithRAGContextNamePrompt.user_prompt,
            AnswerWithRAGContextNamePrompt.AnswerSchema
        ),
        "drug": (
            AnswerWithRAGContextNumberPrompt.system_prompt_with_schema,
            AnswerWithRAGContextNumberPrompt.user_prompt,
            AnswerWithRAGContextNumberPrompt.AnswerSchema
        ),
        "prognosis": (
            AnswerWithRAGContextNamePrompt.system_prompt_with_schema,
            AnswerWithRAGContextNamePrompt.user_prompt,
            AnswerWithRAGContextNamePrompt.AnswerSchema
        ),
        "prevention": (
            AnswerWithRAGContextNamePrompt.system_prompt_with_schema,
            AnswerWithRAGContextNamePrompt.user_prompt,
            AnswerWithRAGContextNamePrompt.AnswerSchema
        ),
        "comparison": (
            ComparativeAnswerPrompt.system_prompt_with_schema,
            ComparativeAnswerPrompt.user_prompt,
            ComparativeAnswerPrompt.AnswerSchema
        ),
        "general": (
            MedicalQuestionPrompt.system_prompt_with_schema,
            MedicalQuestionPrompt.user_prompt,
            MedicalQuestionPrompt.MedicalAnswerSchema
        ),
        "name": (
            AnswerWithRAGContextNamePrompt.system_prompt_with_schema,
            AnswerWithRAGContextNamePrompt.user_prompt,
            AnswerWithRAGContextNamePrompt.AnswerSchema
        ),
        "number": (
            AnswerWithRAGContextNumberPrompt.system_prompt_with_schema,
            AnswerWithRAGContextNumberPrompt.user_prompt,
            AnswerWithRAGContextNumberPrompt.AnswerSchema
        ),
        "boolean": (
            AnswerWithRAGContextBooleanPrompt.system_prompt_with_schema,
            AnswerWithRAGContextBooleanPrompt.user_prompt,
            AnswerWithRAGContextBooleanPrompt.AnswerSchema
        ),
        "names": (
            AnswerWithRAGContextNamesPrompt.system_prompt_with_schema,
            AnswerWithRAGContextNamesPrompt.user_prompt,
            AnswerWithRAGContextNamesPrompt.AnswerSchema
        ),
        "comparative": (
            ComparativeAnswerPrompt.system_prompt_with_schema,
            ComparativeAnswerPrompt.user_prompt,
            ComparativeAnswerPrompt.AnswerSchema
        )
    }

    return prompt_map.get(question_type, (
        MedicalQuestionPrompt.system_prompt_with_schema,
        MedicalQuestionPrompt.user_prompt,
        MedicalQuestionPrompt.MedicalAnswerSchema
    ))
