"""
政治人格MBTI测试核心模块
"""

import json
import sys
import os
import requests
import urllib3
from typing import Dict, List, Any, Optional

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import get_config, LLMConfig
from src.mbti.skill_retriever import get_retriever

# 禁用SSL警告
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


class MBTITest:
    """政治人格MBTI测试类"""

    def __init__(self, config: Optional[LLMConfig] = None):
        """
        初始化测试

        Args:
            config: LLM配置，默认使用全局配置
        """
        self._config = config or get_config()
        self._retriever = get_retriever()

    def _call_api(self, messages: List[Dict], temperature: float = 0.7) -> str:
        """
        调用 API

        Args:
            messages: 消息列表
            temperature: 温度参数

        Returns:
            API 返回的内容
        """
        headers = self._config.get_headers()

        data = {
            "model": self._config.model_name,
            "messages": messages,
            "temperature": temperature
        }

        response = requests.post(
            f"{self._config.api_url}/chat/completions",
            headers=headers,
            json=data,
            verify=False
        )

        if response.status_code != 200:
            raise Exception(f"API 调用失败: {response.status_code} - {response.text}")

        result = response.json()
        return result['choices'][0]['message']['content']

    def _build_system_prompt(self, base_prompt: str, context: Optional[str] = None) -> str:
        """
        构建系统提示词

        Args:
            base_prompt: 基础提示词
            context: 额外上下文

        Returns:
            完整的系统提示词
        """
        if context:
            return f"{base_prompt}\n\n{context}"
        return base_prompt

    def generate_questions(self) -> Optional[Dict[str, Any]]:
        """
        生成政治倾向测试问题

        Returns:
            包含问题列表的字典
        """
        # 检索相关 skills
        skills = self._retriever.retrieve(
            query="生成政治倾向测试问题 价值观 意识形态",
            top_k=3
        )
        skills_context = self._format_skills_for_prompt(skills)

        base_prompt = """你是一位善于倾听和提问的对话者，你想通过轻松的聊天了解一个人的价值观和世界观。

你的任务是生成6-8个生活化的、容易引发思考的开放性问题。这些问题应该基于政治意识形态理论，但用日常语言表达。

1. **生活化场景**：
   - 使用日常生活中可能遇到的具体情境
   - 避免学术化、专业化的表述
   - 像朋友聊天一样自然
   - 不要使用"威权"、"民主化进程"、"宪法设计"等专业术语

2. **问题特点**：
   - 从个人经历和感受出发
   - 描述具体的、可以想象的场景
   - 问"你会怎么想"、"你会怎么做"，而不是"应该如何"
   - 避免二选一的对立框架
   - 鼓励讲故事、举例子

3. **涵盖的价值观维度**（但不要在问题中直接提及）：
   - 对政府作用的看法
   - 对社会公平的理解
   - 对文化差异的态度
   - 对个人与集体的关系
   - 对社会变化的态度
   - 对权力和规则的看法

4. **好的问题示例**：
   - "假如你的邻居是一个刚搬来的外国家庭，生活习惯和你很不一样，你会怎么看待这件事？"
   - "如果你发现公司里有人因为性别/年龄/背景被不公平对待，你会怎么做？"
   - "你觉得一个好的社会应该是什么样的？可以举个具体的例子吗？"
   - "当你看到街头有人抗议游行时，你的第一反应是什么？"

请生成6-8个这样的问题，以JSON格式返回：
{
    "questions": [
        {
            "id": 1,
            "question": "问题内容（生活化、具体、容易回答）",
            "dimension": "economic"
        },
        ...
    ]
}

注意：dimension字段用于内部分类，不要在question中体现出来。"""

        system_prompt = self._build_system_prompt(base_prompt, skills_context)

        try:
            content = self._call_api(
                messages=[
                    {'role': 'system', 'content': system_prompt},
                    {'role': 'user', 'content': '请生成政治人格测试问题。'}
                ],
                temperature=0.8
            )
            return self._parse_json(content)

        except Exception as e:
            print(f"生成问题时出错：{e}")
            return None

    def analyze_responses(self, questions: Dict, answers: List[str]) -> Optional[Dict[str, Any]]:
        """
        分析用户回答并生成政治人格报告

        Args:
            questions: 问题列表
            answers: 用户的回答列表

        Returns:
            包含意识形态标签和详细解析的报告
        """
        # 构建问答对
        qa_pairs = []
        for q, a in zip(questions['questions'], answers):
            qa_pairs.append(f"问题{q['id']} ({q['dimension']}): {q['question']}\n回答: {a}")

        qa_text = "\n\n".join(qa_pairs)

        # 检索相关 skills（根据问题维度）
        dimensions = [q.get('dimension', '') for q in questions['questions']]
        skills = self._retriever.retrieve(
            query=f"分析政治倾向 意识形态 {', '.join(dimensions)}",
            top_k=5
        )
        skills_context = self._format_skills_for_prompt(skills)

        base_prompt = """你是一位善于理解人的心理分析师，擅长从对话中洞察一个人的价值观和世界观。

你的任务是根据用户对一系列生活化问题的回答，深入分析其政治倾向和价值观。

**重要原则**：
- 教育/文化背景不直接决定意识形态，但影响理解问题的角度和表达方式
- 同一政治立场的人，可能因为教育背景不同而用不同方式表达
- 分析时要把"怎么说的"和"说的什么"结合起来理解

**分析方法**：
1. 不要简单地给出"左派/右派"、"保守/进步"这样的标签
2. 关注回答中体现的：
   - 对人性的基本假设
   - 对社会问题根源的理解
   - 对变化和稳定的态度
   - 对权力和自由的看法
   - 对公平和效率的权衡
   - 对个人和集体的关系

3. 从回答中读出：
   - 是理想主义还是现实主义？
   - 是相信制度还是相信人？
   - 是强调权利还是强调责任？
   - 是关注过程还是关注结果？

**输出要求**：

1. **意识形态标签**：
   - 给出具体的、细致的描述
   - 可以是组合式的（如"务实的温和进步派"）

2. **各维度立场**（用自然语言描述，不要打分）：
   - economic: 对经济和政府作用的看法
   - government_power: 对权力和制度的态度
   - social_values: 对社会变化的态度
   - democracy: 对民主和参与的理解
   - equality: 对公平和平等的看法
   - change: 对改革和稳定的权衡
   - culture: 对多元和统一的态度
   - identity: 对个人和群体的关系

3. **详细解析**（300-400字）：
   - 用讲故事的方式描述这个人的价值观
   - 指出其思维方式的特点
   - 说明其立场的内在逻辑
   - 可以提及他的表达特点如何影响了你对其立场的理解
   - 避免评判，保持中立和理解

请以JSON格式返回：
{
    "ideology_label": "具体的、细致的意识形态描述",
    "dimensions": {
        "economic": "自然语言描述",
        "government_power": "自然语言描述",
        "social_values": "自然语言描述",
        "democracy": "自然语言描述",
        "equality": "自然语言描述",
        "change": "自然语言描述",
        "culture": "自然语言描述",
        "identity": "自然语言描述"
    },
    "analysis": "300-400字的深度分析"
}"""

        system_prompt = self._build_system_prompt(base_prompt, skills_context)

        user_prompt = f"""请分析以下用户的回答，生成政治人格报告：

{qa_text}

请给出详细的分析。"""

        try:
            content = self._call_api(
                messages=[
                    {'role': 'system', 'content': system_prompt},
                    {'role': 'user', 'content': user_prompt}
                ],
                temperature=0.7
            )
            return self._parse_json(content)

        except Exception as e:
            print(f"分析回答时出错：{e}")
            return None

    def _format_skills_for_prompt(self, skills: List[Dict]) -> str:
        """
        将检索到的 skills 格式化为提示词

        Args:
            skills: 技能列表

        Returns:
            格式化的字符串
        """
        if not skills:
            return ""

        parts = ["\n\n=== 参考知识 ==="]
        for skill in skills:
            parts.append(f"\n【{skill['name']}】")
            if skill.get('content'):
                parts.append(skill['content'])

        return "\n".join(parts)

    def _parse_json(self, content: str) -> Optional[Dict[str, Any]]:
        """尝试解析JSON"""
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            import re
            json_match = re.search(r'\{.*\}', content, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        return None
