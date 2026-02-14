"""
Skills 动态检索模块

基于关键词匹配实现轻量级 RAG，从 skills 库中检索相关内容。
"""

import os
import json
import re
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class Skill:
    """技能项"""
    name: str
    content: str
    keywords: List[str]


class SkillRetriever:
    """Skills 检索器"""

    # 维度关键词映射（中英文）
    DIMENSION_KEYWORDS = {
        "economic": ["经济", "市场", "资本", "财富", "税收", "政府干预", "所有制", "社会主义", "资本主义", "economy", "economic", "market", "capital"],
        "government_power": ["权力", "政府", "国家", "威权", "民主", "制度", "宪法", "制衡", "government", "power", "authority", "state"],
        "social_values": ["社会", "变革", "传统", "进步", "保守", "道德", "文化", "social", "change", "tradition", "progressive", "conservative"],
        "democracy": ["民主", "选举", "参与", "投票", "共和", "直接民主", "代议制", "democracy", "democratic", "election", "vote"],
        "equality": ["平等", "公平", "正义", "分配", "福利", "社会正义", "equality", "equal", "fair", "justice", "welfare"],
        "change": ["改革", "革命", "稳定", "渐进", "激进", "变革", "reform", "revolution", "change", "stability"],
        "culture": ["文化", "多元", "同化", "移民", "民族", "身份", "宗教", "culture", "diversity", "multicultural", "identity"],
        "identity": ["身份", "个人", "集体", "群体", "个人主义", "集体主义", "identity", "individual", "collective"],
        "left": ["左派", "激进", "平等", "变革", "社会主义", "left", "progressive", "radical"],
        "right": ["右派", "保守", "自由", "传统", "资本主义", "right", "conservative", "liberal"],
        "fascism": ["法西斯", "极权", "纳粹", "种族", "民族主义", "fascism", "fascist", "nazi", "totalitarian"],
        "marxism": ["马克思主义", "阶级", "资本主义", "剥削", "无产阶级", "marxism", "marxist", "class", "revolution"],
        "nationalism": ["民族主义", "国家", "民族", "爱国", "nationalism", "nationalist", "nation"],
        "feminism": ["女性主义", "性别", "平等", "女权", "feminism", "feminist", "gender", "women"],
        "environment": ["环境", "气候", "绿党", "生态", "environment", "climate", "green", "ecological"],
    }

    # 技能索引缓存
    _skill_index: Dict[str, Skill] = {}

    def __init__(self, skills_dir: str):
        """
        初始化检索器

        Args:
            skills_dir: skills 目录路径
        """
        self.skills_dir = skills_dir
        self._build_index()

    def _build_index(self) -> None:
        """构建技能索引"""
        self._skill_index = {}

        # 读取 index.md 获取技能列表
        index_file = os.path.join(self.skills_dir, "index.md")
        if os.path.exists(index_file):
            with open(index_file, "r", encoding="utf-8") as f:
                content = f.read()
                # 解析技能链接
                links = re.findall(r'\[([^\]]+)\]\(([^)]+)\)', content)
                for name, path in links:
                    skill_path = os.path.join(self.skills_dir, path)
                    if os.path.exists(skill_path):
                        keywords = self._extract_keywords(name, content)
                        self._skill_index[name] = Skill(
                            name=name,
                            content=content,
                            keywords=keywords
                        )

    def _extract_keywords(self, skill_name: str, index_content: str) -> List[str]:
        """从技能名称和索引中提取关键词"""
        keywords = set()

        # 从技能名称提取
        for dim, dim_keywords in self.DIMENSION_KEYWORDS.items():
            for kw in dim_keywords:
                if kw in skill_name:
                    keywords.add(kw)

        # 从索引描述中提取
        lines = index_content.split("\n")
        for line in lines:
            if skill_name in line:
                # 提取描述中的关键词
                for dim, dim_keywords in self.DIMENSION_KEYWORDS.items():
                    for kw in dim_keywords:
                        if kw in line:
                            keywords.add(kw)

        return list(keywords)

    def retrieve(
        self,
        query: str,
        dimension: Optional[str] = None,
        top_k: int = 3
    ) -> List[Dict[str, str]]:
        """
        检索相关技能

        Args:
            query: 用户问题
            dimension: 问题维度（可选）
            top_k: 返回数量

        Returns:
            相关技能列表
        """
        query_keywords = self._tokenize(query)

        # 添加维度关键词
        if dimension and dimension in self.DIMENSION_KEYWORDS:
            query_keywords.extend(self.DIMENSION_KEYWORDS[dimension])

        scored_skills = []

        for name, skill in self._skill_index.items():
            # 使用改进的相似度计算
            score = self._calculate_similarity_v2(query_keywords, skill.keywords, name)

            # 如果指定了维度，优先匹配
            if dimension:
                dim_score = self._calculate_similarity_v2(
                    self.DIMENSION_KEYWORDS.get(dimension, []),
                    skill.keywords,
                    name
                )
                # 维度匹配权重更高
                score = max(score, dim_score * 0.7 + score * 0.3)

            if score > 0:
                scored_skills.append((name, skill, score))

        # 按分数排序
        scored_skills.sort(key=lambda x: x[2], reverse=True)

        # 提取内容
        results = []
        for name, skill, score in scored_skills[:top_k]:
            content = self._extract_skill_content(skill.name)
            results.append({
                "name": name,
                "score": score,
                "content": content[:2000] if content else ""
            })

        return results

    def _tokenize(self, text: str) -> List[str]:
        """分词"""
        # 简单分词
        text = re.sub(r'[^\w]', ' ', text.lower())
        words = text.split()
        # 过滤停用词
        stopwords = {'的', '是', '在', '和', '与', '对', '你', '我', '他', '她', '它', '这', '那', '有', '没有', '什么', '如何', '怎么', '一个', '如果'}
        return [w for w in words if w not in stopwords and len(w) > 1]

    def _calculate_similarity(self, query_keywords: List[str], skill_keywords: List[str]) -> float:
        """计算相似度"""
        if not query_keywords or not skill_keywords:
            return 0.0

        query_set = set(query_keywords)
        skill_set = set(skill_keywords)

        if not skill_set:
            return 0.0

        # Jaccard 相似度
        intersection = len(query_set & skill_set)
        union = len(query_set | skill_set)

        return intersection / union if union > 0 else 0.0

    def _calculate_similarity_v2(
        self,
        query_keywords: List[str],
        skill_keywords: List[str],
        skill_name: str
    ) -> float:
        """
        改进的相似度计算

        包含：
        - 关键词重叠
        - 技能名称匹配
        - 模糊匹配
        """
        score = 0.0

        # 1. 关键词重叠（基于包含关系）
        query_set = set(query_keywords)
        skill_set = set(skill_keywords)

        if query_set and skill_set:
            overlap = len(query_set & skill_set)
            score += overlap * 0.3

            # 如果查询词包含在技能关键词中
            for kw in query_keywords:
                if kw in skill_keywords:
                    score += 0.2

        # 2. 技能名称匹配
        skill_name_lower = skill_name.lower()
        for kw in query_keywords:
            if kw in skill_name_lower:
                score += 0.4

        # 3. 部分匹配（模糊）
        for kw in query_keywords:
            if len(kw) > 2:
                for sk in skill_keywords:
                    if kw in sk or sk in kw:
                        score += 0.15

        return score

    def _extract_skill_content(self, skill_name: str) -> str:
        """提取技能文件内容"""
        # 从 index.md 中提取该技能的描述
        index_file = os.path.join(self.skills_dir, "index.md")
        if not os.path.exists(index_file):
            return ""

        with open(index_file, "r", encoding="utf-8") as f:
            content = f.read()

        # 找到技能所在的行
        lines = content.split("\n")
        for i, line in enumerate(lines):
            if skill_name in line and "|" in line:
                # 提取表格行
                return line

        return ""


# 全局检索器实例
_retriever: Optional[SkillRetriever] = None
_retriever_skills_dir: Optional[str] = None


def get_retriever(skills_dir: Optional[str] = None) -> SkillRetriever:
    """获取全局检索器实例"""
    global _retriever, _retriever_skills_dir

    # 如果没有指定路径，使用默认
    if skills_dir is None:
        # 计算项目根目录：skill_retriever.py -> mbti -> src -> project
        module_path = os.path.abspath(__file__)
        skills_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(module_path))),
            "skills"
        )

    # 如果路径变化了，重新创建
    if _retriever is None or _retriever_skills_dir != skills_dir:
        _retriever = SkillRetriever(skills_dir)
        _retriever_skills_dir = skills_dir

    return _retriever
