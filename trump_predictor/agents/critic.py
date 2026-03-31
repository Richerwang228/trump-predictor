"""
Critic Agent — 证据审查与缺口分析
直接移植自 Polyseer: src/lib/agents/critic.ts

功能：审查收集到的证据，找出缺口、重复、偏差，建议补充搜索
"""
from typing import List, Dict
from pydantic import BaseModel, Field
from ..llm_client import generate_object
from ..config import config
from ..forecasting.types import Evidence


class FollowUpSearch(BaseModel):
    """补充搜索建议"""
    query: str = Field(description="具体搜索查询")
    rationale: str = Field(description="为什么需要这个搜索")
    side: str = Field(description="目标方向: FOR / AGAINST / NEUTRAL / BOTH")


class Critique(BaseModel):
    """Critic Agent 的输出"""
    missing: List[str] = Field(
        default_factory=list,
        description="缺失的反驳证据或失败模式"
    )
    duplication_flags: List[str] = Field(
        default_factory=list,
        description="疑似重复的证据 ID"
    )
    data_concerns: List[str] = Field(
        default_factory=list,
        description="数据测量或选择偏差风险"
    )
    follow_up_searches: List[FollowUpSearch] = Field(
        default_factory=list, max_length=10,
        description="针对性的补充搜索建议"
    )
    correlation_adjustments: Dict[str, float] = Field(
        default_factory=dict,
        description="证据聚类的相关性调整建议（origin_id → 相关系数）"
    )
    confidence_issues: List[str] = Field(
        default_factory=list,
        description="应降低预测置信度的因素"
    )


def critic_agent(question: str, pro: List[Evidence], con: List[Evidence]) -> Critique:
    """
    Critic Agent：审查证据质量，找出缺口和偏差
    
    Args:
        question: 预测市场问题
        pro: 支持 YES 的证据列表
        con: 支持 NO 的证据列表
    
    Returns:
        Critique 对象，包含缺口分析和补充搜索建议
    """
    pro_text = "\n".join(
        f"- {e.id}: {e.claim} (Type {e.type}, Verifiability: {e.verifiability})"
        for e in pro
    )
    con_text = "\n".join(
        f"- {e.id}: {e.claim} (Type {e.type}, Verifiability: {e.verifiability})"
        for e in con
    )

    from datetime import datetime
    today = datetime.now().strftime("%Y-%m-%d")

    return generate_object(
        model=config.llm.primary_model,
        schema=Critique,
        system=f"""You are the Skeptic. Your job is to identify gaps, biases, and quality issues in the evidence, then provide actionable feedback.
Today's date is {today}. Your training data may be outdated — judge evidence ONLY on what is presented, not your memory.""",
        prompt=f"""Question: {question}

EVIDENCE ANALYSIS:
Supporting Evidence ({len(pro)} items):
{pro_text}

Contradicting Evidence ({len(con)} items):
{con_text}

CRITICAL ANALYSIS TASKS:
1. **TOPIC RELEVANCE**: Flag any evidence that is off-topic or unrelated to "{question}"
2. Identify missing evidence types or perspectives that would strengthen the analysis
3. **RECENCY ENFORCEMENT**: Flag evidence older than 2025-01-01 (or without a clear publication date) for removal
4. Flag potential duplicates by examining origin_id patterns and claim similarity
5. Note data quality concerns, selection biases, or methodological issues
6. Suggest specific follow-up searches to fill critical gaps (max 10)
7. Recommend correlation adjustments for evidence clusters (use origin_id as key, correlation value 0-1)
8. Identify factors that should reduce confidence in the final forecast

FOLLOW-UP SEARCH GUIDELINES:
- Target specific gaps in evidence coverage
- Add temporal constraints: include "2026" or "recent" for current events
- DO NOT prefix queries with outlet names (e.g., "Reuters ", "Bloomberg ")
- Use broad natural-language keywords tied to the entities and mechanisms
- Balance FOR/AGAINST perspectives
- Prioritize searches likely to find Type A/B evidence over Type C/D

Return comprehensive JSON analysis.""",
    )
