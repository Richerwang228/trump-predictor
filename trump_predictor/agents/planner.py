"""
Planner Agent — 问题拆解与搜索策略规划
直接移植自 Polyseer: src/lib/agents/planner.ts

功能：将预测市场问题拆解为子声明、搜索关键词、关键变量和决策标准
"""
from typing import Optional, List
from datetime import datetime
from pydantic import BaseModel, Field
from ..llm_client import generate_object
from ..config import config


class RecencyConfig(BaseModel):
    """时效性配置"""
    needed: bool = Field(description="是否需要严格的时间限制")
    start_date: Optional[str] = Field(default=None, description="ISO 日期 (YYYY-MM-DD)")


class Plan(BaseModel):
    """Planner Agent 的输出"""
    subclaims: List[str] = Field(
        min_length=2, max_length=10,
        description="可能导致结果的因果路径"
    )
    key_variables: List[str] = Field(
        min_length=2, max_length=15,
        description="值得监控的可观测指标"
    )
    search_seeds: List[str] = Field(
        min_length=10, max_length=20,
        description="具有时间限制的具体搜索查询（10-20 个）"
    )
    decision_criteria: List[str] = Field(
        min_length=3, max_length=8,
        description="判断问题的明确标准"
    )
    recency: RecencyConfig = Field(description="时效性指导")
    adjacent_event_types: List[str] = Field(
        min_length=4, max_length=10,
        description="间接影响的催化剂类别"
    )
    adjacent_seeds: List[str] = Field(
        min_length=6, max_length=12,
        description="针对催化剂/竞争者/平台变化的搜索查询"
    )


def plan_agent(question: str) -> Plan:
    """
    Planner Agent：将预测市场问题拆解为可研究的子问题
    
    Args:
        question: 预测市场问题（如 "Will Trump sign an executive order on X?"）
    
    Returns:
        Plan 对象，包含子声明、搜索关键词、关键变量等
    """
    today = datetime.now().strftime("%Y-%m-%d")
    return generate_object(
        model=config.llm.primary_model,
        schema=Plan,
        system=f"""You are the Planner. Break the forecasting question into causal pathways and research directions.
Today's date is {today}.

CRITICAL: Your training data is OUTDATED. The world has changed since your training cutoff.
Do NOT rely on your internal knowledge about current events — you may be wrong.
Focus on generating search queries that will find the LATEST information (include '{today[:4]}' in queries).
Focus on WHAT COULD CAUSE the outcome, not what the final state looks like.""",
        prompt=f"""Question: {question}

CRITICAL: This is a PREDICTION question, not a fact-checking question. Focus on causal factors and pathways to the outcome.

Break this down into:

- subclaims: 2-10 CAUSAL PATHWAYS that could lead to this outcome
  * NOT final states like "Trump signs the order"
  * Instead: "Congressional pressure forces action", "Upcoming election motivates signing", "Legal challenges delay signing"
  * Focus on MECHANISMS and CAUSES that could produce the outcome

- keyVariables: 2-15 LEADING INDICATORS to monitor for early signals
  * Political signals, economic metrics, institutional changes
  * Things that would change BEFORE the outcome occurs

- searchSeeds: Provide 10-20 specific search queries targeting causal factors
  * e.g., "Trump executive order 2026", "Trump policy announcement March 2026"
  * Prefer diversified phrasing, include time qualifiers (e.g., 2026, recent)
  * Focus on searching for drivers, not end states

- decisionCriteria: 3-8 clear criteria for what would constitute evidence of the pathways

- recency: Decide if strict recency is required. If yes, set needed=true and propose a startDate (ISO, e.g., 2025-01-01). If not, set needed=false.

- adjacentEventTypes: 4-10 general catalyst categories (e.g., policy changes, regulatory/legal, media coverage, viral trends, geopolitical events) that could affect the outcome indirectly.

- adjacentSeeds: 6-12 specific queries combining adjacentEventTypes with entities in this domain and include 2026 when appropriate.

Return JSON matching the schema.""",
    )
