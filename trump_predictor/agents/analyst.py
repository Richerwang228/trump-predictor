"""
Analyst Agent — 贝叶斯概率分析
直接移植自 Polyseer: src/lib/agents/analyst.ts

功能：综合证据 + Critic 反馈 → 贝叶斯概率聚合
"""
from typing import Optional, List, Dict
from loguru import logger

from ..llm_client import generate_object
from ..config import config
from ..forecasting.types import Evidence, ClusterMeta, InfluenceItem
from ..forecasting.aggregator import aggregate_neutral, blend_market
from ..forecasting.evidence import evidence_log_lr, TYPE_CAPS
from ..forecasting.math_utils import clamp
from .critic import Critique

from pydantic import BaseModel, Field


# ============================================================
# 辅助：相关性过滤（用 LLM 判断证据是否与问题相关）
# ============================================================

class RelevanceItem(BaseModel):
    id: str
    is_relevant: bool
    reasoning: str = Field(description="为什么相关/不相关")


class RelevanceResult(BaseModel):
    relevant_evidence: List[RelevanceItem] = Field(default_factory=list)


def analyze_topic_relevance(evidence: List[Evidence], question: str) -> List[str]:
    """用 LLM 分析证据的主题相关性，返回相关证据 ID 列表"""
    if not evidence:
        return []

    try:
        evidence_text = "\n".join(
            f"ID: {e.id}\nClaim: \"{e.claim}\"\nURLs: {', '.join(e.urls) or 'None'}"
            for e in evidence
        )

        from datetime import datetime
        today = datetime.now().strftime("%Y-%m-%d")
        result = generate_object(
            model=config.llm.small_model,
            schema=RelevanceResult,
            system=f"""You are a relevance analyzer. Determine if evidence items are directly relevant to the prediction question.
Today's date is {today}. Your training data may be outdated — base your judgment ONLY on the evidence provided.

RELEVANCE CRITERIA:
- Evidence must be about the SAME subject/entity as the question
- Evidence must relate to the SAME context or domain
- Evidence must provide information that could reasonably influence the prediction
- Recent evidence (close to {today}) is more relevant than old evidence""",
            prompt=f"""Question: "{question}"

Analyze each piece of evidence for relevance:

{evidence_text}

For each evidence item, determine if it's directly relevant to answering the prediction question.""",
        )

        relevant_ids = [
            item.id for item in result.relevant_evidence if item.is_relevant
        ]

        filtered = [
            item for item in result.relevant_evidence if not item.is_relevant
        ]
        if filtered:
            logger.info("🔍 主题相关性过滤:")
            for item in filtered:
                logger.info(f"  ❌ {item.id}: {item.reasoning}")

        return relevant_ids

    except Exception as e:
        logger.warning(f"⚠️ 主题相关性分析失败，保留所有证据: {e}")
        return [ev.id for ev in evidence]


# ============================================================
# 辅助：时效性加权
# ============================================================

def recency_multiplier(published_at: Optional[str]) -> float:
    """根据发布日期计算时效性乘数"""
    if not published_at:
        return 0.85  # 未知日期 → 降权

    try:
        from datetime import datetime, timezone
        import time
        dt = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
        now = time.time()
        days = max(0, (now - dt.timestamp()) / (60 * 60 * 24))
    except (ValueError, TypeError):
        return 0.85

    # 分段加权：
    # 0-30 天：强加权
    # 31-180 天：适度加权
    # 181-365 天：轻微降权
    # >365 天：较重降权
    if days <= 30:
        return 1.35
    if days <= 180:
        return 1.20
    if days <= 365:
        return 0.95
    return 0.85


def pathway_boost(path: Optional[str]) -> float:
    """按影响路径类型给予加成"""
    if not path:
        return 0.0
    key = path.lower()
    if "platform" in key or "policy" in key or "distribution" in key:
        return 0.30
    if "release" in key or "tour" in key or "product" in key:
        return 0.30
    if "viral" in key:
        return 0.20
    if "award" in key or "media" in key:
        return 0.15
    if "regulatory" in key or "legal" in key:
        return 0.25
    if "macro" in key or "geopolitical" in key:
        return 0.20
    return 0.10  # 默认轻微加成


# ============================================================
# 主分析函数
# ============================================================

def analyst_agent(
    question: str,
    p0: float,
    evidence: List[Evidence],
    rho_by_cluster: Optional[Dict[str, float]] = None,
    market_prob: Optional[float] = None,
) -> dict:
    """
    基础 Analyst Agent（不含 Critic 反馈）
    """
    result = aggregate_neutral(p0, evidence, rho_by_cluster)
    p_aware = None
    if market_prob is not None:
        p_aware = blend_market(result["p_neutral"], market_prob, 0.1)

    return {
        "p_neutral": result["p_neutral"],
        "p_aware": p_aware,
        "influence": result["influence"],
        "clusters": result["clusters"],
    }


def analyst_agent_with_critique(
    question: str,
    p0: float,
    evidence: List[Evidence],
    critique: Critique,
    rho_by_cluster: Optional[Dict[str, float]] = None,
    market_prob: Optional[float] = None,
) -> dict:
    """
    含 Critic 反馈的 Analyst Agent
    
    流程：
    1. 过滤被 Critic 标记的证据（重复、数据问题）
    2. 用 LLM 分析主题相关性
    3. 应用时效性加权
    4. 应用路径加权
    5. 应用 Critic 的相关性调整
    6. 贝叶斯概率聚合
    """
    if rho_by_cluster is None:
        rho_by_cluster = {}

    # Step 1: 过滤被 Critic 标记的证据
    filtered = [e for e in evidence if not any(
        e.id.find(flag) >= 0 or e.origin_id.find(flag) >= 0
        for flag in critique.duplication_flags
    ) and not any(
        concern.lower() in e.claim.lower() or concern.lower() in e.origin_id.lower()
        for concern in critique.data_concerns
    )]

    # Step 2: 主题相关性过滤
    logger.info(f"🔍 分析 {len(filtered)} 条证据的主题相关性...")
    relevant_ids = analyze_topic_relevance(filtered, question)
    topic_filtered = [e for e in filtered if e.id in relevant_ids]
    off_topic = len(filtered) - len(topic_filtered)
    if off_topic > 0:
        logger.warning(f"🚨 过滤了 {off_topic} 条偏题证据")
        filtered = topic_filtered

    # Step 3: 时效性加权
    recency_scaled = []
    for e in filtered:
        mult = recency_multiplier(e.published_at)
        base = e.log_lr_hint if e.log_lr_hint is not None else evidence_log_lr(e)
        cap = TYPE_CAPS[e.type]
        hinted = clamp(base * mult, -cap, cap)
        recency_scaled.append(e.model_copy(update={"log_lr_hint": hinted}))

    # Step 4: 路径加权
    pathway_scaled = []
    for e in recency_scaled:
        strength = max(0, min(1, e.connection_strength)) if e.connection_strength is not None else 0
        p_boost = pathway_boost(e.pathway)
        if strength <= 0 and p_boost <= 0:
            pathway_scaled.append(e)
            continue
        base = e.log_lr_hint if e.log_lr_hint is not None else evidence_log_lr(e)
        cap = TYPE_CAPS[e.type]
        scale = 1 + p_boost * strength
        hinted = clamp(base * scale, -cap, cap)
        pathway_scaled.append(e.model_copy(update={"log_lr_hint": hinted}))

    # Step 5: 应用 Critic 的相关性调整
    adjusted_rho = {**rho_by_cluster}
    for cluster_id, adj in critique.correlation_adjustments.items():
        adjusted_rho[cluster_id] = adj

    logger.info(
        f"📊 Analyst 应用 Critic 反馈: "
        f"过滤了 {len(evidence) - len(filtered)} 条, "
        f"调整了 {len(critique.correlation_adjustments)} 个相关性"
    )

    # Step 6: 贝叶斯概率聚合
    result = aggregate_neutral(p0, pathway_scaled, adjusted_rho)
    p_aware = None
    if market_prob is not None:
        p_aware = blend_market(result["p_neutral"], market_prob, 0.1)

    return {
        "p_neutral": result["p_neutral"],
        "p_aware": p_aware,
        "influence": result["influence"],
        "clusters": result["clusters"],
        "filtered_evidence": pathway_scaled,
    }
