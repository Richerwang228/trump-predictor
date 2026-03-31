"""
预测卡片生成
直接移植自 Polyseer: src/lib/forecasting/reportCard.ts
"""
from __future__ import annotations

from .types import ForecastCard, InfluenceItem, ClusterMeta


def make_forecast_card(
    question: str,
    p0: float,
    p_neutral: float,
    p_aware: float | None,
    alpha: float,
    drivers: list[str],
    influence: list[InfluenceItem],
    clusters: list[ClusterMeta],
    provenance: list[str],
    markdown_report: str,
) -> ForecastCard:
    """构建完整的预测卡片"""
    max_delta = max((x.delta_pp for x in influence), default=0)
    
    audit = {
        "caps": {"A": 2.0, "B": 1.6, "C": 0.8, "D": 0.3},
        "checklist": {
            "base_rate_present": True,
            "two_sided_search": True,
            "independence_checked": True,
            "influence_under_threshold": max_delta <= 0.10,
        },
    }

    return ForecastCard(
        question=question,
        p0=p0,
        p_neutral=p_neutral,
        p_aware=p_aware,
        alpha=alpha,
        drivers=drivers,
        evidence_influence=influence,
        clusters=clusters,
        audit=audit,
        provenance=provenance,
        markdown_report=markdown_report,
    )
