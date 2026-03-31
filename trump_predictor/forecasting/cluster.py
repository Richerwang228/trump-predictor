"""
证据聚类与有效样本数计算
直接移植自 Polyseer: src/lib/forecasting/cluster.ts
"""
from __future__ import annotations

from .types import Evidence


def cluster_by_origin(evidence: list[Evidence]) -> dict[str, list[Evidence]]:
    """
    按来源 (origin_id) 对证据分组
    相同来源的证据会被归入同一聚类，后续会降权处理（防止同质信息重复计数）
    """
    clusters: dict[str, list[Evidence]] = {}
    for ev in evidence:
        if ev.origin_id not in clusters:
            clusters[ev.origin_id] = []
        clusters[ev.origin_id].append(ev)
    return clusters


def effective_count(m: int, rho: float) -> float:
    """
    计算有效独立样本数
    
    当聚类内证据高度相关 (rho→1) 时，m 条证据只算 ~1 条
    当完全独立 (rho=0) 时，m 条算满 m 条
    
    公式: m_eff = m / (1 + (m-1) * rho)
    """
    r = min(0.99, max(0, rho))
    return m / (1 + (m - 1) * r)
