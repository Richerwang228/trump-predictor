"""
贝叶斯概率聚合引擎
直接移植自 Polyseer: src/lib/forecasting/aggregator.ts

核心算法：
1. 将先验概率 p0 转换到 logit 空间
2. 对每个证据聚类，计算修剪均值 LLR × 有效样本数
3. 将所有聚类贡献累加到 logit
4. 通过 sigmoid 转回概率空间
"""
from __future__ import annotations

from .types import Evidence, ClusterMeta, InfluenceItem
from .evidence import evidence_log_lr
from .cluster import cluster_by_origin, effective_count
from .math_utils import logit, sigmoid, trimmed_mean


def aggregate_neutral(
    p0: float,
    evidence: list[Evidence],
    rho_by_cluster: dict[str, float] | None = None,
    trim_fraction: float = 0.2,
) -> dict:
    """
    纯证据驱动的概率聚合（不使用市场信息）
    
    Args:
        p0: 先验概率
        evidence: 证据列表
        rho_by_cluster: 各聚类的相关系数覆盖值
        trim_fraction: 修剪均值的切割比例
    
    Returns:
        {
            "p_neutral": 聚合后的概率,
            "influence": 各证据的影响力列表,
            "clusters": 聚类元数据列表
        }
    """
    if rho_by_cluster is None:
        rho_by_cluster = {}

    clusters = cluster_by_origin(evidence)
    l = logit(p0)  # 在 logit 空间做累加
    meta: list[ClusterMeta] = []
    contrib: dict[str, float] = {}

    for cid, items in clusters.items():
        m = len(items)
        rho = rho_by_cluster.get(cid, 0.6 if m > 1 else 0.0)
        m_eff = effective_count(m, rho)
        llrs = [evidence_log_lr(e) for e in items]
        mean_llr = trimmed_mean(llrs, trim_fraction)
        c = m_eff * mean_llr
        contrib[cid] = c
        l += c
        meta.append(ClusterMeta(
            cluster_id=cid, size=m, rho=rho, m_eff=m_eff, mean_llr=mean_llr
        ))

    p_neutral = sigmoid(l)

    # 计算每条证据的影响力：去掉这条后概率变化多少
    influence: list[InfluenceItem] = []
    for cid, items in clusters.items():
        for ev in items:
            others = [e for e in items if e.id != ev.id]
            alt = 0.0
            if others:
                rho_alt = rho_by_cluster.get(cid, 0.6 if len(others) > 1 else 0.0)
                m_eff_alt = effective_count(len(others), rho_alt)
                mean_alt = trimmed_mean([evidence_log_lr(e) for e in others], 0.2)
                alt = m_eff_alt * mean_alt

            l_without = l - contrib[cid] + alt
            p_without = sigmoid(l_without)
            influence.append(InfluenceItem(
                evidence_id=ev.id,
                log_lr=evidence_log_lr(ev),
                delta_pp=abs(p_neutral - p_without),
            ))

    return {
        "p_neutral": p_neutral,
        "influence": influence,
        "clusters": meta,
    }


def blend_market(p_neutral: float, market_prob: float, alpha: float = 0.1) -> float:
    """
    将 AI 纯证据概率与市场价格融合
    
    alpha 控制市场信息的权重（默认 0.1 = 很低权重，以避免锚定效应）
    """
    return sigmoid(logit(p_neutral) + alpha * logit(market_prob))
