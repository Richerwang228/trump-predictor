# 贝叶斯概率数学引擎 — 移植自 Polyseer forecasting/
#
# 模块结构：
#   types.py      — 数据类型定义 (Evidence, ClusterMeta, InfluenceItem, ForecastCard)
#   math_utils.py — 数学工具 (clamp, logit, sigmoid, trimmed_mean)
#   evidence.py   — 证据质量评分 + Log-Likelihood Ratio 计算
#   cluster.py    — 证据聚类 + 有效样本数
#   base_rate.py  — 基础概率估算 (Wilson 置信区间)
#   aggregator.py — 贝叶斯概率聚合引擎（核心）
#   report_card.py — 预测卡片生成

from .types import Evidence, ClusterMeta, InfluenceItem, ForecastCard, SearchResult
from .math_utils import clamp, logit, sigmoid, trimmed_mean
from .evidence import evidence_log_lr, TYPE_CAPS
from .cluster import cluster_by_origin, effective_count
from .base_rate import prior_from_reference_class
from .aggregator import aggregate_neutral, blend_market
from .report_card import make_forecast_card

__all__ = [
    # Types
    "Evidence", "ClusterMeta", "InfluenceItem", "ForecastCard", "SearchResult",
    # Math
    "clamp", "logit", "sigmoid", "trimmed_mean",
    # Evidence
    "evidence_log_lr", "TYPE_CAPS",
    # Cluster
    "cluster_by_origin", "effective_count",
    # Base rate
    "prior_from_reference_class",
    # Aggregator
    "aggregate_neutral", "blend_market",
    # Report card
    "make_forecast_card",
]
