"""
证据质量评分与 Log-Likelihood Ratio 计算
直接移植自 Polyseer: src/lib/forecasting/evidence.ts
"""
from __future__ import annotations

import math
import time
from .types import Evidence
from .math_utils import clamp


# 各等级证据的 LLR 上限
TYPE_CAPS: dict[str, float] = {"A": 1.0, "B": 0.6, "C": 0.3, "D": 0.2}

# 影响力计算权重分配
WEIGHTS = {
    "v": 0.45,  # 可验证性 (verifiability)
    "r": 0.25,  # 独立佐证 (corroborations)
    "u": 0.15,  # 一致性 (consistency)
    "t": 0.15,  # 时效性 (recency)
}

# 首次报道的惩罚因子（1.0 = 不惩罚）
FIRST_REPORT_PENALTY = 1.0


def recency_score(iso: str | None, now: float | None = None) -> float:
    """
    计算时效性评分 [0, 1]
    越新的证据评分越高，半衰期 120 天
    """
    if now is None:
        now = time.time() * 1000  # 毫秒
    if not iso:
        return 0.5  # 未知时效 → 中性

    try:
        from datetime import datetime, timezone
        dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        ts = dt.timestamp() * 1000
    except (ValueError, TypeError):
        return 0.5

    days = max(0, (now - ts) / (1000 * 60 * 60 * 24))
    half_life = 120
    score = 1 / (1 + days / half_life)
    return clamp(score, 0, 1)


def r_from_corroborations(k: int, k0: float = 1.0) -> float:
    """从独立佐证数计算佐证评分"""
    return 1 - math.exp(-k0 * max(0, k))


def evidence_log_lr(e: Evidence) -> float:
    """
    计算单条证据的 Log-Likelihood Ratio
    
    综合考虑：
    - 证据质量等级 (A/B/C/D) → 决定了 LLR 上限
    - 可验证性 (verifiability)
    - 独立佐证数 (corroborations)
    - 一致性 (consistency)
    - 时效性 (recency)
    - 方向性 (polarity: +1/-1)
    """
    # 如果有手动覆盖的 LLR，直接使用
    if e.log_lr_hint is not None:
        return e.log_lr_hint

    c = TYPE_CAPS[e.type]
    ver = clamp(e.verifiability, 0, 1)
    cons = clamp(e.consistency, 0, 1)
    r = r_from_corroborations(e.corroborations_indep)
    t = recency_score(e.published_at)

    val = e.polarity * c * (
        WEIGHTS["v"] * ver +
        WEIGHTS["r"] * r +
        WEIGHTS["u"] * cons +
        WEIGHTS["t"] * t
    )

    if e.first_report:
        val *= FIRST_REPORT_PENALTY

    return clamp(val, -c, c)
