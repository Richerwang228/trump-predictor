"""
贝叶斯概率数学工具函数
直接移植自 Polyseer: src/lib/forecasting/math.ts
"""
from __future__ import annotations

import math


def clamp(x: float, lo: float, hi: float) -> float:
    """将值限制在 [lo, hi] 范围内"""
    return min(hi, max(lo, x))


def logit(p: float) -> float:
    """概率 → 对数几率 (log-odds)"""
    return math.log(p / (1 - p))


def sigmoid(x: float) -> float:
    """对数几率 → 概率"""
    return 1 / (1 + math.exp(-x))


def trimmed_mean(values: list[float], trim_fraction: float = 0.2) -> float:
    """
    修剪均值：去掉首尾 trim_fraction 比例的极端值后取平均
    用于减少异常证据的影响
    """
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    t = max(0, math.floor(trim_fraction * len(sorted_vals)))
    trimmed = sorted_vals[t:len(sorted_vals) - t] if t > 0 else sorted_vals
    if not trimmed:
        trimmed = sorted_vals
    return sum(trimmed) / len(trimmed)
