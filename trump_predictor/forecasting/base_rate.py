"""
基础概率估算（Wilson 置信区间法）
直接移植自 Polyseer: src/lib/forecasting/baseRate.ts
"""
import math


def prior_from_reference_class(trials: int, successes: int, z: float = 1.96) -> float:
    """
    用 Wilson 置信区间法从历史参考类别估算先验概率
    
    例如：历史上类似事件发生了 30 次中的 10 次，
    则先验 ≈ Wilson 区间中点
    
    Args:
        trials: 总尝试次数
        successes: 成功次数
        z: 置信度 z 值（默认 1.96 = 95% 置信区间）
    """
    if trials <= 0:
        return 0.5

    p_hat = successes / trials
    denom = 1 + (z ** 2) / trials
    center = p_hat + (z ** 2) / (2 * trials)
    rad = z * math.sqrt(p_hat * (1 - p_hat) / trials + (z ** 2) / (4 * trials ** 2))
    lo = (center - rad) / denom
    hi = (center + rad) / denom
    mid = 0.5 * (lo + hi)
    return min(1 - 1e-6, max(1e-6, mid))
