"""
Reporter Agent — 生成结构化分析报告
直接移植自 Polyseer: src/lib/agents/reporter.ts

功能：将分析结果转化为人类可读的 Markdown 报告
"""
from __future__ import annotations

from ..llm_client import generate_text
from ..config import config
from ..forecasting.types import Evidence, InfluenceItem, ClusterMeta


def reporter_agent(
    question: str,
    p0: float,
    p_neutral: float,
    p_aware: float | None,
    influence: list[InfluenceItem],
    clusters: list[ClusterMeta],
    drivers: list[str],
    evidence: list[Evidence],
    top_n: int = 12,
) -> str:
    """
    Reporter Agent：生成 Markdown 格式的分析报告
    
    Returns:
        Markdown 格式的完整分析报告字符串
    """
    # 按影响力排序取 top N
    top = sorted(influence, key=lambda x: x.delta_pp, reverse=True)[:top_n]

    # 构建证据映射
    evidence_map = {ev.id: ev for ev in evidence}
    cluster_map = {c.cluster_id: c for c in clusters}

    # 构建证据目录
    catalog_lines = []
    for t in top:
        ev = evidence_map.get(t.evidence_id)
        if not ev:
            continue
        
        domain = "unknown"
        if ev.urls:
            try:
                from urllib.parse import urlparse
                domain = urlparse(ev.urls[0]).hostname or "unknown"
                domain = domain.replace("www.", "")
            except Exception:
                pass

        cluster = cluster_map.get(ev.origin_id)
        cluster_info = f"cluster={cluster.cluster_id}, rho={cluster.rho:.2f}, mEff={cluster.m_eff:.2f}" if cluster else "cluster=n/a"
        
        sign = "+" if ev.polarity > 0 else "-"
        catalog_lines.append(
            f"- {ev.id} | {sign} | Type {ev.type} | Δpp={t.delta_pp * 100:.2f} | "
            f"logLR={t.log_lr:.3f} | ver={ev.verifiability:.2f} | "
            f"corrInd={ev.corroborations_indep} | cons={ev.consistency:.2f} | "
            f"date={ev.published_at or 'n/a'} | src={domain} | {cluster_info}\n"
            f"  Claim: {ev.claim}"
        )

    catalog_text = "\n".join(catalog_lines)
    prediction_direction = "YES" if p_neutral > 0.5 else "NO"
    confidence = abs(p_neutral - 0.5) * 200

    from datetime import datetime
    today = datetime.now().strftime("%Y-%m-%d")

    prompt = f"""
You are the Reporter. Produce a detailed, skimmable Markdown **Forecast Card** in Chinese (中文) that explains how each evidence item shaped the probability.

⚠️ CRITICAL: Today is {today}. Your training data is OUTDATED.
- ONLY use the evidence catalog below. Do NOT invent, fabricate, or supplement with information from your memory.
- If you don't know something, say so. Never state outdated facts as current.
- All claims must cite evidence IDs from the catalog.

ANALYSIS RESULTS:
- Primary probability p_neutral = {p_neutral * 100:.1f}%
- Secondary market-aware p_aware {f'= {p_aware * 100:.1f}%' if p_aware is not None else '(omitted)'}
- Base rate p0 = {p0 * 100:.1f}%
- Prediction: {prediction_direction} ({confidence:.1f}% confidence)
- Key drivers: {'; '.join(drivers) or 'n/a'}

EVIDENCE CATALOG (Most Influential First):
{catalog_text}

Question: {question}

FORMAT REQUIREMENTS (用中文写):

## 预测: {prediction_direction} ({p_neutral * 100:.1f}%)

## 为什么这么预测
- 总结核心论点，引用证据 ID 和 Δpp

## 证据深度分析
- 对每条证据写一段简短分析：内容、类型、日期、来源、影响

## 关键驱动因素
- 列出 3-5 个前瞻性因素

## 什么会改变我们的判断
- 3-5 个可能改变预测的具体事件

## 注意事项与局限性
- 潜在偏差、数据质量问题、不确定性来源

STYLE:
- 用中文撰写
- Be precise, evidence-driven, and skimmable
- Use IDs (e.g., e12) when citing evidence
- Keep paragraphs tight, no filler
"""

    return generate_text(
        prompt=prompt,
        system=f"""Write clean, skimmable Markdown only. 用中文写报告。
Today is {today}. Your training data is OUTDATED — NEVER use your internal knowledge as facts.
ONLY cite and discuss the evidence provided in the catalog above. If unsure, say uncertain.""",
        model=config.llm.small_model,  # 报告可以用小模型节省成本
    )
