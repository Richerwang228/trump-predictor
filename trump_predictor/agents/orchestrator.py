"""
Orchestrator — 总协调器
移植自 Polyseer: src/lib/agents/orchestrator.ts（简化版）

负责协调完整的分析流水线：
Planner → Researcher → Critic → Analyst → Reporter

支持两种回调：
- on_step: 步骤级别
- on_log: 细粒度日志 (icon, title, detail, card_type)
"""
from __future__ import annotations

from typing import Callable, Optional
from loguru import logger

from ..config import config
from ..forecasting.types import Evidence
from ..forecasting.report_card import make_forecast_card, ForecastCard

from .planner import plan_agent
from .researcher import researcher_agent
from .critic import critic_agent
from .analyst import analyst_agent_with_critique
from .reporter import reporter_agent

# 回调类型
StepCallback = Callable[[str, str, str], None]
LogCallback = Callable[[str, str, str, str], None]  # icon, title, detail, card_type


def _noop_step(a: str, b: str, c: str = ""):
    pass

def _noop_log(a: str, b: str, c: str = "", d: str = ""):
    pass


async def run_analysis(
    question: str,
    market_prob: float = None,
    p0: float = 0.5,
    on_step: StepCallback = None,
    on_log: LogCallback = None,
) -> ForecastCard:
    step = on_step or _noop_step
    log = on_log or _noop_log

    # ========== Step 1: Planner ==========
    step("planner", "running", "正在拆解问题为子声明和搜索关键词...")
    log("🧠", "Planner Agent 启动", config.llm.primary_model, "agent_start")

    plan = plan_agent(question)

    # 展示子声明
    for i, sc in enumerate(plan.subclaims, 1):
        log("📌", f"子声明 {i}", sc[:120], "subclaim")
    # 展示搜索词
    for seed in plan.search_seeds:
        log("🏷️", seed[:70], "", "keyword")
    if plan.adjacent_seeds:
        log("🌐", f"外围催化剂: {len(plan.adjacent_seeds)} 个", ", ".join(plan.adjacent_seeds[:3]) + "...", "info")
    if plan.key_variables:
        log("📊", "关键变量", ", ".join(plan.key_variables[:5]), "info")

    step("planner", "done", f"{len(plan.subclaims)} 子声明, {len(plan.search_seeds)} 搜索词")

    # ========== Step 2: Researcher ==========
    step("researcher", "running", f"开始并发搜索 {len(plan.search_seeds)} 个关键词...")
    log("🔍", "Researcher Agent 启动", f"并发搜索 | 模型: {config.llm.primary_model}", "agent_start")

    pro_evidence, con_evidence = await researcher_agent(
        question=question,
        search_seeds=plan.search_seeds,
        adjacent_seeds=plan.adjacent_seeds,
        log=log,
    )

    all_evidence = pro_evidence + con_evidence
    log("📊", "搜索阶段完成",
        f"PRO: {len(pro_evidence)} 条 | CON: {len(con_evidence)} 条 | 总计: {len(all_evidence)}",
        "stats")
    step("researcher", "done", f"PRO {len(pro_evidence)} / CON {len(con_evidence)}")

    if not all_evidence:
        log("⚠️", "未找到任何证据", "返回先验概率", "warning")
        step("critic", "done", "跳过"); step("analyst", "done", "跳过"); step("reporter", "done", "跳过")
        return make_forecast_card(
            question=question, p0=p0, p_neutral=p0, p_aware=None, alpha=0.1,
            drivers=plan.subclaims, influence=[], clusters=[], provenance=[],
            markdown_report=f"# 分析结果\n\n未找到相关证据。先验概率: {p0 * 100:.1f}%",
        )

    # ========== Step 3: Critic ==========
    step("critic", "running", "正在审查证据质量和缺口...")
    log("🕵️", "Critic Agent 启动", f"审查 {len(all_evidence)} 条证据", "agent_start")

    critique = critic_agent(question, pro_evidence, con_evidence)

    if critique.follow_up_searches:
        for fs in critique.follow_up_searches[:5]:
            log("🔄", f"补充搜索建议", f"[{fs.side}] {fs.query[:60]}", "follow_up")

    step("critic", "done", f"{len(critique.follow_up_searches)} 个补充搜索")

    # 执行补充搜索
    if critique.follow_up_searches:
        follow_ups = critique.follow_up_searches[:5]
        step("critic", "running", f"执行 {len(follow_ups)} 个补充搜索...")
        from .researcher import search_tavily, extract_evidence_from_results
        for fs in follow_ups:
            results = await search_tavily(fs.query, max_results=3, log=log)
            side = "PRO" if fs.side in ("FOR", "BOTH") else "CON"
            new_evidence = extract_evidence_from_results(question, results, fs.query, side, log)
            all_evidence.extend(new_evidence)
        log("📊", "补充搜索完成", f"总计 {len(all_evidence)} 条证据", "stats")
        step("critic", "done", f"补充后 {len(all_evidence)} 条")

    # ========== Step 4: Analyst ==========
    step("analyst", "running", "正在贝叶斯概率聚合...")
    log("📈", "Analyst Agent 启动", f"先验 p0={p0*100:.0f}% | {len(all_evidence)} 条证据", "agent_start")

    analysis = analyst_agent_with_critique(
        question=question, p0=p0, evidence=all_evidence,
        critique=critique, market_prob=market_prob,
    )

    p_neutral = analysis["p_neutral"]
    p_aware = analysis.get("p_aware")
    direction = "YES" if p_neutral > 0.5 else "NO"

    # 显示概率结果
    log("🎯", f"AI 概率: {direction} {p_neutral * 100:.1f}%",
        f"先验 {p0*100:.0f}% → 后验 {p_neutral*100:.1f}%",
        "probability")

    # 显示影响力最大的证据
    influence = analysis.get("influence", [])
    if influence:
        sorted_inf = sorted(influence, key=lambda x: abs(x.delta_pp), reverse=True)
        for inf in sorted_inf[:5]:
            sign = "+" if inf.delta_pp > 0 else ""
            log("📌", f"Δpp = {sign}{inf.delta_pp * 100:.1f}%", inf.evidence_id, "influence")

    step("analyst", "done", f"{direction} {p_neutral * 100:.1f}%")

    # ========== Step 5: Reporter ==========
    step("reporter", "running", "正在生成中文分析报告...")
    log("📝", "Reporter Agent 启动", config.llm.small_model, "agent_start")

    filtered_evidence = analysis.get("filtered_evidence", all_evidence)
    report = reporter_agent(
        question=question, p0=p0, p_neutral=p_neutral, p_aware=p_aware,
        influence=analysis["influence"], clusters=analysis["clusters"],
        drivers=plan.subclaims, evidence=filtered_evidence,
    )

    log("✅", "报告生成完成", f"约 {len(report)} 字", "success")
    step("reporter", "done", "完成")

    card = make_forecast_card(
        question=question, p0=p0, p_neutral=p_neutral, p_aware=p_aware, alpha=0.1,
        drivers=plan.subclaims, influence=analysis["influence"],
        clusters=analysis["clusters"],
        provenance=[url for ev in filtered_evidence for url in ev.urls],
        markdown_report=report,
    )

    log("🎉", f"分析完成: {direction} ({p_neutral * 100:.1f}%)", "", "complete")
    return card
