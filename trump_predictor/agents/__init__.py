# 多 Agent 深度研究模块 — 移植自 Polyseer 的研究方法论
#
# 模块结构：
#   orchestrator.py — 总协调器（运行完整流水线）
#   planner.py      — 问题拆解 + 搜索策略
#   researcher.py   — Tavily 搜索 + 证据提取
#   critic.py       — 证据审查 + 缺口分析
#   analyst.py      — 贝叶斯概率分析（含 Critic 反馈）
#   reporter.py     — 中文 Markdown 报告生成

from .orchestrator import run_analysis
from .planner import plan_agent, Plan
from .researcher import researcher_agent
from .critic import critic_agent, Critique
from .analyst import analyst_agent, analyst_agent_with_critique
from .reporter import reporter_agent

__all__ = [
    "run_analysis",
    "plan_agent", "Plan",
    "researcher_agent",
    "critic_agent", "Critique",
    "analyst_agent", "analyst_agent_with_critique",
    "reporter_agent",
]
