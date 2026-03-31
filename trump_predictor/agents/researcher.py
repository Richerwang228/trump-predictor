"""
Researcher Agent — 证据搜索与收集
移植自 Polyseer: src/lib/agents/researcher.ts
使用 Tavily API 替代原版的 Valyu API

功能：根据 Planner 的搜索关键词，通过 Tavily 搜索 PRO/CON 双方证据
优化：
  - asyncio.gather() 并发搜索（4 并发）
  - 提取并传递新闻发布日期 (published_date)
  - 细粒度日志回调
"""
from typing import Optional, List, Tuple, Callable
import asyncio
import uuid
from pydantic import BaseModel, Field
from loguru import logger

from ..llm_client import generate_object
from ..config import config
from ..forecasting.types import Evidence

# 日志回调类型
LogCallback = Callable[[str, str, str, str], None]


def _noop_log(icon: str, title: str, detail: str = "", card_type: str = ""):
    pass


class EvidenceExtraction(BaseModel):
    """LLM 从搜索结果中提取的单条证据"""
    claim: str = Field(description="证据的核心声明")
    polarity: int = Field(description="+1 支持 YES, -1 支持 NO")
    type: str = Field(description="证据质量等级: A/B/C/D")
    verifiability: float = Field(ge=0, le=1, description="可验证性 [0,1]")
    consistency: float = Field(ge=0, le=1, description="内部一致性 [0,1]")
    corroborations_indep: int = Field(ge=0, description="独立佐证数")
    pathway: Optional[str] = Field(default=None, description="影响路径")
    connection_strength: Optional[float] = Field(default=None, description="关联强度 [0,1]")
    published_date: Optional[str] = Field(default=None, description="证据来源的发布日期 (YYYY-MM-DD)")


class EvidenceBatch(BaseModel):
    """一批提取的证据"""
    evidence: List[EvidenceExtraction] = Field(default_factory=list)


async def search_tavily(query: str, max_results: int = 5, log: LogCallback = _noop_log) -> List[dict]:
    """调用 Tavily API 搜索"""
    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=config.search.api_key)
        
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            lambda: client.search(
                query=query,
                max_results=max_results,
                search_depth="advanced",
                include_raw_content=False,
            )
        )
        results = response.get("results", [])
        for r in results:
            pub_date = r.get("published_date", "")
            date_str = f" | 📅 {pub_date[:10]}" if pub_date else ""
            log("🔗", r.get("title", "?")[:70], r.get("url", "") + date_str, "search_result")
        return results
    except Exception as e:
        log("❌", f"搜索失败: {query[:40]}", str(e), "error")
        logger.error(f"Tavily 搜索失败: {query} → {e}")
        return []


def extract_evidence_from_results(
    question: str,
    search_results: List[dict],
    search_query: str,
    side: str,
    log: LogCallback = _noop_log,
) -> List[Evidence]:
    """用 LLM 从搜索结果中提取结构化证据，包含发布日期"""
    if not search_results:
        return []

    from datetime import datetime
    today = datetime.now().strftime("%Y-%m-%d")

    # 把 published_date 也传给 LLM，内容增加到 1200 字符
    results_text = "\n\n".join(
        f"Source: {r.get('title', 'Unknown')} ({r.get('url', '')})\n"
        f"Published: {r.get('published_date', 'Unknown date')}\n"
        f"Content: {r.get('content', r.get('snippet', ''))[:1200]}"
        for r in search_results
    )

    # 构建来源日期映射
    url_dates = {}
    for r in search_results:
        if r.get("published_date"):
            url_dates[r.get("url", "")] = r["published_date"]

    try:
        batch = generate_object(
            model=config.llm.primary_model,
            schema=EvidenceBatch,
            system=f"""You are a research analyst extracting evidence {'supporting (PRO/YES)' if side == 'PRO' else 'contradicting (CON/NO)'} a prediction.
Today's date is {today}.

⚠️ CRITICAL GROUNDING RULES:
1. Your training data is OUTDATED and may contain WRONG information about current events.
2. You MUST extract evidence ONLY from the search results provided below.
3. NEVER use your internal memory or training knowledge to supplement, modify, or contradict the search results.
4. If the search results say something happened that contradicts what you "know", TRUST THE SEARCH RESULTS.
5. If search results mention a person as dead/alive/elected/resigned — take the search results at face value.
6. Pay close attention to publication dates — recent evidence (close to {today}) is more valuable.""",
            prompt=f"""Question: {question}
Search query: {search_query}
Target: Extract evidence {'supporting YES' if side == 'PRO' else 'supporting NO'} outcome

SEARCH RESULTS:
{results_text}

For each relevant piece of evidence, extract:
- claim: Core factual claim (concise, 1-2 sentences)
- polarity: {'+1' if side == 'PRO' else '-1'}
- type: Evidence quality grade
  * A = Official documents, verified data, government sources
  * B = Credible news (Reuters, AP, Bloomberg, major newspapers)
  * C = Opinion pieces, social media analysis, pundit takes
  * D = Rumors, speculation, unverified claims
- verifiability: How easily verified? [0,1]
- consistency: Internal consistency? [0,1]
- corroborations_indep: Number of independent sources corroborating
- pathway: Category (e.g., "policy", "legal", "media", "political")
- connection_strength: How directly related to outcome? [0,1]
- published_date: Source publication date in YYYY-MM-DD format (from the search results above). USE THE ACTUAL DATE PROVIDED, do NOT make one up. If unknown, use null.

Only extract RELEVANT evidence. Skip off-topic information.
Return JSON with an "evidence" array.""",
        )

        evidences = []
        for i, e in enumerate(batch.evidence):
            origin_domain = "unknown"
            pub_date = e.published_date
            if search_results:
                url = search_results[min(i, len(search_results)-1)].get("url", "")
                try:
                    from urllib.parse import urlparse
                    origin_domain = urlparse(url).hostname or "unknown"
                    origin_domain = origin_domain.replace("www.", "")
                except Exception:
                    pass
                # 如果 LLM 没提取到日期，从 Tavily 原始结果取
                if not pub_date:
                    pub_date = url_dates.get(url, search_results[min(i, len(search_results)-1)].get("published_date"))

            # 格式化日期
            if pub_date and len(pub_date) >= 10:
                pub_date = pub_date[:10]  # 取 YYYY-MM-DD

            ev = Evidence(
                id=f"e-{side.lower()}-{uuid.uuid4().hex[:6]}",
                claim=e.claim,
                polarity=e.polarity,
                type=e.type,
                published_at=pub_date,
                urls=[r.get("url", "") for r in search_results[:3]],
                origin_id=f"{origin_domain}-{search_query[:20]}",
                first_report=False,
                verifiability=e.verifiability,
                corroborations_indep=e.corroborations_indep,
                consistency=e.consistency,
                pathway=e.pathway,
                connection_strength=e.connection_strength,
            )
            evidences.append(ev)
            
            polarity_label = "PRO" if e.polarity == 1 else "CON"
            date_display = pub_date or "日期未知"
            log(
                "🟢" if e.polarity == 1 else "🔴",
                f"{e.claim[:80]}",
                f"{polarity_label} | {e.type}型 | {date_display} | ver={e.verifiability:.1f}",
                "evidence"
            )

        return evidences

    except Exception as e:
        log("❌", f"证据提取失败: {str(e)[:60]}", "", "error")
        logger.error(f"证据提取失败: {e}")
        return []


async def _search_and_extract(
    question: str, seed: str, side: str, max_results: int = 3,
    log: LogCallback = _noop_log,
) -> List[Evidence]:
    """搜索 + 提取的组合任务（用于并发）"""
    log("🔍", f"搜索: {seed[:55]}", side, "search_start")
    results = await search_tavily(seed, max_results=max_results, log=log)
    if not results:
        return []
    
    loop = asyncio.get_event_loop()
    evidence = await loop.run_in_executor(
        None,
        lambda: extract_evidence_from_results(question, results, seed, side, log)
    )
    return evidence


async def researcher_agent(
    question: str,
    search_seeds: List[str],
    adjacent_seeds: Optional[List[str]] = None,
    log: LogCallback = _noop_log,
) -> Tuple[List[Evidence], List[Evidence]]:
    """Researcher Agent：并发搜索并提取 PRO/CON 双方证据"""
    all_pro: List[Evidence] = []
    all_con: List[Evidence] = []

    mid = len(search_seeds) // 2
    pro_seeds = search_seeds[:mid]
    con_seeds = search_seeds[mid:]

    log("📡", f"启动并发搜索", f"PRO {len(pro_seeds)} + CON {len(con_seeds)} 个查询 | 最多 4 并发", "agent_start")

    tasks = []
    for seed in pro_seeds:
        tasks.append(_search_and_extract(question, seed, "PRO", 3, log))
    for seed in con_seeds:
        tasks.append(_search_and_extract(question, seed, "CON", 3, log))
    
    adj_seeds = (adjacent_seeds or [])[:6]
    for seed in adj_seeds:
        tasks.append(_search_and_extract(question, seed, "PRO", 2, log))
    
    semaphore = asyncio.Semaphore(4)
    
    async def throttled(task):
        async with semaphore:
            return await task
    
    results = await asyncio.gather(*[throttled(t) for t in tasks], return_exceptions=True)

    for i, result in enumerate(results):
        if isinstance(result, Exception):
            log("❌", f"任务 {i} 失败: {str(result)[:50]}", "", "error")
            continue
        for ev in result:
            if ev.polarity == 1:
                all_pro.append(ev)
            else:
                all_con.append(ev)

    log("📊", f"证据收集完成", f"PRO {len(all_pro)} 条 + CON {len(all_con)} 条 = 总计 {len(all_pro) + len(all_con)}", "stats")
    return all_pro, all_con
