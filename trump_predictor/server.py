"""
Trump Predictor Web Server
FastAPI 后端 + SSE 实时进度推送 + 实时富渲染日志
"""
from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger

app = FastAPI(title="Trump Predictor", version="1.0")

# 存储分析任务状态
analysis_tasks: dict = {}


@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = Path(__file__).parent / "static" / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health():
    return {"status": "ok", "timestamp": datetime.now().isoformat()}


@app.post("/api/parse-url")
async def parse_polymarket_url(request: Request):
    """解析 Polymarket URL，返回子市场列表"""
    body = await request.json()
    url = body.get("url", "").strip()
    
    if not url:
        return JSONResponse({"error": "请输入 URL"}, status_code=400)
    
    # 从 URL 提取 slug
    import re
    slug_match = re.search(r'polymarket\.com/event/([^/?#]+)', url)
    if not slug_match:
        # 也支持直接输入 slug
        slug_match = re.search(r'polymarket\.com/.*?/([^/?#]+)', url)
    
    if not slug_match:
        # 可能直接粘贴的是 slug
        slug = url.replace("https://", "").replace("http://", "").replace("polymarket.com/event/", "").strip("/")
        if not slug:
            return JSONResponse({"error": "无法解析 Polymarket URL"}, status_code=400)
    else:
        slug = slug_match.group(1)
    
    try:
        import httpx
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.get(f"https://gamma-api.polymarket.com/events?slug={slug}")
            resp.raise_for_status()
            events = resp.json()
        
        if not events:
            return JSONResponse({"error": f"未找到事件: {slug}"}, status_code=404)
        
        event = events[0]
        markets = []
        for m in event.get("markets", []):
            # 解析 YES 价格
            try:
                prices = json.loads(m.get("outcomePrices", "[]"))
                yes_price = float(prices[0]) if prices else None
            except Exception:
                yes_price = None
            
            markets.append({
                "id": m.get("id"),
                "question": m.get("question", ""),
                "groupItemTitle": m.get("groupItemTitle", ""),
                "yesPrice": yes_price,
                "volume": m.get("volumeNum", 0),
                "closed": m.get("closed", False),
                "resolved": m.get("umaResolutionStatus") == "resolved",
                "endDate": m.get("endDate"),
            })
        
        # 按 volume 降序排列，未关闭的在前
        markets.sort(key=lambda x: (x["closed"], -(x["volume"] or 0)))
        
        return {
            "event": {
                "title": event.get("title", ""),
                "description": event.get("description", "")[:500],
                "endDate": event.get("endDate"),
                "image": event.get("image"),
                "totalVolume": event.get("volume"),
                "marketCount": len(markets),
            },
            "markets": markets,
        }
    except httpx.HTTPError as e:
        return JSONResponse({"error": f"API 请求失败: {str(e)}"}, status_code=502)
    except Exception as e:
        return JSONResponse({"error": f"解析失败: {str(e)}"}, status_code=500)


@app.post("/api/analyze")
async def start_analysis(request: Request):
    body = await request.json()
    question = body.get("question", "").strip()
    market_prob = body.get("market_prob")
    
    if not question:
        return JSONResponse({"error": "请输入问题"}, status_code=400)
    
    task_id = uuid.uuid4().hex[:8]
    analysis_tasks[task_id] = {
        "status": "pending",
        "question": question,
        "market_prob": float(market_prob) if market_prob else None,
        "events": [],
        "result": None,
        "error": None,
    }
    
    asyncio.create_task(_run_analysis_task(task_id, question, market_prob))
    return {"task_id": task_id}


@app.get("/api/analyze/{task_id}/stream")
async def stream_progress(task_id: str):
    if task_id not in analysis_tasks:
        return JSONResponse({"error": "任务不存在"}, status_code=404)
    
    async def event_generator():
        last_event_count = 0
        while True:
            task = analysis_tasks.get(task_id, {})
            
            events = task.get("events", [])
            if len(events) > last_event_count:
                for event in events[last_event_count:]:
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                last_event_count = len(events)
            
            if task.get("status") == "done":
                result = task.get("result", {})
                yield f"data: {json.dumps({'type': 'complete', 'result': result}, ensure_ascii=False)}\n\n"
                break
            elif task.get("status") == "error":
                yield f"data: {json.dumps({'type': 'error', 'error': task.get('error', '未知错误')}, ensure_ascii=False)}\n\n"
                break
            
            await asyncio.sleep(0.3)
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


async def _run_analysis_task(task_id: str, question: str, market_prob=None):
    task = analysis_tasks[task_id]
    task["status"] = "running"
    
    try:
        from .agents.orchestrator import run_analysis

        def step_callback(step_name: str, status: str, detail: str = ""):
            task["events"].append({
                "type": "step", "step": step_name,
                "status": status, "detail": detail,
                "timestamp": datetime.now().isoformat(),
            })

        def log_callback(icon: str, title: str, detail: str = "", card_type: str = ""):
            task["events"].append({
                "type": "log", "icon": icon,
                "title": title, "detail": detail,
                "cardType": card_type,
                "timestamp": datetime.now().isoformat(),
            })

        card = await run_analysis(
            question=question,
            market_prob=float(market_prob) if market_prob else None,
            p0=0.5,
            on_step=step_callback,
            on_log=log_callback,
        )
        
        task["result"] = {
            "question": card.question,
            "p_neutral": card.p_neutral,
            "p_aware": card.p_aware,
            "p0": card.p0,
            "drivers": card.drivers,
            "report": card.markdown_report,
            "evidence_count": len(card.evidence_influence),
            "cluster_count": len(card.clusters),
        }
        task["status"] = "done"
        
    except Exception as e:
        logger.error(f"分析失败: {e}")
        import traceback
        traceback.print_exc()
        task["status"] = "error"
        task["error"] = str(e)
        task["events"].append({"type": "step", "step": "error", "status": "error", "detail": str(e)})


# ========== Demo 模式 ==========

@app.post("/api/demo")
async def demo_analysis(request: Request):
    body = await request.json()
    question = body.get("question", "Demo?")
    task_id = uuid.uuid4().hex[:8]
    analysis_tasks[task_id] = {
        "status": "pending", "question": question,
        "events": [], "result": None, "error": None,
    }
    asyncio.create_task(_run_demo_task(task_id, question))
    return {"task_id": task_id}


async def _run_demo_task(task_id: str, question: str):
    task = analysis_tasks[task_id]
    task["status"] = "running"
    steps = [("planner", 1.5), ("researcher", 3.0), ("critic", 1.5), ("analyst", 2.0), ("reporter", 2.0)]
    for name, delay in steps:
        task["events"].append({"type": "step", "step": name, "status": "running", "detail": "..."})
        await asyncio.sleep(delay)
        task["events"].append({"type": "step", "step": name, "status": "done", "detail": "done"})
    task["result"] = {"question": question, "p_neutral": 0.72, "p_aware": 0.68, "p0": 0.5,
        "drivers": ["Demo"], "report": "Demo", "evidence_count": 0, "cluster_count": 0}
    task["status"] = "done"
