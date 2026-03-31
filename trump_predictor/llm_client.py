"""
ZenMux LLM 客户端封装
统一封装 OpenAI SDK 调用 ZenMux 的逻辑，供所有 Agent 使用
"""
from __future__ import annotations

import json
from openai import OpenAI
from pydantic import BaseModel
from typing import Type, TypeVar
from loguru import logger

from .config import config

T = TypeVar("T", bound=BaseModel)

# 全局客户端单例
_client: OpenAI | None = None


def get_client() -> OpenAI:
    """获取 ZenMux OpenAI 客户端单例"""
    global _client
    if _client is None:
        _client = OpenAI(
            base_url=config.llm.base_url,
            api_key=config.llm.api_key,
        )
    return _client


def generate_text(
    prompt: str,
    system: str = "",
    model: str | None = None,
) -> str:
    """
    调用 LLM 生成文本
    
    Args:
        prompt: 用户 prompt
        system: 系统 prompt
        model: 模型名称（默认使用 config 中的 primary_model）
    """
    client = get_client()
    model = model or config.llm.primary_model

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    logger.debug(f"LLM 调用: model={model}, prompt 长度={len(prompt)}")

    completion = client.chat.completions.create(
        model=model,
        messages=messages,
    )
    
    text = completion.choices[0].message.content or ""
    logger.debug(f"LLM 响应: 长度={len(text)}")
    return text


def generate_object(
    prompt: str,
    schema: Type[T],
    system: str = "",
    model: str | None = None,
) -> T:
    """
    调用 LLM 生成结构化 JSON 对象
    
    使用 response_format=json_object 让 LLM 输出 JSON，
    然后用 Pydantic 解析验证。
    
    Args:
        prompt: 用户 prompt（需要在 prompt 中说明 JSON 格式要求）
        schema: Pydantic 模型类
        system: 系统 prompt
        model: 模型名称
    """
    client = get_client()
    model = model or config.llm.primary_model

    # 在 prompt 末尾附加 JSON schema 说明
    schema_json = json.dumps(schema.model_json_schema(), indent=2, ensure_ascii=False)
    full_prompt = f"""{prompt}

请严格按照以下 JSON Schema 输出，不要输出任何其他内容：
```json
{schema_json}
```

只输出合法 JSON，不要包含 markdown 代码块标记。"""

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": full_prompt})

    logger.debug(f"LLM 结构化调用: model={model}, schema={schema.__name__}")

    try:
        completion = client.chat.completions.create(
            model=model,
            messages=messages,
            response_format={"type": "json_object"},
        )
        
        raw = completion.choices[0].message.content or "{}"
        logger.debug(f"LLM JSON 响应: {raw[:200]}...")
        
        return schema.model_validate_json(raw)
    except Exception as e:
        # 降级：不使用 response_format，手动提取 JSON
        logger.warning(f"结构化输出失败，尝试降级: {e}")
        
        completion = client.chat.completions.create(
            model=model,
            messages=messages,
        )
        
        raw = completion.choices[0].message.content or "{}"
        
        # 尝试从 markdown 代码块中提取 JSON
        if "```json" in raw:
            raw = raw.split("```json")[1].split("```")[0].strip()
        elif "```" in raw:
            raw = raw.split("```")[1].split("```")[0].strip()
        
        return schema.model_validate_json(raw)
