"""
Trump Predictor 全局配置
"""
from __future__ import annotations

import os
from pathlib import Path
from dataclasses import dataclass, field
from dotenv import load_dotenv

# 加载 .env
load_dotenv()


@dataclass
class LLMConfig:
    """ZenMux LLM 配置（兼容 OpenAI SDK）"""
    api_key: str = os.getenv("ZENMUX_API_KEY", "")
    base_url: str = os.getenv("ZENMUX_BASE_URL", "https://zenmux.ai/api/v1")
    
    # 主分析模型（格式：provider/model-name）
    primary_model: str = os.getenv("PRIMARY_MODEL", "openai/gpt-4o")
    # 轻量模型（用于辅助任务如相关性过滤）
    small_model: str = os.getenv("SMALL_MODEL", "openai/gpt-4o-mini")
    # 投票确认模型列表
    vote_models: list[str] = field(default_factory=lambda: 
        os.getenv("VOTE_MODELS", "anthropic/claude-sonnet-4-20250514,openai/gpt-4o,deepseek/deepseek-r1").split(",")
    )


@dataclass
class SearchConfig:
    """Tavily 搜索配置"""
    api_key: str = os.getenv("TAVILY_API_KEY", "")
    max_search_depth: int = int(os.getenv("MAX_SEARCH_DEPTH", "2"))


@dataclass
class AnalysisConfig:
    """分析参数配置"""
    min_edge_threshold: float = float(os.getenv("MIN_EDGE_THRESHOLD", "0.10"))
    min_volume: int = int(os.getenv("MIN_VOLUME", "5000"))
    vote_consensus_ratio: float = float(os.getenv("VOTE_CONSENSUS_RATIO", "0.667"))


@dataclass
class Config:
    """全局配置"""
    llm: LLMConfig = field(default_factory=LLMConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    
    # 项目路径
    project_root: Path = Path(__file__).parent.parent
    reports_dir: Path = field(default_factory=lambda: Path(__file__).parent.parent / "reports")
    
    def __post_init__(self):
        self.reports_dir.mkdir(exist_ok=True)


# 全局配置单例
config = Config()
