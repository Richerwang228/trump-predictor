"""
Trump Predictor 数据模型定义
"""
from pydantic import BaseModel, Field
from typing import List,  Optional,  Literal
from datetime import datetime


class TrumpMarket(BaseModel):
    """Polymarket 上的 Trump 相关市场"""
    market_id: str = Field(description="Polymarket condition_id")
    question: str = Field(description="市场问题")
    slug: str = Field(description="URL slug")
    
    # 价格与交易数据
    yes_price: float = Field(description="YES 代币当前价格 (0-1)")
    no_price: float = Field(description="NO 代币当前价格 (0-1)")
    volume: float = Field(description="总交易量 (USDC)")
    liquidity: float = Field(default=0, description="当前流动性")
    
    # 时间
    end_date: Optional[datetime] = Field(default=None, description="市场到期时间")
    created_at: Optional[datetime] = Field(default=None, description="创建时间")
    
    # 元数据
    category: str = Field(default="politics", description="市场分类")
    tokens: List[dict] = Field(default_factory=list, description="代币信息")


class Evidence(BaseModel):
    """搜索到的证据"""
    content: str = Field(description="证据内容摘要")
    source: str = Field(description="来源 URL 或名称")
    quality: Literal["A", "B", "C", "D"] = Field(description="质量等级")
    direction: Literal["PRO", "CON"] = Field(description="支持正方还是反方")
    relevance: float = Field(ge=0, le=1, description="相关性评分")
    recency: str = Field(default="unknown", description="信息时效性")


class ResearchResult(BaseModel):
    """单个市场的研究结果"""
    market: TrumpMarket
    
    # AI 分析结果
    ai_probability: float = Field(ge=0, le=1, description="AI 估算的真实概率")
    market_probability: float = Field(ge=0, le=1, description="市场当前概率")
    edge: float = Field(description="edge = ai_probability - market_probability")
    
    # 证据
    pro_evidence: List[Evidence] = Field(default_factory=list, description="支持 YES 的证据")
    con_evidence: List[Evidence] = Field(default_factory=list, description="支持 NO 的证据")
    
    # 分析详情
    key_factors: List[str] = Field(default_factory=list, description="关键影响因素")
    risk_factors: List[str] = Field(default_factory=list, description="风险因素")
    confidence: Literal["HIGH", "MEDIUM", "LOW"] = Field(description="置信度")
    reasoning: str = Field(description="分析推理过程")
    
    # 建议
    recommendation: Literal["BUY_YES", "BUY_NO", "SKIP"] = Field(description="交易建议")


class VoteResult(BaseModel):
    """多 LLM 投票结果"""
    model_name: str = Field(description="模型名称")
    ai_probability: float = Field(ge=0, le=1, description="该模型估算的概率")
    recommendation: Literal["BUY_YES", "BUY_NO", "SKIP"]
    reasoning: str = Field(description="该模型的理由")


class FinalReport(BaseModel):
    """最终分析报告"""
    market: TrumpMarket
    research: ResearchResult
    votes: List[VoteResult] = Field(default_factory=list, description="各模型投票")
    
    # 共识结果
    consensus_reached: bool = Field(description="是否达成 2/3 共识")
    consensus_probability: Optional[float] = Field(default=None, description="共识概率")
    consensus_recommendation: Literal["BUY_YES", "BUY_NO", "SKIP"] = Field(description="最终建议")
    
    # 元数据
    analysis_time: datetime = Field(default_factory=datetime.now)
    report_version: str = Field(default="1.0")
