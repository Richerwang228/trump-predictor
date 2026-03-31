"""
贝叶斯预测系统的类型定义
直接移植自 Polyseer: src/lib/forecasting/types.ts
"""
from pydantic import BaseModel, Field
from typing import List,  Optional,  Literal


# 证据质量等级
EvidenceType = Literal["A", "B", "C", "D"]
# 证据方向：+1 = 支持 YES, -1 = 支持 NO
Polarity = Literal[1, -1]


class SearchResult(BaseModel):
    """搜索结果"""
    title: str
    url: str
    snippet: Optional[str] = None
    published_at: Optional[str] = None


class Evidence(BaseModel):
    """一条证据"""
    id: str
    claim: str                                    # 证据内容摘要
    polarity: Polarity                            # +1=支持YES, -1=支持NO
    type: EvidenceType                            # 质量等级 A/B/C/D
    published_at: Optional[str] = None               # 发布日期 ISO 格式
    urls: List[str] = Field(default_factory=list) # 来源 URL
    origin_id: str                                # 来源标识（用于聚类）
    first_report: bool = False                    # 是否首次报道
    verifiability: float = 0.5                    # 可验证性 [0,1]
    corroborations_indep: int = 0                 # 独立佐证数
    consistency: float = 0.5                      # 内部一致性 [0,1]
    log_lr_hint: Optional[float] = None              # 手动覆盖的 LLR
    # 可选：路径/催化剂推理
    pathway: Optional[str] = None                    # 影响路径
    connection_strength: Optional[float] = None      # 关联强度 [0,1]


class ClusterMeta(BaseModel):
    """证据聚类元数据"""
    cluster_id: str
    size: int         # 聚类中证据数量
    rho: float        # 聚类内相关系数
    m_eff: float      # 有效独立样本数
    mean_llr: float   # 平均 LLR


class InfluenceItem(BaseModel):
    """单条证据的影响力"""
    evidence_id: str
    log_lr: float
    delta_pp: float   # 概率变化绝对值（百分点）


class ForecastCard(BaseModel):
    """完整预测卡片"""
    question: str
    p0: float                                              # 先验基础概率
    p_neutral: float                                       # 纯证据更新后的概率
    p_aware: Optional[float] = None                           # 融合市场信息后的概率
    alpha: float                                           # 市场融合权重
    drivers: List[str] = Field(default_factory=list)       # 关键驱动因素
    evidence_influence: List[InfluenceItem] = Field(default_factory=list)
    clusters: List[ClusterMeta] = Field(default_factory=list)
    audit: dict = Field(default_factory=dict)
    provenance: List[str] = Field(default_factory=list)    # 数据来源追溯
    markdown_report: str = ""                              # Markdown 格式报告
