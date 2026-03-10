"""
Pydantic数据模型定义

本模块定义了供应链优化系统中使用的所有数据结构。
"""

from datetime import date
from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class ProductInfo(BaseModel):
    """产品信息"""

    sku: str = Field(..., description="产品SKU编码")
    name: str = Field(..., description="产品名称")
    category: str = Field(..., description="产品类别")
    unit_cost: float = Field(..., ge=0, description="单位成本(USD)")
    weight_kg: float = Field(..., ge=0, description="重量(公斤)")
    volume_cbm: Optional[float] = Field(None, ge=0, description="体积(立方米)")
    hs_code: Optional[str] = Field(None, description="海关编码")


class HistoricalSales(BaseModel):
    """历史销售数据"""

    date: date
    quantity: int
    revenue: float
    region: str


class MarketTrend(BaseModel):
    """市场趋势数据"""

    category: str
    trend_direction: Literal["rising", "stable", "declining"]
    growth_rate: float  # 百分比
    seasonal_factor: float  # 季节性系数
    competitor_activity: Optional[str] = None


class DemandForecast(BaseModel):
    """需求预测结果"""

    product_sku: str = Field(..., description="产品SKU")
    forecast_period: tuple[date, date] = Field(..., description="预测周期(start, end)")
    predicted_quantity: int = Field(..., ge=0, description="预测数量")
    confidence_level: float = Field(
        ..., ge=0, le=1, description="置信度(0-1)"
    )
    reasoning: str = Field(..., description="预测推理说明")
    key_factors: List[str] = Field(default_factory=list, description="影响因素")
    daily_breakdown: Optional[List[int]] = Field(
        None, description="按日分解的预测数量"
    )


class WarehouseStock(BaseModel):
    """仓库库存"""

    warehouse_id: str
    warehouse_name: str
    location: str  # CN, US, EU
    current_stock: int
    in_transit: int
    reserved: int


class InventoryStatus(BaseModel):
    """库存状态"""

    product_sku: str = Field(..., description="产品SKU")
    current_stock: int = Field(..., ge=0, description="当前总库存")
    in_transit: int = Field(default=0, ge=0, description="在途库存")
    reserved: int = Field(default=0, ge=0, description="预留库存")
    available: int = Field(..., ge=0, description="可用库存")
    reorder_point: int = Field(..., ge=0, description="补货点")
    stock_status: Literal["sufficient", "low", "out_of_stock"] = Field(
        ..., description="库存状态"
    )
    recommendation: str = Field(..., description="建议")
    warehouse_breakdown: Optional[List[WarehouseStock]] = Field(
        None, description="各仓库库存明细"
    )
    days_of_stock: Optional[float] = Field(None, description="库存可售天数")


class SupplierQuote(BaseModel):
    """供应商报价"""

    supplier_id: str = Field(..., description="供应商ID")
    supplier_name: str = Field(..., description="供应商名称")
    moq: int = Field(..., ge=1, description="最小起订量")
    unit_price: float = Field(..., ge=0, description="单价(USD)")
    lead_time_days: int = Field(..., ge=1, description="交货周期(天)")
    payment_terms: str = Field(..., description="付款条件")
    quality_score: float = Field(
        ..., ge=0, le=100, description="质量评分(0-100)"
    )
    reliability_score: float = Field(
        ..., ge=0, le=100, description="可靠性评分(0-100)"
    )
    total_score: float = Field(..., ge=0, le=100, description="综合评分(0-100)")
    location: Optional[str] = Field(None, description="供应商所在地")
    certification: Optional[List[str]] = Field(None, description="认证信息")


class LogisticsOption(BaseModel):
    """物流方案"""

    provider: str = Field(..., description="物流服务商")
    method: Literal["sea", "air", "express"] = Field(..., description="运输方式")
    transit_time_days: int = Field(..., ge=1, description="运输时间(天)")
    cost_per_kg: float = Field(..., ge=0, description="每公斤运费(USD)")
    total_cost: float = Field(..., ge=0, description="总运费(USD)")
    reliability: float = Field(..., ge=0, le=1, description="可靠性(0-1)")
    carbon_footprint_kg: float = Field(..., ge=0, description="碳足迹(公斤CO2)")
    insurance_cost: Optional[float] = Field(None, description="保险费用")
    customs_clearance_days: Optional[int] = Field(None, description="清关时间(天)")


class OrderDecision(BaseModel):
    """订单决策"""

    action: Literal["proceed", "hold", "split"] = Field(..., description="行动类型")
    supplier_id: str = Field(..., description="选定的供应商ID")
    supplier_name: Optional[str] = Field(None, description="供应商名称")
    order_quantity: int = Field(..., ge=0, description="订购数量")
    logistics_method: str = Field(..., description="物流方式")
    logistics_provider: Optional[str] = Field(None, description="物流服务商")
    estimated_arrival: date = Field(..., description="预计到达日期")
    total_cost: float = Field(..., ge=0, description="总成本(USD)")
    expected_margin: float = Field(..., ge=0, le=1, description="预期毛利")
    risk_level: Literal["low", "medium", "high"] = Field(..., description="风险等级")
    justification: str = Field(..., description="决策理由")
    alternative_options: Optional[List[str]] = Field(None, description="备选方案")


class ExecutionResult(BaseModel):
    """执行结果"""

    order_id: str = Field(..., description="订单ID")
    status: Literal["created", "pending_approval", "failed"] = Field(
        ..., description="订单状态"
    )
    supplier_po: Optional[str] = Field(None, description="供应商采购订单号")
    tracking_number: Optional[str] = Field(None, description="物流追踪号")
    next_steps: List[str] = Field(default_factory=list, description="后续步骤")
    estimated_delivery: Optional[date] = Field(None, description="预计交付日期")
    notes: Optional[str] = Field(None, description="备注")


class HumanFeedback(BaseModel):
    """人工反馈"""

    action: Literal["approve", "reject", "modify"]
    comments: Optional[str] = None
    modified_quantity: Optional[int] = None
    modified_supplier: Optional[str] = None
    modified_logistics: Optional[str] = None
