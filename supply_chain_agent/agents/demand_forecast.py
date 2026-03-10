"""
需求预测Agent

基于历史销售数据、市场趋势、季节性因素预测未来需求。
"""

from datetime import date, timedelta
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from supply_chain_agent.agents.base import LLMEnabledAgent
from supply_chain_agent.models.schemas import DemandForecast, HistoricalSales, MarketTrend
from supply_chain_agent.models.state import SupplyChainState
from supply_chain_agent.tools.analytics import (
    analyze_sales_trend,
    calculate_seasonal_factor,
)
from supply_chain_agent.tools.database import get_database
from supply_chain_agent.utils.logger import log_agent_action


class DemandForecastOutput(BaseModel):
    """需求预测LLM输出格式"""

    predicted_quantity: int = Field(..., description="预测数量")
    confidence_level: float = Field(..., ge=0, le=1, description="置信度")
    reasoning: str = Field(..., description="预测推理")
    key_factors: List[str] = Field(default_factory=list, description="影响因素")


class DemandForecastAgent(LLMEnabledAgent):
    """
    需求预测Agent

    职责：基于历史销售数据、市场趋势、季节性因素预测未来需求

    输入：
    - product_sku, target_market, planning_horizon_days
    - 历史销售数据 (从tools获取)

    输出：
    - 写入 demand_forecast (DemandForecast对象)
    - 设置 demand_forecast_status = "completed"
    """

    def __init__(self, llm=None):
        super().__init__(
            name="demand_forecast",
            llm=llm,
        )

    def _default_system_prompt(self) -> str:
        return """你是一位专业的供应链需求预测分析师。

你的任务是根据历史销售数据和市场趋势，预测未来一段时间的产品需求。

分析时请考虑以下因素：
1. 历史销售趋势（上升/下降/稳定）
2. 季节性因素（节假日、促销季等）
3. 市场整体趋势
4. 产品生命周期阶段

输出格式要求：
- predicted_quantity: 整数，预测的需求总量
- confidence_level: 0-1之间的浮点数，表示预测置信度
- reasoning: 简洁的预测理由说明
- key_factors: 影响预测的关键因素列表

请基于数据做出客观、合理的预测。"""

    def run(self, state: SupplyChainState) -> Dict[str, Any]:
        """执行需求预测"""
        sku = state["product_sku"]
        target_market = state["target_market"]
        horizon_days = state["planning_horizon_days"]

        log_agent_action(self.name, f"Predicting demand for {sku} in {target_market}")

        # 1. 获取产品信息
        db = get_database()
        product_info = db.get_product_info(sku)

        if not product_info:
            return self.update_state(
                state,
                {
                    "error_message": f"产品 {sku} 不存在",
                    "demand_forecast_status": "failed",
                },
            )

        # 2. 获取历史销售数据
        sales_history = db.get_sales_history(sku, days=90, region=target_market)

        # 3. 获取市场趋势
        market_trend = db.get_market_trend(product_info.category)

        # 4. 分析销售趋势
        trend_direction, growth_rate, avg_daily = analyze_sales_trend(sales_history)

        # 5. 计算季节性因子
        current_month = date.today().month
        seasonal_factor = calculate_seasonal_factor(sales_history, current_month)

        # 6. 构建上下文
        context = self._build_context(
            product_info=product_info,
            sales_history=sales_history,
            market_trend=market_trend,
            trend_direction=trend_direction,
            growth_rate=growth_rate,
            avg_daily=avg_daily,
            seasonal_factor=seasonal_factor,
            horizon_days=horizon_days,
            target_market=target_market,
        )

        # 7. 调用LLM进行预测
        prediction = self._get_llm_prediction(context)

        # 8. 构建预测结果
        forecast_period = (
            date.today(),
            date.today() + timedelta(days=horizon_days),
        )

        forecast = DemandForecast(
            product_sku=sku,
            forecast_period=forecast_period,
            predicted_quantity=prediction.predicted_quantity,
            confidence_level=prediction.confidence_level,
            reasoning=prediction.reasoning,
            key_factors=prediction.key_factors,
        )

        log_agent_action(
            self.name,
            f"Forecast completed: {forecast.predicted_quantity} units "
            f"(confidence: {forecast.confidence_level:.0%})",
        )

        return self.update_state(
            state,
            {
                "product_info": product_info,
                "demand_forecast": forecast,
                "demand_forecast_status": "completed",
                "current_step": self.name,
            },
        )

    def _build_context(
        self,
        product_info,
        sales_history: List[HistoricalSales],
        market_trend: MarketTrend,
        trend_direction: str,
        growth_rate: float,
        avg_daily: float,
        seasonal_factor: float,
        horizon_days: int,
        target_market: str,
    ) -> str:
        """构建LLM上下文"""
        # 计算历史统计
        total_sales = sum(s.quantity for s in sales_history)
        avg_weekly = total_sales / (len(sales_history) / 7) if sales_history else 0

        # 最近30天数据
        recent_30_days = sales_history[-30:] if len(sales_history) >= 30 else sales_history
        recent_total = sum(s.quantity for s in recent_30_days)
        recent_daily = recent_total / len(recent_30_days) if recent_30_days else 0

        context = f"""## 产品信息
- SKU: {product_info.sku}
- 名称: {product_info.name}
- 类别: {product_info.category}
- 单位成本: ${product_info.unit_cost:.2f}

## 销售历史分析 (最近90天)
- 总销量: {total_sales} 件
- 日均销量: {avg_daily:.1f} 件
- 周均销量: {avg_weekly:.1f} 件
- 趋势方向: {trend_direction}
- 增长率: {growth_rate:.1f}%

## 最近30天
- 总销量: {recent_total} 件
- 日均销量: {recent_daily:.1f} 件

## 市场趋势
- 类别趋势: {market_trend.trend_direction}
- 市场增长率: {market_trend.growth_rate:.1f}%
- 季节性因子: {seasonal_factor:.2f} (>1表示旺季)
- 竞争动态: {market_trend.competitor_activity or '无特殊动态'}

## 预测参数
- 目标市场: {target_market}
- 预测周期: {horizon_days} 天
- 当前月份: {date.today().month}月

请基于以上数据，预测未来 {horizon_days} 天的需求量。"""

        return context

    def _get_llm_prediction(self, context: str) -> DemandForecastOutput:
        """调用LLM获取预测"""
        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=context),
        ]

        # 使用structured output
        structured_llm = self.llm.with_structured_output(DemandForecastOutput)
        result = structured_llm.invoke(messages)

        return result

    def _fallback_prediction(
        self,
        avg_daily: float,
        horizon_days: int,
        seasonal_factor: float,
        growth_rate: float,
    ) -> DemandForecastOutput:
        """LLM不可用时的回退预测逻辑"""
        # 基于日均销量和调整因子计算
        adjusted_daily = avg_daily * seasonal_factor * (1 + growth_rate / 100)
        predicted = int(adjusted_daily * horizon_days)

        return DemandForecastOutput(
            predicted_quantity=predicted,
            confidence_level=0.6,  # 回退预测置信度较低
            reasoning="基于历史数据的线性预测（LLM不可用）",
            key_factors=[
                "历史日均销量",
                f"季节性因子: {seasonal_factor:.2f}",
                f"增长率: {growth_rate:.1f}%",
            ],
        )
