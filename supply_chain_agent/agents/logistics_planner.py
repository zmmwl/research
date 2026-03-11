"""
物流规划Agent

评估各种物流方案的时效和成本。
"""

import json
import re
from typing import Any, Dict, List

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from supply_chain_agent.agents.base import LLMEnabledAgent
from supply_chain_agent.models.schemas import LogisticsOption
from supply_chain_agent.models.state import SupplyChainState
from supply_chain_agent.tools.analytics import evaluate_logistics_risk
from supply_chain_agent.tools.external_api import get_logistics_api
from supply_chain_agent.utils.logger import log_agent_action


class LogisticsRecommendation(BaseModel):
    """物流推荐输出"""

    recommended_method: str = Field(..., description="推荐的物流方式 (sea/air/express)")
    reasoning: str = Field(..., description="推荐理由")
    considerations: List[str] = Field(default_factory=list, description="注意事项")


class LogisticsPlannerAgent(LLMEnabledAgent):
    """
    物流规划Agent [并行执行]

    职责：评估各种物流方案的时效和成本

    输入：
    - target_market
    - product_info.weight_kg
    - 预估订单数量 (从其他Agent推断)

    输出：
    - 写入 logistics_options (List[LogisticsOption])
    - 设置 logistics_planner_status = "completed"
    """

    def __init__(self, llm=None):
        super().__init__(name="logistics_planner", llm=llm)

    def _default_system_prompt(self) -> str:
        return """你是一位专业的国际物流规划师。

你的任务是根据货物特性和需求，推荐最合适的物流方案。

物流方式对比：
1. 海运 (sea): 成本最低，但时效最长(30-45天)
2. 空运 (air): 成本中等，时效适中(7-14天)
3. 快递 (express): 成本最高，时效最快(3-5天)

选择标准：
1. 紧急程度：库存紧张时优先空运或快递
2. 成本敏感：利润率低时优先海运
3. 货物价值：高价值货物考虑空运降低风险
4. 环保要求：海运碳足迹最低

输出格式要求：
- recommended_method: 推荐的物流方式
- reasoning: 推荐理由
- considerations: 需要注意的事项

请基于数据做出客观、合理的推荐。"""

    def run(self, state: SupplyChainState) -> Dict[str, Any]:
        """执行物流规划"""
        target_market = state["target_market"]
        product_info = state.get("product_info")

        log_agent_action(
            self.name, f"Planning logistics for {target_market} market"
        )

        if not product_info:
            return self.update_state(
                state,
                {
                    "error_message": "缺少产品信息，无法规划物流",
                    "logistics_planner_status": "failed",
                    "current_step": self.name,
                },
            )

        # 估算订单数量
        demand_forecast = state.get("demand_forecast")
        inventory_status = state.get("inventory_status")

        if demand_forecast and inventory_status:
            order_quantity = max(
                0,
                demand_forecast.predicted_quantity - inventory_status.available,
            )
        else:
            order_quantity = 500  # 默认估算

        # 计算总重量和体积
        total_weight = product_info.weight_kg * order_quantity
        total_volume = (product_info.volume_cbm or 0.001) * order_quantity

        # 获取物流方案
        logistics_api = get_logistics_api()
        options = logistics_api.get_logistics_options(
            target_market=target_market,
            weight_kg=total_weight,
            volume_cbm=total_volume,
        )

        # 评估每个方案的风险
        for option in options:
            risk = evaluate_logistics_risk(option)

        # 使用LLM进行推荐（可选）
        try:
            recommendation = self._get_llm_recommendation(
                options, order_quantity, inventory_status
            )
        except Exception:
            recommendation = self._rule_based_recommendation(options, inventory_status)

        log_agent_action(
            self.name,
            f"Logistics planning completed: {len(options)} options available",
        )

        return self.update_state(
            state,
            {
                "logistics_options": options,
                "logistics_planner_status": "completed",
                "current_step": self.name,
            },
        )

    def _get_llm_recommendation(
        self,
        options: List[LogisticsOption],
        order_quantity: int,
        inventory_status,
    ) -> LogisticsRecommendation:
        """调用LLM获取物流推荐"""
        context = self._build_recommendation_context(options, order_quantity, inventory_status)

        # 添加 JSON 格式指令
        json_instruction = """

请严格按照以下 JSON 格式输出，不要添加任何其他内容：
{
    "recommended_method": "sea/air/express",
    "reasoning": "推荐理由",
    "considerations": ["注意事项1", "注意事项2"]
}"""

        messages = [
            SystemMessage(content=self.system_prompt + json_instruction),
            HumanMessage(content=context),
        ]

        # 直接调用 LLM，不使用 with_structured_output（智谱 GLM 不完全支持）
        response = self.llm.invoke(messages)
        content = response.content

        # 清理可能的 markdown 代码块包装
        content = re.sub(r'^```(?:json)?\s*\n?', '', content.strip())
        content = re.sub(r'\n?```\s*$', '', content.strip())

        # 解析 JSON
        data = json.loads(content)
        return LogisticsRecommendation(**data)

    def _build_recommendation_context(
        self,
        options: List[LogisticsOption],
        order_quantity: int,
        inventory_status,
    ) -> str:
        """构建推荐上下文"""
        options_info = []
        for opt in options:
            risk = evaluate_logistics_risk(opt)
            options_info.append(
                f"""
{opt.method.upper()} - {opt.provider}
- 运输时间: {opt.transit_time_days} 天
- 总运费: ${opt.total_cost:.2f}
- 每公斤: ${opt.cost_per_kg:.2f}
- 可靠性: {opt.reliability:.0%}
- 碳足迹: {opt.carbon_footprint_kg:.1f} kg CO2
- 风险等级: {risk}
"""
            )

        urgency = "normal"
        if inventory_status:
            if inventory_status.stock_status == "out_of_stock":
                urgency = "urgent"
            elif inventory_status.stock_status == "low":
                urgency = "high"

        context = f"""## 货物信息
- 订单数量: {order_quantity} 件
- 紧急程度: {urgency}

## 物流方案
{''.join(options_info)}

请根据货物信息和紧急程度，推荐最合适的物流方式。"""

        return context

    def _rule_based_recommendation(
        self,
        options: List[LogisticsOption],
        inventory_status,
    ) -> LogisticsRecommendation:
        """基于规则的物流推荐"""
        if not options:
            return LogisticsRecommendation(
                recommended_method="air",
                reasoning="无可用方案，默认推荐空运",
                considerations=[],
            )

        # 根据库存状态选择
        if inventory_status:
            if inventory_status.stock_status == "out_of_stock":
                # 紧急：选择最快的
                best = min(options, key=lambda x: x.transit_time_days)
                return LogisticsRecommendation(
                    recommended_method=best.method,
                    reasoning=f"库存已耗尽，选择最快方案({best.transit_time_days}天)",
                    considerations=["运费较高，但能避免断货损失"],
                )
            elif inventory_status.stock_status == "low":
                # 中等紧急：空运
                air_options = [o for o in options if o.method == "air"]
                if air_options:
                    return LogisticsRecommendation(
                        recommended_method="air",
                        reasoning="库存偏低，空运平衡时效和成本",
                        considerations=["可考虑部分海运+部分空运"],
                    )

        # 库存充足：选择最便宜的
        best = min(options, key=lambda x: x.total_cost)
        return LogisticsRecommendation(
            recommended_method=best.method,
            reasoning=f"库存充足，选择最经济的方案(${best.total_cost:.2f})",
            considerations=[],
        )
