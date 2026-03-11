"""
供应商评估Agent

获取多家供应商报价并进行综合评估。
"""

import json
import re
from typing import Any, Dict, List

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from supply_chain_agent.agents.base import LLMEnabledAgent
from supply_chain_agent.models.schemas import SupplierQuote
from supply_chain_agent.models.state import SupplyChainState
from supply_chain_agent.tools.analytics import calculate_reorder_quantity, evaluate_supplier_risk
from supply_chain_agent.tools.external_api import get_supplier_api
from supply_chain_agent.utils.logger import log_agent_action


class SupplierEvaluationOutput(BaseModel):
    """供应商评估LLM输出"""

    recommended_supplier_id: str = Field(..., description="推荐的供应商ID")
    reasoning: str = Field(..., description="推荐理由")
    risk_notes: List[str] = Field(default_factory=list, description="风险提示")


class SupplierEvalAgent(LLMEnabledAgent):
    """
    供应商评估Agent [并行执行]

    职责：获取多家供应商报价并进行综合评估

    输入：
    - product_sku
    - demand_forecast.predicted_quantity (依赖需求预测)
    - inventory_status (判断需要补货的数量)

    输出：
    - 写入 supplier_quotes (List[SupplierQuote])
    - 设置 supplier_eval_status = "completed"
    """

    def __init__(self, llm=None):
        super().__init__(name="supplier_eval", llm=llm)

    def _default_system_prompt(self) -> str:
        return """你是一位专业的供应链采购专家。

你的任务是根据供应商报价和历史表现，推荐最合适的供应商。

评估标准（按重要性排序）：
1. 综合评分 (quality_score * 0.3 + reliability_score * 0.3 + price_score * 0.4)
2. 交货周期 vs 需求紧急程度
3. 最小起订量 (MOQ) 是否满足
4. 供应商认证和历史表现

输出格式要求：
- recommended_supplier_id: 推荐的供应商ID
- reasoning: 推荐理由（简洁明了）
- risk_notes: 任何需要注意的风险点

请基于数据做出客观、合理的推荐。"""

    def run(self, state: SupplyChainState) -> Dict[str, Any]:
        """执行供应商评估"""
        sku = state["product_sku"]
        demand_forecast = state.get("demand_forecast")
        inventory_status = state.get("inventory_status")

        log_agent_action(self.name, f"Evaluating suppliers for {sku}")

        # 计算需要补货的数量
        if demand_forecast and inventory_status:
            reorder_quantity = calculate_reorder_quantity(
                predicted_demand=demand_forecast.predicted_quantity,
                current_available=inventory_status.available,
                in_transit=inventory_status.in_transit,
                safety_stock_days=14,
                lead_time_days=21,
            )
        else:
            reorder_quantity = 500  # 默认数量

        # 获取供应商报价
        supplier_api = get_supplier_api()
        quotes = supplier_api.get_supplier_quotes(sku, reorder_quantity)

        if not quotes:
            return self.update_state(
                state,
                {
                    "error_message": f"产品 {sku} 没有可用的供应商",
                    "supplier_eval_status": "failed",
                    "current_step": self.name,
                },
            )

        # 评估每个供应商的风险
        for quote in quotes:
            quote_risk = evaluate_supplier_risk(quote, reorder_quantity)

        # 使用LLM进行深度评估（可选）
        try:
            evaluation = self._get_llm_evaluation(quotes, reorder_quantity)
        except Exception:
            # LLM不可用时使用规则引擎
            evaluation = self._rule_based_evaluation(quotes, reorder_quantity)

        log_agent_action(
            self.name,
            f"Supplier evaluation completed: {len(quotes)} quotes, "
            f"recommended: {quotes[0].supplier_id if quotes else 'N/A'}",
        )

        return self.update_state(
            state,
            {
                "supplier_quotes": quotes,
                "supplier_eval_status": "completed",
                "current_step": self.name,
            },
        )

    def _get_llm_evaluation(
        self,
        quotes: List[SupplierQuote],
        order_quantity: int,
    ) -> SupplierEvaluationOutput:
        """调用LLM进行供应商评估"""
        context = self._build_evaluation_context(quotes, order_quantity)

        # 添加 JSON 格式指令
        json_instruction = """

请严格按照以下 JSON 格式输出，不要添加任何其他内容：
{
    "recommended_supplier_id": "推荐的供应商ID",
    "reasoning": "推荐理由",
    "risk_notes": ["风险提示1", "风险提示2"]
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
        return SupplierEvaluationOutput(**data)

    def _build_evaluation_context(
        self,
        quotes: List[SupplierQuote],
        order_quantity: int,
    ) -> str:
        """构建评估上下文"""
        quotes_info = []
        for i, q in enumerate(quotes, 1):
            quotes_info.append(
                f"""
供应商 {i}: {q.supplier_id}
- 名称: {q.supplier_name}
- 单价: ${q.unit_price:.2f}
- MOQ: {q.moq} 件
- 交期: {q.lead_time_days} 天
- 质量评分: {q.quality_score}/100
- 可靠性评分: {q.reliability_score}/100
- 综合评分: {q.total_score}/100
- 认证: {', '.join(q.certification or [])}
- 地点: {q.location}
"""
            )

        context = f"""## 订单需求
- 订购数量: {order_quantity} 件

## 供应商报价
{''.join(quotes_info)}

请根据以上信息，推荐最合适的供应商。"""

        return context

    def _rule_based_evaluation(
        self,
        quotes: List[SupplierQuote],
        order_quantity: int,
    ) -> SupplierEvaluationOutput:
        """基于规则的供应商评估"""
        if not quotes:
            return SupplierEvaluationOutput(
                recommended_supplier_id="",
                reasoning="没有可用供应商",
                risk_notes=[],
            )

        # 按综合评分排序（已经排好序了）
        best = quotes[0]

        risk_notes = []
        if best.lead_time_days > 21:
            risk_notes.append("交货周期较长，需提前规划")
        if best.quality_score < 85:
            risk_notes.append("质量评分略低，建议加强来料检验")

        return SupplierEvaluationOutput(
            recommended_supplier_id=best.supplier_id,
            reasoning=f"综合评分最高({best.total_score}/100)，"
            f"单价${best.unit_price:.2f}，交期{best.lead_time_days}天",
            risk_notes=risk_notes,
        )
