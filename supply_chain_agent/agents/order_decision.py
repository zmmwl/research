"""
订单决策Agent

综合所有信息，做出最终采购决策。
"""

import json
import re
from datetime import date, timedelta
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from supply_chain_agent.agents.base import LLMEnabledAgent
from supply_chain_agent.models.schemas import (
    LogisticsOption,
    OrderDecision,
    SupplierQuote,
)
from supply_chain_agent.models.state import SupplyChainState
from supply_chain_agent.tools.analytics import (
    calculate_margin,
    calculate_reorder_quantity,
    estimate_arrival_date,
    evaluate_logistics_risk,
    evaluate_supplier_risk,
)
from supply_chain_agent.utils.config import get_config
from supply_chain_agent.utils.logger import log_agent_action


class OrderDecisionOutput(BaseModel):
    """订单决策LLM输出"""

    action: str = Field(..., description="行动类型 (proceed/hold/split)")
    supplier_id: str = Field(..., description="选定的供应商ID")
    order_quantity: int = Field(..., ge=0, description="订购数量")
    logistics_method: str = Field(..., description="物流方式")
    reasoning: str = Field(..., description="决策理由")
    risk_assessment: str = Field(..., description="风险评估")


class OrderDecisionAgent(LLMEnabledAgent):
    """
    订单决策Agent

    职责：综合所有信息，做出最终采购决策

    输入：
    - demand_forecast
    - inventory_status
    - supplier_quotes
    - logistics_options

    输出：
    - 写入 order_decision (OrderDecision对象)
    - 设置 decision_status
    """

    def __init__(self, llm=None):
        super().__init__(name="order_decision", llm=llm)

    def _default_system_prompt(self) -> str:
        return """你是一位专业的供应链采购决策专家。

你的任务是根据需求预测、库存状态、供应商报价和物流方案，做出最优的采购决策。

决策选项：
1. proceed: 立即下单
2. hold: 暂缓下单（库存充足或市场不确定）
3. split: 拆分订单（降低风险）

决策标准：
1. 利润率：确保订单有利可图
2. 风险平衡：库存积压 vs 缺货风险
3. 供应链可靠性：供应商和物流的可靠性
4. 资金效率：考虑资金占用和周转

输出格式要求：
- action: 决策类型
- supplier_id: 选定的供应商
- order_quantity: 订购数量
- logistics_method: 物流方式
- reasoning: 决策理由
- risk_assessment: 风险评估

请基于数据做出客观、合理的决策。"""

    def run(self, state: SupplyChainState) -> Dict[str, Any]:
        """执行订单决策"""
        log_agent_action(self.name, "Making order decision")

        # 收集所需信息
        demand_forecast = state.get("demand_forecast")
        inventory_status = state.get("inventory_status")
        supplier_quotes = state.get("supplier_quotes", [])
        logistics_options = state.get("logistics_options", [])
        product_info = state.get("product_info")

        # 检查是否需要补货
        if inventory_status and inventory_status.stock_status == "sufficient":
            # 库存充足，不需要补货
            decision = OrderDecision(
                action="hold",
                supplier_id="",
                order_quantity=0,
                logistics_method="",
                estimated_arrival=date.today(),
                total_cost=0,
                expected_margin=0,
                risk_level="low",
                justification="库存充足，无需补货",
            )
            return self.update_state(
                state,
                {
                    "order_decision": decision,
                    "decision_status": "completed",
                    "current_step": self.name,
                },
            )

        # 计算补货数量
        if demand_forecast and inventory_status:
            order_quantity = calculate_reorder_quantity(
                predicted_demand=demand_forecast.predicted_quantity,
                current_available=inventory_status.available,
                in_transit=inventory_status.in_transit,
                safety_stock_days=14,
                lead_time_days=21,
            )
        else:
            order_quantity = 500

        # 选择最优供应商和物流方案
        if not supplier_quotes:
            return self.update_state(
                state,
                {
                    "error_message": "没有可用的供应商报价",
                    "decision_status": "pending",
                    "current_step": self.name,
                },
            )

        # 使用LLM或规则引擎进行决策
        try:
            llm_output = self._get_llm_decision(
                supplier_quotes=supplier_quotes,
                logistics_options=logistics_options,
                order_quantity=order_quantity,
                demand_forecast=demand_forecast,
                inventory_status=inventory_status,
                product_info=product_info,
            )
        except Exception:
            llm_output = None

        # 构建决策
        decision = self._build_decision(
            llm_output=llm_output,
            supplier_quotes=supplier_quotes,
            logistics_options=logistics_options,
            order_quantity=order_quantity,
            product_info=product_info,
        )

        # 判断是否需要人工审批
        config = get_config()
        needs_approval = (
            decision.total_cost > config.high_value_threshold
            or decision.risk_level == "high"
        )

        decision_status = "requires_approval" if needs_approval else "completed"

        log_agent_action(
            self.name,
            f"Decision: {decision.action} - {decision.order_quantity} units "
            f"from {decision.supplier_id} via {decision.logistics_method}",
        )

        return self.update_state(
            state,
            {
                "order_decision": decision,
                "decision_status": decision_status,
                "human_input_required": needs_approval,
                "current_step": self.name,
            },
        )

    def _get_llm_decision(
        self,
        supplier_quotes: List[SupplierQuote],
        logistics_options: List[LogisticsOption],
        order_quantity: int,
        demand_forecast,
        inventory_status,
        product_info,
    ) -> Optional[OrderDecisionOutput]:
        """调用LLM获取决策"""
        context = self._build_decision_context(
            supplier_quotes=supplier_quotes,
            logistics_options=logistics_options,
            order_quantity=order_quantity,
            demand_forecast=demand_forecast,
            inventory_status=inventory_status,
            product_info=product_info,
        )

        # 添加 JSON 格式指令
        json_instruction = """

请严格按照以下 JSON 格式输出，不要添加任何其他内容：
{
    "action": "proceed/hold/split",
    "supplier_id": "选定的供应商ID",
    "order_quantity": 订购数量,
    "logistics_method": "物流方式",
    "reasoning": "决策理由",
    "risk_assessment": "风险评估"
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
        return OrderDecisionOutput(**data)

    def _build_decision_context(
        self,
        supplier_quotes: List[SupplierQuote],
        logistics_options: List[LogisticsOption],
        order_quantity: int,
        demand_forecast,
        inventory_status,
        product_info,
    ) -> str:
        """构建决策上下文"""
        # 供应商信息
        suppliers_info = []
        for q in supplier_quotes[:3]:  # 只显示前3个
            risk = evaluate_supplier_risk(q, order_quantity)
            suppliers_info.append(
                f"- {q.supplier_id}: ${q.unit_price:.2f}/unit, "
                f"{q.lead_time_days}天交期, 评分{q.total_score}, 风险:{risk}"
            )

        # 物流信息
        logistics_info = []
        for opt in logistics_options:
            risk = evaluate_logistics_risk(opt)
            logistics_info.append(
                f"- {opt.method}: ${opt.total_cost:.2f} total, "
                f"{opt.transit_time_days}天, 可靠性{opt.reliability:.0%}, 风险:{risk}"
            )

        # 需求和库存
        demand_info = ""
        if demand_forecast:
            demand_info = f"""
## 需求预测
- 预测需求: {demand_forecast.predicted_quantity} 件
- 置信度: {demand_forecast.confidence_level:.0%}
- 关键因素: {', '.join(demand_forecast.key_factors[:3])}
"""

        inventory_info = ""
        if inventory_status:
            inventory_info = f"""
## 库存状态
- 当前库存: {inventory_status.current_stock} 件
- 可用库存: {inventory_status.available} 件
- 在途库存: {inventory_status.in_transit} 件
- 状态: {inventory_status.stock_status}
"""

        context = f"""## 产品信息
- SKU: {product_info.sku if product_info else 'Unknown'}
- 单位成本: ${product_info.unit_cost if product_info else 0:.2f}

{demand_info}

{inventory_info}

## 计划订单
- 订购数量: {order_quantity} 件

## 供应商选项
{chr(10).join(suppliers_info)}

## 物流选项
{chr(10).join(logistics_info)}

请基于以上信息，做出采购决策。"""

        return context

    def _build_decision(
        self,
        llm_output: Optional[OrderDecisionOutput],
        supplier_quotes: List[SupplierQuote],
        logistics_options: List[LogisticsOption],
        order_quantity: int,
        product_info,
    ) -> OrderDecision:
        """构建最终决策"""
        # 选择供应商
        if llm_output:
            selected_supplier = next(
                (q for q in supplier_quotes if q.supplier_id == llm_output.supplier_id),
                supplier_quotes[0] if supplier_quotes else None,
            )
            order_quantity = llm_output.order_quantity or order_quantity
        else:
            selected_supplier = supplier_quotes[0] if supplier_quotes else None

        # 选择物流方案
        if llm_output:
            selected_logistics = next(
                (
                    o
                    for o in logistics_options
                    if o.method == llm_output.logistics_method
                ),
                logistics_options[0] if logistics_options else None,
            )
        else:
            # 根据紧急程度选择
            selected_logistics = logistics_options[0] if logistics_options else None

        # 计算成本和利润
        unit_cost = selected_supplier.unit_price if selected_supplier else 0
        logistics_cost = selected_logistics.total_cost if selected_logistics else 0
        logistics_cost_per_unit = (
            logistics_cost / order_quantity if order_quantity > 0 else 0
        )

        # 假设售价是成本的1.8倍
        unit_price = unit_cost * 1.8
        _, expected_margin = calculate_margin(
            unit_cost=unit_cost,
            unit_price=unit_price,
            logistics_cost_per_unit=logistics_cost_per_unit,
        )

        # 计算总成本
        total_cost = unit_cost * order_quantity + logistics_cost

        # 估计到货日期
        lead_time = selected_supplier.lead_time_days if selected_supplier else 21
        transit_time = (
            selected_logistics.transit_time_days if selected_logistics else 30
        )
        estimated_arrival = estimate_arrival_date(
            order_date=date.today(),
            lead_time_days=lead_time,
            transit_days=transit_time,
        )

        # 评估风险
        supplier_risk = (
            evaluate_supplier_risk(selected_supplier, order_quantity)
            if selected_supplier
            else "high"
        )
        logistics_risk = (
            evaluate_logistics_risk(selected_logistics)
            if selected_logistics
            else "high"
        )

        # 综合风险等级
        risk_level = "low"
        if "high" in [supplier_risk, logistics_risk]:
            risk_level = "high"
        elif "medium" in [supplier_risk, logistics_risk]:
            risk_level = "medium"

        # 决策理由
        if llm_output:
            justification = llm_output.reasoning
        else:
            justification = (
                f"基于综合评分选择{selected_supplier.supplier_name if selected_supplier else '供应商'}，"
                f"订购{order_quantity}件，"
                f"通过{selected_logistics.method if selected_logistics else '物流'}运输"
            )

        return OrderDecision(
            action=llm_output.action if llm_output else "proceed",
            supplier_id=selected_supplier.supplier_id if selected_supplier else "",
            supplier_name=selected_supplier.supplier_name if selected_supplier else None,
            order_quantity=order_quantity,
            logistics_method=selected_logistics.method if selected_logistics else "",
            logistics_provider=selected_logistics.provider
            if selected_logistics
            else None,
            estimated_arrival=estimated_arrival,
            total_cost=total_cost,
            expected_margin=expected_margin,
            risk_level=risk_level,
            justification=justification,
        )
