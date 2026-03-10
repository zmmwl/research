"""
执行跟踪Agent

执行决策并跟踪结果。
"""

import time
import uuid
from datetime import date
from typing import Any, Dict

from supply_chain_agent.agents.base import BaseAgent
from supply_chain_agent.models.schemas import ExecutionResult
from supply_chain_agent.models.state import SupplyChainState
from supply_chain_agent.utils.logger import log_agent_action


class ExecutionAgent(BaseAgent):
    """
    执行跟踪Agent

    职责：执行决策并跟踪结果

    输入：
    - order_decision
    - human_feedback (如果有人工介入)

    输出：
    - 写入 execution_result
    """

    def __init__(self, llm=None):
        super().__init__(name="execution", llm=llm)

    def run(self, state: SupplyChainState) -> Dict[str, Any]:
        """执行订单"""
        order_decision = state.get("order_decision")
        human_feedback = state.get("human_feedback")

        log_agent_action(self.name, "Executing order decision")

        if not order_decision:
            return self.update_state(
                state,
                {
                    "error_message": "没有订单决策，无法执行",
                    "current_step": self.name,
                },
            )

        # 处理人工反馈
        if human_feedback:
            if human_feedback.lower() == "reject":
                return self.update_state(
                    state,
                    {
                        "execution_result": ExecutionResult(
                            order_id="",
                            status="failed",
                            next_steps=["订单被人工拒绝"],
                        ),
                        "current_step": self.name,
                        "timestamp_end": time.time(),
                    },
                )
            elif human_feedback.lower() == "modify":
                # 在实际应用中，这里需要处理修改请求
                pass

        # 执行订单
        if order_decision.action == "hold":
            result = self._create_hold_result(order_decision)
        elif order_decision.action == "proceed":
            result = self._execute_order(order_decision)
        elif order_decision.action == "split":
            result = self._execute_split_order(order_decision)
        else:
            result = self._execute_order(order_decision)

        log_agent_action(
            self.name,
            f"Execution completed: {result.status} - Order {result.order_id}",
        )

        return self.update_state(
            state,
            {
                "execution_result": result,
                "current_step": self.name,
                "timestamp_end": time.time(),
            },
        )

    def _create_hold_result(self, order_decision) -> ExecutionResult:
        """创建暂缓结果"""
        return ExecutionResult(
            order_id="",
            status="created",
            next_steps=[
                "订单暂缓，等待库存下降",
                "建议定期重新评估库存状态",
            ],
            notes="库存充足，暂不需要补货",
        )

    def _execute_order(self, order_decision) -> ExecutionResult:
        """执行订单"""
        # 生成订单ID
        order_id = self._generate_order_id()

        # 模拟创建采购订单
        po_number = f"PO-{order_id}"

        # 模拟物流预订
        tracking_number = f"TRK-{uuid.uuid4().hex[:12].upper()}"

        # 构建后续步骤
        next_steps = [
            f"1. 已创建采购订单 {po_number}",
            f"2. 已预订物流 {order_decision.logistics_method}",
            f"3. 预计到达日期: {order_decision.estimated_arrival}",
            "4. 请关注物流追踪信息",
            "5. 到货后进行质检入库",
        ]

        return ExecutionResult(
            order_id=order_id,
            status="created",
            supplier_po=po_number,
            tracking_number=tracking_number,
            next_steps=next_steps,
            estimated_delivery=order_decision.estimated_arrival,
            notes=f"供应商: {order_decision.supplier_id or order_decision.supplier_name}",
        )

    def _execute_split_order(self, order_decision) -> ExecutionResult:
        """执行拆分订单"""
        order_id = self._generate_order_id()

        # 拆分订单模拟
        next_steps = [
            f"1. 订单已拆分为多个子订单",
            f"2. 主订单: {order_id}",
            f"3. 预计到达日期: {order_decision.estimated_arrival}",
            "4. 请分别关注各子订单状态",
        ]

        return ExecutionResult(
            order_id=order_id,
            status="created",
            next_steps=next_steps,
            estimated_delivery=order_decision.estimated_arrival,
            notes="订单已拆分以降低风险",
        )

    def _generate_order_id(self) -> str:
        """生成订单ID"""
        timestamp = int(time.time())
        random_suffix = uuid.uuid4().hex[:6].upper()
        return f"ORD-{timestamp}-{random_suffix}"


class HumanApprovalAgent(BaseAgent):
    """
    人工审批节点

    用于处理需要人工介入的决策。
    """

    def __init__(self, llm=None):
        super().__init__(name="human_approval", llm=llm)

    def run(self, state: SupplyChainState) -> Dict[str, Any]:
        """等待人工审批"""
        order_decision = state.get("order_decision")

        # 生成审批请求消息
        approval_message = self._create_approval_message(order_decision)

        log_agent_action(
            self.name,
            f"Approval request generated for order ${order_decision.total_cost:,.2f}",
        )

        # 在实际应用中，这里会使用interrupt()暂停执行
        # 目前返回一个待审批状态
        return self.update_state(
            state,
            {
                "human_input_required": True,
                "current_step": self.name,
            },
        )

    def _create_approval_message(self, order_decision) -> str:
        """创建审批请求消息"""
        return f"""
═══════════════════════════════════════════════════════
                    采购订单审批请求
═══════════════════════════════════════════════════════

供应商: {order_decision.supplier_id}
供应商名称: {order_decision.supplier_name or 'N/A'}
订购数量: {order_decision.order_quantity:,} 件
物流方式: {order_decision.logistics_method}
物流商: {order_decision.logistics_provider or 'N/A'}

───────────────────────────────────────────────────────
成本分析:
───────────────────────────────────────────────────────
总成本: ${order_decision.total_cost:,.2f}
预期毛利: {order_decision.expected_margin:.1%}
预计到达: {order_decision.estimated_arrival}

───────────────────────────────────────────────────────
风险评估:
───────────────────────────────────────────────────────
风险等级: {order_decision.risk_level.upper()}

───────────────────────────────────────────────────────
决策理由:
───────────────────────────────────────────────────────
{order_decision.justification}

═══════════════════════════════════════════════════════

请输入您的决定:
  - approve: 批准订单
  - reject: 拒绝订单
  - modify [参数]: 修改订单参数

═══════════════════════════════════════════════════════
"""
