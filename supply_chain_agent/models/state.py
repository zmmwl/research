"""
供应链状态定义

本模块定义了LangGraph的核心状态结构SupplyChainState。
状态在各个Agent节点之间流转，是整个系统的数据载体。
"""

import time
from typing import Annotated, List, Literal, Optional, TypedDict

from langgraph.graph import add_messages

from supply_chain_agent.models.schemas import (
    DemandForecast,
    ExecutionResult,
    InventoryStatus,
    LogisticsOption,
    OrderDecision,
    ProductInfo,
    SupplierQuote,
)


class SupplyChainState(TypedDict):
    """
    供应链优化系统的全局状态

    状态流转图:
    ┌─────────────────────────────────────────────────────────────────┐
    │  INPUT                                                          │
    │  ├── product_sku                                                │
    │  ├── target_market                                              │
    │  └── planning_horizon_days                                      │
    └─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
    ┌─────────────────────────────────────────────────────────────────┐
    │  DEMAND_FORECAST_NODE                                           │
    │  写入: product_info, demand_forecast, demand_forecast_status    │
    └─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
    ┌─────────────────────────────────────────────────────────────────┐
    │  INVENTORY_CHECK_NODE                                           │
    │  写入: inventory_status, inventory_status_status                │
    │  决策: should_proceed_to_sourcing()                            │
    └─────────────────────────────────────────────────────────────────┘
                              │
                    ┌────────┴────────┐
                    │                 │
              [proceed]          [skip]
                    │                 │
                    ▼                 │
    ┌───────────────────────────────┐ │
    │  PARALLEL_STAGE               │ │
    │  ├── supplier_eval_node       │ │
    │  │   写入: supplier_quotes    │ │
    │  │        supplier_eval_status│ │
    │  └── logistics_plan_node      │ │
    │      写入: logistics_options  │ │
    │           logistics_status    │ │
    └───────────────────────────────┘ │
                    │                 │
                    └────────┬────────┘
                              │
                              ▼
    ┌─────────────────────────────────────────────────────────────────┐
    │  ORDER_DECISION_NODE                                            │
    │  写入: order_decision, decision_status                          │
    │  决策: requires_human_approval()                               │
    └─────────────────────────────────────────────────────────────────┘
                              │
                    ┌────────┴────────┐
                    │                 │
            [auto_approve]    [human_approve]
                    │                 │
                    ▼                 ▼
    ┌───────────────────────┐ ┌───────────────────────┐
    │  EXECUTION_NODE       │ │  HUMAN_APPROVAL_NODE  │
    │  写入: execution_result│ │  等待人工输入          │
    └───────────────────────┘ └───────────────────────┘
                              │
                              ▼
                           [END]
    """

    # ==================== 输入字段 ====================
    # 这些字段由调用者提供，在整个流程中保持不变

    product_sku: str  # 产品SKU编码
    target_market: str  # 目标市场 (US/EU/SEA)
    planning_horizon_days: int  # 规划周期(天)

    # ==================== 中间状态字段 ====================
    # 这些字段由各个Agent节点写入

    # 产品信息 (从数据库获取)
    product_info: Optional[ProductInfo]

    # 需求预测阶段
    demand_forecast: Optional[DemandForecast]
    demand_forecast_status: Literal["pending", "completed", "failed"]

    # 库存检查阶段
    inventory_status: Optional[InventoryStatus]
    inventory_status_status: Literal["pending", "completed", "failed"]

    # 并行执行阶段 - 供应商评估
    supplier_quotes: Optional[List[SupplierQuote]]
    supplier_eval_status: Literal["pending", "in_progress", "completed", "failed"]

    # 并行执行阶段 - 物流规划
    logistics_options: Optional[List[LogisticsOption]]
    logistics_planner_status: Literal["pending", "in_progress", "completed", "failed"]

    # ==================== 决策阶段 ====================
    order_decision: Optional[OrderDecision]
    decision_status: Literal["pending", "completed", "requires_approval"]

    # ==================== 执行阶段 ====================
    execution_result: Optional[ExecutionResult]

    # ==================== 系统状态字段 ====================
    # 用于跟踪执行状态和控制流程

    current_step: str  # 当前所在节点名称
    error_message: Optional[str]  # 错误信息
    iteration_count: int  # 循环/重试次数
    human_input_required: bool  # 是否需要人工介入
    human_feedback: Optional[str]  # 人工反馈内容 (approve/reject/modify)

    # ==================== 元数据字段 ====================
    timestamp_start: float  # 流程开始时间戳
    timestamp_end: Optional[float]  # 流程结束时间戳
    execution_path: Optional[List[str]]  # 执行路径记录(用于调试)


def create_initial_state(
    product_sku: str,
    target_market: str,
    planning_horizon_days: int = 90,
) -> SupplyChainState:
    """
    创建初始状态

    Args:
        product_sku: 产品SKU编码
        target_market: 目标市场 (US/EU/SEA)
        planning_horizon_days: 规划周期(天)，默认90天

    Returns:
        初始化的SupplyChainState对象
    """
    return SupplyChainState(
        # 输入字段
        product_sku=product_sku,
        target_market=target_market,
        planning_horizon_days=planning_horizon_days,
        # 产品信息
        product_info=None,
        # 需求预测
        demand_forecast=None,
        demand_forecast_status="pending",
        # 库存状态
        inventory_status=None,
        inventory_status_status="pending",
        # 供应商评估
        supplier_quotes=None,
        supplier_eval_status="pending",
        # 物流规划
        logistics_options=None,
        logistics_planner_status="pending",
        # 订单决策
        order_decision=None,
        decision_status="pending",
        # 执行结果
        execution_result=None,
        # 系统状态
        current_step="start",
        error_message=None,
        iteration_count=0,
        human_input_required=False,
        human_feedback=None,
        # 元数据
        timestamp_start=time.time(),
        timestamp_end=None,
        execution_path=[],
    )


def get_state_summary(state: SupplyChainState) -> str:
    """
    获取状态摘要，用于日志和调试

    Args:
        state: 当前状态

    Returns:
        状态摘要字符串
    """
    summary_parts = [
        f"Step: {state['current_step']}",
        f"SKU: {state['product_sku']}",
        f"Market: {state['target_market']}",
    ]

    if state.get("demand_forecast"):
        summary_parts.append(
            f"Demand: {state['demand_forecast'].predicted_quantity} units"
        )

    if state.get("inventory_status"):
        summary_parts.append(
            f"Stock: {state['inventory_status'].stock_status} "
            f"({state['inventory_status'].available} available)"
        )

    if state.get("order_decision"):
        summary_parts.append(
            f"Decision: {state['order_decision'].action} "
            f"- ${state['order_decision'].total_cost:,.2f}"
        )

    return " | ".join(summary_parts)
