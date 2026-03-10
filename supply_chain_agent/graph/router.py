"""
条件路由函数

定义LangGraph图中的条件路由逻辑。
"""

from typing import Literal

from supply_chain_agent.models.state import SupplyChainState
from supply_chain_agent.utils.logger import get_logger


def should_proceed_to_sourcing(state: SupplyChainState) -> Literal["proceed", "skip"]:
    """
    判断是否需要进入采购流程

    条件：
    - 库存状态为 low 或 out_of_stock -> proceed
    - 预测需求大于可用库存 -> proceed
    - 否则 -> skip

    Args:
        state: 当前状态

    Returns:
        "proceed" 或 "skip"
    """
    logger = get_logger()
    inventory_status = state.get("inventory_status")
    demand_forecast = state.get("demand_forecast")

    if not inventory_status:
        logger.warning("[Router] No inventory status, defaulting to proceed")
        return "proceed"

    # 库存状态判断
    if inventory_status.stock_status in ["low", "out_of_stock"]:
        logger.info(
            f"[Router] Stock status is {inventory_status.stock_status}, proceeding to sourcing"
        )
        return "proceed"

    # 需求 vs 库存判断
    if demand_forecast:
        if demand_forecast.predicted_quantity > inventory_status.available:
            logger.info(
                f"[Router] Predicted demand ({demand_forecast.predicted_quantity}) "
                f"> available ({inventory_status.available}), proceeding to sourcing"
            )
            return "proceed"

    logger.info("[Router] Stock sufficient, skipping sourcing")
    return "skip"


def requires_human_approval(
    state: SupplyChainState,
) -> Literal["auto_approve", "human_approve"]:
    """
    判断是否需要人工批准

    条件：
    - 总成本超过阈值 -> human_approve
    - 风险等级为 high -> human_approve
    - 否则 -> auto_approve

    Args:
        state: 当前状态

    Returns:
        "auto_approve" 或 "human_approve"
    """
    logger = get_logger()
    order_decision = state.get("order_decision")

    if not order_decision:
        logger.warning("[Router] No order decision, defaulting to auto_approve")
        return "auto_approve"

    # 检查是否已经是hold状态
    if order_decision.action == "hold":
        logger.info("[Router] Order is on hold, auto-approving")
        return "auto_approve"

    # 高金额订单需要审批
    if order_decision.total_cost > 50000:
        logger.info(
            f"[Router] High value order (${order_decision.total_cost:,.2f}), "
            "requiring human approval"
        )
        return "human_approve"

    # 高风险订单需要审批
    if order_decision.risk_level == "high":
        logger.info("[Router] High risk order, requiring human approval")
        return "human_approve"

    logger.info("[Router] Order auto-approved")
    return "auto_approve"


def check_execution_status(state: SupplyChainState) -> Literal["success", "failed", "pending"]:
    """
    检查执行状态

    Args:
        state: 当前状态

    Returns:
        "success", "failed" 或 "pending"
    """
    logger = get_logger()
    execution_result = state.get("execution_result")

    if not execution_result:
        logger.warning("[Router] No execution result, defaulting to pending")
        return "pending"

    status = execution_result.status
    logger.info(f"[Router] Execution status: {status}")

    if status == "created":
        return "success"
    elif status == "failed":
        return "failed"
    else:
        return "pending"


def should_retry(state: SupplyChainState) -> Literal["retry", "abort"]:
    """
    判断是否应该重试

    Args:
        state: 当前状态

    Returns:
        "retry" 或 "abort"
    """
    logger = get_logger()
    max_retries = 3
    current_iterations = state.get("iteration_count", 0)

    if current_iterations >= max_retries:
        logger.warning(
            f"[Router] Max retries ({max_retries}) reached, aborting"
        )
        return "abort"

    error_message = state.get("error_message")
    if error_message:
        logger.info(f"[Router] Error occurred: {error_message}, will retry")
        return "retry"

    return "abort"


def parallel_execution_complete(
    state: SupplyChainState,
) -> Literal["wait", "continue"]:
    """
    检查并行执行是否完成

    用于确保供应商评估和物流规划都完成后才继续执行。

    Args:
        state: 当前状态

    Returns:
        "wait" 或 "continue"
    """
    logger = get_logger()

    supplier_status = state.get("supplier_eval_status", "pending")
    logistics_status = state.get("logistics_planner_status", "pending")

    supplier_done = supplier_status == "completed"
    logistics_done = logistics_status == "completed"

    if supplier_done and logistics_done:
        logger.info("[Router] Both parallel tasks completed, continuing")
        return "continue"

    logger.info(
        f"[Router] Waiting for parallel tasks: "
        f"supplier={supplier_status}, logistics={logistics_status}"
    )
    return "wait"
