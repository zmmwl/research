"""
LangGraph构建器

构建供应链优化系统的完整流程图。
"""

import time
from typing import Any, Dict, Optional

from langgraph.graph import END, StateGraph
from langgraph.types import interrupt

from supply_chain_agent.agents import (
    DemandForecastAgent,
    ExecutionAgent,
    HumanApprovalAgent,
    InventoryCheckAgent,
    LogisticsPlannerAgent,
    OrderDecisionAgent,
    SupplierEvalAgent,
)
from supply_chain_agent.graph.router import (
    requires_human_approval,
    should_proceed_to_sourcing,
)
from supply_chain_agent.models.state import (
    SupplyChainState,
    create_initial_state,
)
from supply_chain_agent.utils.logger import get_logger, log_state_transition


def create_supply_chain_graph(
    llm=None,
    checkpointer=None,
) -> StateGraph:
    """
    创建供应链优化流程图

    流程图结构:
    ```
    START → demand_forecast → inventory_check
                                  │
                          ┌───────┴───────┐
                          │               │
                      [proceed]       [skip]
                          │               │
                          ▼               │
                    ┌─────────────┐       │
                    │  并行执行    │       │
                    │ ┌─────────┐ │       │
                    │ │supplier │ │       │
                    │ │  _eval  │ │       │
                    │ └─────────┘ │       │
                    │ ┌─────────┐ │       │
                    │ │logistics│ │       │
                    │ │ _plan   │ │       │
                    │ └─────────┘ │       │
                    └─────────────┘       │
                          │               │
                          └───────┬───────┘
                                  │
                                  ▼
                          order_decision
                                  │
                          ┌───────┴───────┐
                          │               │
                    [auto_approve]  [human_approve]
                          │               │
                          ▼               ▼
                       execution    human_approval
                          │               │
                          └───────┬───────┘
                                  │
                                  ▼
                                 END
    ```

    Args:
        llm: LLM实例(可选)
        checkpointer: LangGraph检查点(可选)

    Returns:
        编译好的StateGraph
    """
    logger = get_logger()
    logger.info("Building supply chain optimization graph...")

    # 创建Agent实例
    demand_forecast_agent = DemandForecastAgent(llm=llm)
    inventory_check_agent = InventoryCheckAgent(llm=llm)
    supplier_eval_agent = SupplierEvalAgent(llm=llm)
    logistics_planner_agent = LogisticsPlannerAgent(llm=llm)
    order_decision_agent = OrderDecisionAgent(llm=llm)
    execution_agent = ExecutionAgent(llm=llm)
    human_approval_agent = HumanApprovalAgent(llm=llm)

    # 创建状态图
    graph = StateGraph(SupplyChainState)

    # ==================== 添加节点 ====================

    # 1. 需求预测节点
    graph.add_node("demand_forecast", demand_forecast_agent)

    # 2. 库存检查节点
    graph.add_node("inventory_check", inventory_check_agent)

    # 3. 供应商评估节点 (并行)
    graph.add_node("supplier_eval", supplier_eval_agent)

    # 4. 物流规划节点 (并行)
    graph.add_node("logistics_plan", logistics_planner_agent)

    # 5. 订单决策节点
    graph.add_node("order_decision", order_decision_agent)

    # 6. 执行节点
    graph.add_node("execution", execution_agent)

    # 7. 人工审批节点
    graph.add_node("human_approval", _create_human_approval_node())

    # ==================== 设置入口点 ====================
    graph.set_entry_point("demand_forecast")

    # ==================== 添加边 ====================

    # 1. 需求预测 → 库存检查
    graph.add_edge("demand_forecast", "inventory_check")

    # 2. 库存检查 → 条件路由
    graph.add_conditional_edges(
        "inventory_check",
        should_proceed_to_sourcing,
        {
            "proceed": "supplier_eval",  # 进入并行阶段
            "skip": "order_decision",  # 直接跳到决策
        },
    )

    # 3. 供应商评估和物流规划并行执行
    # 供应商评估完成后，检查物流是否完成
    graph.add_edge("supplier_eval", "logistics_plan")

    # 4. 物流规划完成后，进入订单决策
    graph.add_edge("logistics_plan", "order_decision")

    # 5. 订单决策 → 条件路由
    graph.add_conditional_edges(
        "order_decision",
        requires_human_approval,
        {
            "auto_approve": "execution",
            "human_approve": "human_approval",
        },
    )

    # 6. 人工审批 → 执行
    graph.add_edge("human_approval", "execution")

    # 7. 执行 → 结束
    graph.add_edge("execution", END)

    # 编译图
    compiled_graph = graph.compile(checkpointer=checkpointer)

    logger.info("Supply chain optimization graph built successfully")

    return compiled_graph


def _create_human_approval_node():
    """创建人工审批节点"""

    def human_approval_node(state: SupplyChainState) -> Dict[str, Any]:
        """等待人工输入的节点"""
        logger = get_logger()
        order_decision = state.get("order_decision")

        if not order_decision:
            return {"error_message": "没有订单决策需要审批"}

        # 生成审批请求
        approval_request = f"""
══════════════════════════════════════════════════════════════
                    🔔 采购订单审批请求
══════════════════════════════════════════════════════════════

📋 订单详情:
   供应商: {order_decision.supplier_name or order_decision.supplier_id}
   订购数量: {order_decision.order_quantity:,} 件
   物流方式: {order_decision.logistics_method}
   物流商: {order_decision.logistics_provider or 'N/A'}

💰 成本分析:
   总成本: ${order_decision.total_cost:,.2f}
   预期毛利: {order_decision.expected_margin:.1%}
   预计到达: {order_decision.estimated_arrival}

⚠️  风险等级: {order_decision.risk_level.upper()}

📝 决策理由:
   {order_decision.justification}

══════════════════════════════════════════════════════════════

请输入您的决定:
  • approve  - 批准订单
  • reject   - 拒绝订单
  • modify   - 修改订单参数

══════════════════════════════════════════════════════════════
"""

        # 使用interrupt暂停执行，等待人工输入
        # 在实际应用中，这会暂停图执行并等待外部输入
        try:
            human_input = interrupt(
                {
                    "type": "approval_request",
                    "content": approval_request,
                    "order_decision": order_decision.model_dump(),
                }
            )
        except Exception:
            # 如果interrupt不可用（如在非交互环境中），默认批准
            logger.warning("Human approval node running in non-interactive mode, auto-approving")
            human_input = "approve"

        logger.info(f"[human_approval] Received input: {human_input}")

        # 处理人工输入
        if isinstance(human_input, dict):
            action = human_input.get("action", "approve")
        else:
            action = str(human_input).lower().strip()

        return {
            "human_feedback": action,
            "human_input_required": False,
            "current_step": "human_approval",
        }

    return human_approval_node


def run_supply_chain_optimization(
    product_sku: str,
    target_market: str,
    planning_horizon_days: int = 90,
    llm=None,
    config: Optional[Dict] = None,
) -> SupplyChainState:
    """
    运行供应链优化流程

    Args:
        product_sku: 产品SKU
        target_market: 目标市场 (US/EU/SEA)
        planning_horizon_days: 规划周期(天)
        llm: LLM实例
        config: LangGraph配置(用于interrupt恢复)

    Returns:
        最终状态
    """
    logger = get_logger()

    # 创建图
    graph = create_supply_chain_graph(llm=llm)

    # 创建初始状态
    initial_state = create_initial_state(
        product_sku=product_sku,
        target_market=target_market,
        planning_horizon_days=planning_horizon_days,
    )

    logger.info(
        f"Starting supply chain optimization for {product_sku} "
        f"in {target_market} market"
    )

    # 执行图
    if config:
        result = graph.invoke(initial_state, config=config)
    else:
        result = graph.invoke(initial_state)

    # 记录完成
    duration = time.time() - result.get("timestamp_start", time.time())
    logger.info(f"Supply chain optimization completed in {duration:.2f}s")

    return result


def visualize_graph(graph=None, output_path: Optional[str] = None) -> str:
    """
    生成流程图可视化

    Args:
        graph: StateGraph实例(如果为None则创建新图)
        output_path: 输出文件路径(可选)

    Returns:
        Mermaid格式的流程图字符串
    """
    if graph is None:
        graph = create_supply_chain_graph()

    # 生成Mermaid图
    mermaid = """
```mermaid
flowchart TD
    START([开始]) --> A[demand_forecast<br/>需求预测]
    A --> B[inventory_check<br/>库存检查]

    B --> C{需要补货?}
    C -->|是 - proceed| D[supplier_eval<br/>供应商评估]
    C -->|否 - skip| F[order_decision<br/>订单决策]

    D --> E[logistics_plan<br/>物流规划]
    E --> F

    F --> G{需要审批?}
    G -->|否 - auto_approve| H[execution<br/>执行]
    G -->|是 - human_approve| I[human_approval<br/>人工审批]
    I --> H

    H --> END([结束])

    style A fill:#e1f5fe
    style B fill:#e1f5fe
    style D fill:#fff3e0
    style E fill:#fff3e0
    style F fill:#f3e5f5
    style H fill:#e8f5e9
    style I fill:#fce4ec
```
"""
    return mermaid


# 导出便捷函数
__all__ = [
    "create_supply_chain_graph",
    "run_supply_chain_optimization",
    "visualize_graph",
]
