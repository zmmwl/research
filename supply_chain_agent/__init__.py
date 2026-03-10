"""
跨境电商供应链优化系统

基于LangGraph的多Agent供应链优化系统。

主要组件:
- models: 数据模型和状态定义
- agents: 各个Agent实现
- tools: 工具函数和外部接口
- graph: LangGraph流程图构建

快速开始:
    from supply_chain_agent.graph import run_supply_chain_optimization

    result = run_supply_chain_optimization(
        product_sku="ELEC-001-USB-C-HUB",
        target_market="US",
        planning_horizon_days=90,
    )
"""

__version__ = "1.0.0"
__author__ = "Supply Chain Team"

from supply_chain_agent.graph import (
    create_supply_chain_graph,
    run_supply_chain_optimization,
    visualize_graph,
)
from supply_chain_agent.models import (
    SupplyChainState,
    create_initial_state,
    get_state_summary,
)

__all__ = [
    # 主要入口
    "create_supply_chain_graph",
    "run_supply_chain_optimization",
    "visualize_graph",
    # 状态管理
    "SupplyChainState",
    "create_initial_state",
    "get_state_summary",
]
