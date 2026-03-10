"""
库存检查Agent

检查当前库存状态，判断是否需要补货。
"""

from typing import Any, Dict

from supply_chain_agent.agents.base import BaseAgent
from supply_chain_agent.models.state import SupplyChainState
from supply_chain_agent.tools.database import get_database
from supply_chain_agent.utils.logger import log_agent_action


class InventoryCheckAgent(BaseAgent):
    """
    库存检查Agent

    职责：检查当前库存状态，判断是否需要补货

    输入：
    - product_sku
    - demand_forecast.predicted_quantity (依赖需求预测)

    输出：
    - 写入 inventory_status (InventoryStatus对象)
    - 设置 inventory_status_status = "completed"
    """

    def __init__(self, llm=None):
        super().__init__(name="inventory_check", llm=llm)

    def run(self, state: SupplyChainState) -> Dict[str, Any]:
        """执行库存检查"""
        sku = state["product_sku"]

        log_agent_action(self.name, f"Checking inventory for {sku}")

        # 获取预测需求
        demand_forecast = state.get("demand_forecast")
        predicted_demand = (
            demand_forecast.predicted_quantity
            if demand_forecast
            else 0
        )

        # 获取库存状态
        db = get_database()
        inventory_status = db.get_inventory_status(sku, predicted_demand)

        log_agent_action(
            self.name,
            f"Inventory check completed: {inventory_status.stock_status} "
            f"({inventory_status.available} available / {inventory_status.current_stock} total)",
        )

        return self.update_state(
            state,
            {
                "inventory_status": inventory_status,
                "inventory_status_status": "completed",
                "current_step": self.name,
            },
        )
