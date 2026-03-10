"""
Tools模块

提供数据库访问、外部API和分析计算工具。
"""

from supply_chain_agent.tools.database import (
    MockDatabase,
    get_database,
)
from supply_chain_agent.tools.external_api import (
    LogisticsAPI,
    SupplierAPI,
    get_logistics_api,
    get_supplier_api,
)
from supply_chain_agent.tools.analytics import (
    analyze_sales_trend,
    calculate_margin,
    calculate_reorder_quantity,
    calculate_seasonal_factor,
    calculate_total_landed_cost,
    estimate_arrival_date,
    evaluate_logistics_risk,
    evaluate_supplier_risk,
    optimize_order_split,
)

__all__ = [
    # 数据库
    "MockDatabase",
    "get_database",
    # 外部API
    "SupplierAPI",
    "get_supplier_api",
    "LogisticsAPI",
    "get_logistics_api",
    # 分析工具
    "calculate_reorder_quantity",
    "calculate_margin",
    "analyze_sales_trend",
    "calculate_seasonal_factor",
    "evaluate_supplier_risk",
    "evaluate_logistics_risk",
    "calculate_total_landed_cost",
    "estimate_arrival_date",
    "optimize_order_split",
]
