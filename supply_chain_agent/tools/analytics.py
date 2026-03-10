"""
分析计算工具模块

提供供应链决策所需的计算和分析功能。
"""

from datetime import date, timedelta
from typing import List, Optional, Tuple

from supply_chain_agent.models.schemas import (
    HistoricalSales,
    LogisticsOption,
    MarketTrend,
    SupplierQuote,
)


def calculate_reorder_quantity(
    predicted_demand: int,
    current_available: int,
    in_transit: int,
    safety_stock_days: int = 14,
    lead_time_days: int = 21,
) -> int:
    """
    计算补货数量

    Args:
        predicted_demand: 预测需求量
        current_available: 当前可用库存
        in_transit: 在途库存
        safety_stock_days: 安全库存天数
        lead_time_days: 交货周期

    Returns:
        建议补货数量
    """
    # 计算日均需求
    daily_demand = predicted_demand / 90  # 假设预测周期为90天

    # 安全库存
    safety_stock = daily_demand * safety_stock_days

    # 交货周期内的需求
    lead_time_demand = daily_demand * lead_time_days

    # 目标库存 = 交货周期需求 + 安全库存
    target_stock = lead_time_demand + safety_stock

    # 需要补货的数量
    total_available = current_available + in_transit
    reorder_qty = max(0, int(target_stock - total_available))

    return reorder_qty


def calculate_margin(
    unit_cost: float,
    unit_price: float,
    logistics_cost_per_unit: float,
    other_costs_per_unit: float = 0,
) -> Tuple[float, float]:
    """
    计算毛利

    Args:
        unit_cost: 单位成本
        unit_price: 单位售价
        logistics_cost_per_unit: 单位物流成本
        other_costs_per_unit: 其他单位成本

    Returns:
        (毛利金额, 毛利率)
    """
    total_cost = unit_cost + logistics_cost_per_unit + other_costs_per_unit
    margin_amount = unit_price - total_cost
    margin_rate = margin_amount / unit_price if unit_price > 0 else 0

    return margin_amount, margin_rate


def analyze_sales_trend(
    sales_history: List[HistoricalSales],
) -> Tuple[str, float, float]:
    """
    分析销售趋势

    Args:
        sales_history: 销售历史数据

    Returns:
        (趋势方向, 增长率, 平均日销量)
    """
    if len(sales_history) < 7:
        return "stable", 0.0, 0.0

    # 按日期排序
    sorted_sales = sorted(sales_history, key=lambda x: x.date)

    # 计算周均销量
    weekly_totals = []
    current_week_total = 0
    current_week_days = 0

    for sale in sorted_sales:
        current_week_total += sale.quantity
        current_week_days += 1
        if current_week_days == 7:
            weekly_totals.append(current_week_total)
            current_week_total = 0
            current_week_days = 0

    if current_week_days > 0:
        weekly_totals.append(current_week_total)

    if len(weekly_totals) < 2:
        return "stable", 0.0, sum(s.quantity for s in sales_history) / len(sales_history)

    # 计算趋势
    first_half = weekly_totals[: len(weekly_totals) // 2]
    second_half = weekly_totals[len(weekly_totals) // 2 :]

    first_avg = sum(first_half) / len(first_half)
    second_avg = sum(second_half) / len(second_half)

    if first_avg == 0:
        growth_rate = 0
    else:
        growth_rate = (second_avg - first_avg) / first_avg * 100

    # 判断趋势方向
    if growth_rate > 10:
        direction = "rising"
    elif growth_rate < -10:
        direction = "declining"
    else:
        direction = "stable"

    # 平均日销量
    total_qty = sum(s.quantity for s in sales_history)
    avg_daily = total_qty / len(sales_history)

    return direction, growth_rate, avg_daily


def calculate_seasonal_factor(
    sales_history: List[HistoricalSales],
    current_month: int,
) -> float:
    """
    计算季节性因子

    Args:
        sales_history: 销售历史数据
        current_month: 当前月份(1-12)

    Returns:
        季节性因子 (>1表示旺季, <1表示淡季)
    """
    if not sales_history:
        return 1.0

    # 按月份分组
    monthly_sales = {}
    for sale in sales_history:
        month = sale.date.month
        if month not in monthly_sales:
            monthly_sales[month] = []
        monthly_sales[month].append(sale.quantity)

    # 计算月均销量
    monthly_avg = {
        month: sum(qtys) / len(qtys) for month, qtys in monthly_sales.items()
    }

    # 计算总平均
    all_avg = sum(sum(qtys) for qtys in monthly_sales.values()) / len(sales_history)

    if all_avg == 0:
        return 1.0

    # 当前月份的因子
    current_month_avg = monthly_avg.get(current_month, all_avg)
    return current_month_avg / all_avg


def evaluate_supplier_risk(quote: SupplierQuote, order_quantity: int) -> str:
    """
    评估供应商风险

    Args:
        quote: 供应商报价
        order_quantity: 订单数量

    Returns:
        风险等级 (low/medium/high)
    """
    risk_factors = 0

    # 质量评分风险
    if quote.quality_score < 80:
        risk_factors += 2
    elif quote.quality_score < 90:
        risk_factors += 1

    # 可靠性评分风险
    if quote.reliability_score < 80:
        risk_factors += 2
    elif quote.reliability_score < 90:
        risk_factors += 1

    # 交货周期风险
    if quote.lead_time_days > 21:
        risk_factors += 1
    if quote.lead_time_days > 30:
        risk_factors += 1

    # MOQ风险
    if order_quantity < quote.moq * 1.5:
        risk_factors += 1

    # 评估风险等级
    if risk_factors >= 4:
        return "high"
    elif risk_factors >= 2:
        return "medium"
    else:
        return "low"


def evaluate_logistics_risk(option: LogisticsOption) -> str:
    """
    评估物流风险

    Args:
        option: 物流方案

    Returns:
        风险等级 (low/medium/high)
    """
    risk_factors = 0

    # 可靠性风险
    if option.reliability < 0.85:
        risk_factors += 2
    elif option.reliability < 0.90:
        risk_factors += 1

    # 运输时间风险
    if option.transit_time_days > 30:
        risk_factors += 2
    elif option.transit_time_days > 14:
        risk_factors += 1

    # 评估风险等级
    if risk_factors >= 3:
        return "high"
    elif risk_factors >= 1:
        return "medium"
    else:
        return "low"


def calculate_total_landed_cost(
    unit_price: float,
    quantity: int,
    logistics_cost: float,
    customs_rate: float = 0.05,
    handling_fee: float = 50,
) -> float:
    """
    计算总到岸成本

    Args:
        unit_price: 单价
        quantity: 数量
        logistics_cost: 物流总成本
        customs_rate: 关税率
        handling_fee: 处理费

    Returns:
        总到岸成本
    """
    product_cost = unit_price * quantity
    customs_cost = product_cost * customs_rate

    return product_cost + logistics_cost + customs_cost + handling_fee


def estimate_arrival_date(
    order_date: date,
    lead_time_days: int,
    transit_days: int,
    buffer_days: int = 3,
) -> date:
    """
    估计到货日期

    Args:
        order_date: 下单日期
        lead_time_days: 生产交货周期
        transit_days: 运输时间
        buffer_days: 缓冲天数

    Returns:
        预计到货日期
    """
    total_days = lead_time_days + transit_days + buffer_days
    return order_date + timedelta(days=total_days)


def optimize_order_split(
    quantity: int,
    supplier_quotes: List[SupplierQuote],
    logistics_options: List[LogisticsOption],
    urgency_level: str = "normal",
) -> List[dict]:
    """
    优化订单拆分策略

    当单一供应商无法满足需求时，提供拆分建议。

    Args:
        quantity: 总需求量
        supplier_quotes: 供应商报价列表
        logistics_options: 物流方案列表
        urgency_level: 紧急程度 (low/normal/high/urgent)

    Returns:
        拆分建议列表
    """
    if not supplier_quotes:
        return []

    # 按综合评分排序
    sorted_quotes = sorted(supplier_quotes, key=lambda x: x.total_score, reverse=True)

    # 紧急情况下优先选择交期短的供应商
    if urgency_level in ["high", "urgent"]:
        sorted_quotes = sorted(
            sorted_quotes, key=lambda x: x.lead_time_days
        )

    splits = []
    remaining_qty = quantity

    for quote in sorted_quotes:
        if remaining_qty <= 0:
            break

        # 计算该供应商的分配量
        if quote.moq <= remaining_qty:
            alloc_qty = remaining_qty
        else:
            continue  # 无法满足MOQ

        splits.append({
            "supplier_id": quote.supplier_id,
            "supplier_name": quote.supplier_name,
            "quantity": alloc_qty,
            "unit_price": quote.unit_price,
            "lead_time_days": quote.lead_time_days,
            "subtotal": alloc_qty * quote.unit_price,
        })

        remaining_qty -= alloc_qty

    return splits
