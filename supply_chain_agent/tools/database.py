"""
Mock数据库模块

提供模拟的产品、库存、销售历史等数据访问。
"""

from datetime import date, timedelta
from typing import Dict, List, Optional

from supply_chain_agent.models.schemas import (
    HistoricalSales,
    InventoryStatus,
    MarketTrend,
    ProductInfo,
    WarehouseStock,
)


class MockDatabase:
    """
    Mock数据库类

    模拟真实的数据库访问，提供产品信息、库存数据、销售历史等。
    """

    def __init__(self):
        # 产品信息表
        self._products: Dict[str, ProductInfo] = {
            "ELEC-001-USB-C-HUB": ProductInfo(
                sku="ELEC-001-USB-C-HUB",
                name="USB-C 7-in-1 Hub",
                category="3C Accessories",
                unit_cost=15.50,
                weight_kg=0.25,
                volume_cbm=0.001,
                hs_code="8471.80.00",
            ),
            "ELEC-002-WIRELESS-CHARGER": ProductInfo(
                sku="ELEC-002-WIRELESS-CHARGER",
                name="Wireless Charging Pad 15W",
                category="3C Accessories",
                unit_cost=12.00,
                weight_kg=0.15,
                volume_cbm=0.0005,
                hs_code="8504.40.00",
            ),
            "ELEC-003-BLUETOOTH-EARPHONE": ProductInfo(
                sku="ELEC-003-BLUETOOTH-EARPHONE",
                name="Bluetooth Earphone Pro",
                category="Audio",
                unit_cost=45.00,
                weight_kg=0.08,
                volume_cbm=0.0002,
                hs_code="8518.30.00",
            ),
        }

        # 各仓库库存
        self._inventory: Dict[str, List[WarehouseStock]] = {
            "ELEC-001-USB-C-HUB": [
                WarehouseStock(
                    warehouse_id="WH-CN-01",
                    warehouse_name="Shenzhen Warehouse",
                    location="CN",
                    current_stock=500,
                    in_transit=200,
                    reserved=100,
                ),
                WarehouseStock(
                    warehouse_id="WH-US-01",
                    warehouse_name="Los Angeles Warehouse",
                    location="US",
                    current_stock=150,
                    in_transit=0,
                    reserved=50,
                ),
                WarehouseStock(
                    warehouse_id="WH-EU-01",
                    warehouse_name="Rotterdam Warehouse",
                    location="EU",
                    current_stock=80,
                    in_transit=50,
                    reserved=30,
                ),
            ],
            "ELEC-002-WIRELESS-CHARGER": [
                WarehouseStock(
                    warehouse_id="WH-CN-01",
                    warehouse_name="Shenzhen Warehouse",
                    location="CN",
                    current_stock=1000,
                    in_transit=0,
                    reserved=200,
                ),
                WarehouseStock(
                    warehouse_id="WH-US-01",
                    warehouse_name="Los Angeles Warehouse",
                    location="US",
                    current_stock=300,
                    in_transit=100,
                    reserved=50,
                ),
            ],
            "ELEC-003-BLUETOOTH-EARPHONE": [
                WarehouseStock(
                    warehouse_id="WH-CN-01",
                    warehouse_name="Shenzhen Warehouse",
                    location="CN",
                    current_stock=50,
                    in_transit=0,
                    reserved=20,
                ),
            ],
        }

        # 销售历史数据 (最近90天)
        self._generate_sales_history()

        # 补货点配置
        self._reorder_points: Dict[str, int] = {
            "ELEC-001-USB-C-HUB": 500,
            "ELEC-002-WIRELESS-CHARGER": 400,
            "ELEC-003-BLUETOOTH-EARPHONE": 200,
        }

    def _generate_sales_history(self) -> None:
        """生成模拟销售历史数据"""
        self._sales_history: Dict[str, List[HistoricalSales]] = {}

        base_date = date.today()

        for sku in self._products:
            sales = []
            for i in range(90):
                sales_date = base_date - timedelta(days=90 - i)
                # 模拟销售波动
                import random

                random.seed(hash(sku) + i)  # 可复现的随机数
                base_qty = random.randint(10, 50)
                # 周末销量更高
                if sales_date.weekday() >= 5:
                    base_qty = int(base_qty * 1.3)
                # 最近两周有上升趋势
                if i > 75:
                    base_qty = int(base_qty * 1.2)

                sales.append(
                    HistoricalSales(
                        date=sales_date,
                        quantity=base_qty,
                        revenue=base_qty * self._products[sku].unit_cost * 1.8,
                        region=random.choice(["US", "EU", "SEA"]),
                    )
                )
            self._sales_history[sku] = sales

    def get_product_info(self, sku: str) -> Optional[ProductInfo]:
        """
        获取产品信息

        Args:
            sku: 产品SKU

        Returns:
            产品信息，如果不存在返回None
        """
        return self._products.get(sku)

    def get_inventory_status(
        self,
        sku: str,
        predicted_demand: int = 0,
    ) -> InventoryStatus:
        """
        获取库存状态

        Args:
            sku: 产品SKU
            predicted_demand: 预测需求量

        Returns:
            库存状态对象
        """
        warehouse_stocks = self._inventory.get(sku, [])

        # 计算总量
        total_stock = sum(ws.current_stock for ws in warehouse_stocks)
        total_in_transit = sum(ws.in_transit for ws in warehouse_stocks)
        total_reserved = sum(ws.reserved for ws in warehouse_stocks)
        available = total_stock - total_reserved

        # 判断库存状态
        reorder_point = self._reorder_points.get(sku, 100)

        if available <= 0:
            stock_status = "out_of_stock"
            recommendation = "紧急补货：库存已耗尽，需要立即下单"
        elif available < reorder_point:
            stock_status = "low"
            recommendation = f"建议补货：可用库存({available})低于补货点({reorder_point})"
        else:
            stock_status = "sufficient"
            recommendation = "库存充足，无需补货"

        # 计算可售天数
        if predicted_demand > 0:
            daily_demand = predicted_demand / 30  # 假设30天周期
            days_of_stock = available / daily_demand if daily_demand > 0 else 999
        else:
            days_of_stock = None

        return InventoryStatus(
            product_sku=sku,
            current_stock=total_stock,
            in_transit=total_in_transit,
            reserved=total_reserved,
            available=available,
            reorder_point=reorder_point,
            stock_status=stock_status,
            recommendation=recommendation,
            warehouse_breakdown=warehouse_stocks,
            days_of_stock=days_of_stock,
        )

    def get_sales_history(
        self,
        sku: str,
        days: int = 90,
        region: Optional[str] = None,
    ) -> List[HistoricalSales]:
        """
        获取销售历史

        Args:
            sku: 产品SKU
            days: 查询天数
            region: 区域筛选(可选)

        Returns:
            销售历史列表
        """
        history = self._sales_history.get(sku, [])[-days:]
        if region:
            history = [s for s in history if s.region == region]
        return history

    def get_market_trend(self, category: str) -> MarketTrend:
        """
        获取市场趋势

        Args:
            category: 产品类别

        Returns:
            市场趋势数据
        """
        # 模拟市场趋势数据
        trends = {
            "3C Accessories": MarketTrend(
                category=category,
                trend_direction="rising",
                growth_rate=15.5,
                seasonal_factor=1.2,  # 即将进入旺季
                competitor_activity="主要竞争对手正在扩充产品线",
            ),
            "Audio": MarketTrend(
                category=category,
                trend_direction="stable",
                growth_rate=5.0,
                seasonal_factor=1.0,
                competitor_activity="市场价格竞争激烈",
            ),
        }
        return trends.get(
            category,
            MarketTrend(
                category=category,
                trend_direction="stable",
                growth_rate=0,
                seasonal_factor=1.0,
            ),
        )

    def list_all_products(self) -> List[ProductInfo]:
        """列出所有产品"""
        return list(self._products.values())


# 全局数据库实例
_db: Optional[MockDatabase] = None


def get_database() -> MockDatabase:
    """获取全局数据库实例"""
    global _db
    if _db is None:
        _db = MockDatabase()
    return _db
