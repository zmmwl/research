"""
Mock外部API模块

提供模拟的供应商报价和物流服务API。
"""

from datetime import date, timedelta
from typing import Dict, List, Optional
import random

from supply_chain_agent.models.schemas import (
    LogisticsOption,
    SupplierQuote,
)


class SupplierAPI:
    """
    供应商API模拟类

    模拟与供应商系统交互，获取报价和历史表现数据。
    """

    def __init__(self):
        # 供应商信息
        self._suppliers = {
            "SUP-001": {
                "name": "Shenzhen Tech Co., Ltd.",
                "location": "Shenzhen, China",
                "certification": ["ISO 9001", "CE", "FCC"],
                "base_quality_score": 92,
                "base_reliability_score": 88,
            },
            "SUP-002": {
                "name": "Dongguan Electronics Factory",
                "location": "Dongguan, China",
                "certification": ["ISO 9001", "RoHS"],
                "base_quality_score": 85,
                "base_reliability_score": 90,
            },
            "SUP-003": {
                "name": "Guangzhou Digital Trading",
                "location": "Guangzhou, China",
                "certification": ["CE", "FCC"],
                "base_quality_score": 78,
                "base_reliability_score": 75,
            },
        }

        # 产品-供应商映射
        self._product_suppliers: Dict[str, List[str]] = {
            "ELEC-001-USB-C-HUB": ["SUP-001", "SUP-002", "SUP-003"],
            "ELEC-002-WIRELESS-CHARGER": ["SUP-001", "SUP-002"],
            "ELEC-003-BLUETOOTH-EARPHONE": ["SUP-002", "SUP-003"],
        }

    def get_supplier_quotes(
        self,
        sku: str,
        quantity: int,
    ) -> List[SupplierQuote]:
        """
        获取供应商报价

        Args:
            sku: 产品SKU
            quantity: 订购数量

        Returns:
            供应商报价列表
        """
        supplier_ids = self._product_suppliers.get(sku, [])
        quotes = []

        for supplier_id in supplier_ids:
            supplier_info = self._suppliers[supplier_id]

            # 模拟价格计算
            base_price = self._get_base_price(sku, supplier_id)

            # 批量折扣
            if quantity >= 1000:
                price = base_price * 0.85
            elif quantity >= 500:
                price = base_price * 0.90
            elif quantity >= 100:
                price = base_price * 0.95
            else:
                price = base_price

            # MOQ
            moq = self._get_moq(supplier_id)

            # 交货周期
            lead_time = self._get_lead_time(supplier_id, quantity)

            # 计算综合评分
            quality_score = supplier_info["base_quality_score"]
            reliability_score = supplier_info["base_reliability_score"]

            # 价格竞争力评分 (价格越低分越高)
            price_score = max(0, 100 - (price - 10) * 5)

            # 综合评分 (加权平均)
            total_score = (
                quality_score * 0.3
                + reliability_score * 0.3
                + price_score * 0.4
            )

            quote = SupplierQuote(
                supplier_id=supplier_id,
                supplier_name=supplier_info["name"],
                moq=moq,
                unit_price=round(price, 2),
                lead_time_days=lead_time,
                payment_terms="30% deposit, 70% before shipment",
                quality_score=quality_score,
                reliability_score=reliability_score,
                total_score=round(total_score, 1),
                location=supplier_info["location"],
                certification=supplier_info["certification"],
            )
            quotes.append(quote)

        # 按综合评分排序
        quotes.sort(key=lambda x: x.total_score, reverse=True)
        return quotes

    def _get_base_price(self, sku: str, supplier_id: str) -> float:
        """获取基础价格"""
        # 不同供应商有不同的价格
        price_map = {
            ("ELEC-001-USB-C-HUB", "SUP-001"): 16.50,
            ("ELEC-001-USB-C-HUB", "SUP-002"): 15.80,
            ("ELEC-001-USB-C-HUB", "SUP-003"): 14.50,
            ("ELEC-002-WIRELESS-CHARGER", "SUP-001"): 13.00,
            ("ELEC-002-WIRELESS-CHARGER", "SUP-002"): 12.50,
            ("ELEC-003-BLUETOOTH-EARPHONE", "SUP-002"): 48.00,
            ("ELEC-003-BLUETOOTH-EARPHONE", "SUP-003"): 42.00,
        }
        return price_map.get((sku, supplier_id), 20.0)

    def _get_moq(self, supplier_id: str) -> int:
        """获取最小起订量"""
        moq_map = {
            "SUP-001": 100,
            "SUP-002": 50,
            "SUP-003": 200,
        }
        return moq_map.get(supplier_id, 100)

    def _get_lead_time(self, supplier_id: str, quantity: int) -> int:
        """获取交货周期"""
        base_lead_time = {
            "SUP-001": 14,
            "SUP-002": 21,
            "SUP-003": 10,
        }
        lead_time = base_lead_time.get(supplier_id, 14)

        # 大订单需要更长时间
        if quantity > 2000:
            lead_time += 7
        elif quantity > 1000:
            lead_time += 3

        return lead_time

    def get_supplier_history(self, supplier_id: str) -> Dict:
        """
        获取供应商历史表现

        Args:
            supplier_id: 供应商ID

        Returns:
            历史表现数据
        """
        # 模拟历史数据
        random.seed(hash(supplier_id))
        return {
            "total_orders": random.randint(50, 200),
            "on_time_rate": random.uniform(0.85, 0.98),
            "quality_issue_rate": random.uniform(0.01, 0.05),
            "average_lead_time_variance": random.uniform(1, 5),
        }


class LogisticsAPI:
    """
    物流API模拟类

    模拟与物流服务商系统交互，获取运费和时效信息。
    """

    def __init__(self):
        # 物流服务商配置
        self._providers = {
            "sea": {
                "name": "COSCO Shipping",
                "cost_per_kg": 1.5,
                "base_transit_days": 35,
                "reliability": 0.85,
                "carbon_per_kg": 0.015,
            },
            "air": {
                "name": "DHL Global Forwarding",
                "cost_per_kg": 5.5,
                "base_transit_days": 7,
                "reliability": 0.92,
                "carbon_per_kg": 0.5,
            },
            "express": {
                "name": "FedEx International",
                "cost_per_kg": 12.0,
                "base_transit_days": 3,
                "reliability": 0.98,
                "carbon_per_kg": 0.8,
            },
        }

        # 目的地附加天数 (清关等)
        self._destination_addon = {
            "US": 3,
            "EU": 4,
            "SEA": 2,
        }

    def get_logistics_options(
        self,
        target_market: str,
        weight_kg: float,
        volume_cbm: Optional[float] = None,
    ) -> List[LogisticsOption]:
        """
        获取物流方案

        Args:
            target_market: 目标市场 (US/EU/SEA)
            weight_kg: 货物总重量(公斤)
            volume_cbm: 货物总体积(立方米)

        Returns:
            物流方案列表
        """
        options = []
        destination_days = self._destination_addon.get(target_market, 3)

        for method, config in self._providers.items():
            # 计算总成本
            # 海运按体积重计算 (1CBM = 167kg)
            if method == "sea" and volume_cbm:
                chargeable_weight = max(weight_kg, volume_cbm * 167)
            else:
                chargeable_weight = weight_kg

            base_cost = chargeable_weight * config["cost_per_kg"]

            # 保险费用 (货值的0.5%)
            insurance_cost = base_cost * 0.05

            total_cost = base_cost + insurance_cost

            # 运输时间
            transit_days = config["base_transit_days"] + destination_days

            option = LogisticsOption(
                provider=config["name"],
                method=method,  # type: ignore
                transit_time_days=transit_days,
                cost_per_kg=config["cost_per_kg"],
                total_cost=round(total_cost, 2),
                reliability=config["reliability"],
                carbon_footprint_kg=round(
                    chargeable_weight * config["carbon_per_kg"], 2
                ),
                insurance_cost=round(insurance_cost, 2),
                customs_clearance_days=destination_days,
            )
            options.append(option)

        # 按成本排序
        options.sort(key=lambda x: x.total_cost)
        return options

    def get_tracking_info(self, tracking_number: str) -> Dict:
        """
        获取物流追踪信息

        Args:
            tracking_number: 追踪号

        Returns:
            追踪信息
        """
        # 模拟追踪数据
        return {
            "tracking_number": tracking_number,
            "status": "In Transit",
            "current_location": "Hong Kong Sorting Center",
            "estimated_delivery": (date.today() + timedelta(days=5)).isoformat(),
            "history": [
                {
                    "date": (date.today() - timedelta(days=2)).isoformat(),
                    "event": "Shipment picked up",
                    "location": "Shenzhen",
                },
                {
                    "date": (date.today() - timedelta(days=1)).isoformat(),
                    "event": "Arrived at sorting center",
                    "location": "Hong Kong",
                },
            ],
        }


# 全局API实例
_supplier_api: Optional[SupplierAPI] = None
_logistics_api: Optional[LogisticsAPI] = None


def get_supplier_api() -> SupplierAPI:
    """获取供应商API实例"""
    global _supplier_api
    if _supplier_api is None:
        _supplier_api = SupplierAPI()
    return _supplier_api


def get_logistics_api() -> LogisticsAPI:
    """获取物流API实例"""
    global _logistics_api
    if _logistics_api is None:
        _logistics_api = LogisticsAPI()
    return _logistics_api
