"""
Agent单元测试

测试各个Agent的基本功能。
"""

import pytest
from datetime import date, timedelta
from unittest.mock import MagicMock, patch

from supply_chain_agent.models.state import create_initial_state
from supply_chain_agent.models.schemas import (
    DemandForecast,
    InventoryStatus,
    ProductInfo,
    SupplierQuote,
    LogisticsOption,
    OrderDecision,
)
from supply_chain_agent.agents.demand_forecast import DemandForecastAgent
from supply_chain_agent.agents.inventory_check import InventoryCheckAgent
from supply_chain_agent.agents.supplier_eval import SupplierEvalAgent
from supply_chain_agent.agents.logistics_planner import LogisticsPlannerAgent
from supply_chain_agent.agents.order_decision import OrderDecisionAgent
from supply_chain_agent.agents.execution import ExecutionAgent


class TestDemandForecastAgent:
    """需求预测Agent测试"""

    @pytest.fixture
    def agent(self):
        """创建Agent实例"""
        # Mock LLM - 模拟返回 JSON 字符串
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = '''{"predicted_quantity": 1500, "confidence_level": 0.85, "reasoning": "基于历史数据的趋势预测", "key_factors": ["季节性增长", "市场趋势上升"]}'''
        mock_llm.invoke.return_value = mock_response
        return DemandForecastAgent(llm=mock_llm)

    @pytest.fixture
    def state(self):
        """创建初始状态"""
        return create_initial_state(
            product_sku="ELEC-001-USB-C-HUB",
            target_market="US",
            planning_horizon_days=90,
        )

    def test_agent_initialization(self, agent):
        """测试Agent初始化"""
        assert agent.name == "demand_forecast"
        assert agent.system_prompt is not None

    def test_agent_execution(self, agent, state):
        """测试Agent执行"""
        result = agent(state)

        assert "demand_forecast" in result
        assert result["demand_forecast_status"] == "completed"
        assert result["demand_forecast"].predicted_quantity == 1500

    def test_agent_with_invalid_sku(self, agent):
        """测试无效SKU"""
        state = create_initial_state(
            product_sku="INVALID-SKU",
            target_market="US",
        )
        result = agent(state)

        assert result["demand_forecast_status"] == "failed"


class TestInventoryCheckAgent:
    """库存检查Agent测试"""

    @pytest.fixture
    def agent(self):
        """创建Agent实例"""
        return InventoryCheckAgent()

    @pytest.fixture
    def state_with_forecast(self):
        """创建带有需求预测的状态"""
        state = create_initial_state(
            product_sku="ELEC-001-USB-C-HUB",
            target_market="US",
        )
        state["demand_forecast"] = DemandForecast(
            product_sku="ELEC-001-USB-C-HUB",
            forecast_period=(date.today(), date.today() + timedelta(days=90)),
            predicted_quantity=1500,
            confidence_level=0.85,
            reasoning="测试预测",
            key_factors=["测试"],
        )
        return state

    def test_agent_initialization(self, agent):
        """测试Agent初始化"""
        assert agent.name == "inventory_check"

    def test_agent_execution(self, agent, state_with_forecast):
        """测试Agent执行"""
        result = agent(state_with_forecast)

        assert "inventory_status" in result
        assert result["inventory_status_status"] == "completed"
        assert result["inventory_status"].stock_status in [
            "sufficient",
            "low",
            "out_of_stock",
        ]


class TestSupplierEvalAgent:
    """供应商评估Agent测试"""

    @pytest.fixture
    def agent(self):
        """创建Agent实例"""
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value.invoke.return_value = MagicMock(
            recommended_supplier_id="SUP-001",
            reasoning="综合评分最高",
            risk_notes=[],
        )
        return SupplierEvalAgent(llm=mock_llm)

    @pytest.fixture
    def state_with_demand_and_inventory(self):
        """创建完整状态"""
        state = create_initial_state(
            product_sku="ELEC-001-USB-C-HUB",
            target_market="US",
        )
        state["demand_forecast"] = DemandForecast(
            product_sku="ELEC-001-USB-C-HUB",
            forecast_period=(date.today(), date.today() + timedelta(days=90)),
            predicted_quantity=1500,
            confidence_level=0.85,
            reasoning="测试",
            key_factors=[],
        )
        state["inventory_status"] = InventoryStatus(
            product_sku="ELEC-001-USB-C-HUB",
            current_stock=500,
            in_transit=100,
            reserved=50,
            available=450,
            reorder_point=500,
            stock_status="low",
            recommendation="需要补货",
        )
        return state

    def test_agent_initialization(self, agent):
        """测试Agent初始化"""
        assert agent.name == "supplier_eval"

    def test_agent_execution(self, agent, state_with_demand_and_inventory):
        """测试Agent执行"""
        result = agent(state_with_demand_and_inventory)

        assert "supplier_quotes" in result
        assert result["supplier_eval_status"] == "completed"
        assert len(result["supplier_quotes"]) > 0


class TestLogisticsPlannerAgent:
    """物流规划Agent测试"""

    @pytest.fixture
    def agent(self):
        """创建Agent实例"""
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value.invoke.return_value = MagicMock(
            recommended_method="air",
            reasoning="时效和成本平衡",
            considerations=[],
        )
        return LogisticsPlannerAgent(llm=mock_llm)

    @pytest.fixture
    def state_with_product(self):
        """创建带产品信息的状态"""
        state = create_initial_state(
            product_sku="ELEC-001-USB-C-HUB",
            target_market="US",
        )
        state["product_info"] = ProductInfo(
            sku="ELEC-001-USB-C-HUB",
            name="USB-C Hub",
            category="3C Accessories",
            unit_cost=15.50,
            weight_kg=0.25,
        )
        return state

    def test_agent_initialization(self, agent):
        """测试Agent初始化"""
        assert agent.name == "logistics_planner"

    def test_agent_execution(self, agent, state_with_product):
        """测试Agent执行"""
        result = agent(state_with_product)

        assert "logistics_options" in result
        assert result["logistics_planner_status"] == "completed"
        assert len(result["logistics_options"]) == 3  # sea, air, express


class TestOrderDecisionAgent:
    """订单决策Agent测试"""

    @pytest.fixture
    def agent(self):
        """创建Agent实例"""
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value.invoke.return_value = MagicMock(
            action="proceed",
            supplier_id="SUP-001",
            order_quantity=500,
            logistics_method="air",
            reasoning="成本效益最优",
            risk_assessment="medium",
        )
        return OrderDecisionAgent(llm=mock_llm)

    @pytest.fixture
    def complete_state(self):
        """创建完整状态"""
        state = create_initial_state(
            product_sku="ELEC-001-USB-C-HUB",
            target_market="US",
        )
        state["product_info"] = ProductInfo(
            sku="ELEC-001-USB-C-HUB",
            name="USB-C Hub",
            category="3C Accessories",
            unit_cost=15.50,
            weight_kg=0.25,
        )
        state["demand_forecast"] = DemandForecast(
            product_sku="ELEC-001-USB-C-HUB",
            forecast_period=(date.today(), date.today() + timedelta(days=90)),
            predicted_quantity=1500,
            confidence_level=0.85,
            reasoning="测试",
            key_factors=[],
        )
        state["inventory_status"] = InventoryStatus(
            product_sku="ELEC-001-USB-C-HUB",
            current_stock=500,
            in_transit=100,
            reserved=50,
            available=450,
            reorder_point=500,
            stock_status="low",
            recommendation="需要补货",
        )
        state["supplier_quotes"] = [
            SupplierQuote(
                supplier_id="SUP-001",
                supplier_name="Test Supplier",
                moq=100,
                unit_price=16.50,
                lead_time_days=14,
                payment_terms="30% deposit",
                quality_score=92,
                reliability_score=88,
                total_score=90,
            )
        ]
        state["logistics_options"] = [
            LogisticsOption(
                provider="DHL",
                method="air",
                transit_time_days=7,
                cost_per_kg=5.5,
                total_cost=687.50,
                reliability=0.92,
                carbon_footprint_kg=62.5,
            )
        ]
        return state

    def test_agent_initialization(self, agent):
        """测试Agent初始化"""
        assert agent.name == "order_decision"

    def test_agent_execution(self, agent, complete_state):
        """测试Agent执行"""
        result = agent(complete_state)

        assert "order_decision" in result
        assert result["order_decision"].action in ["proceed", "hold", "split"]

    def test_hold_when_stock_sufficient(self, agent):
        """测试库存充足时的hold决策"""
        state = create_initial_state(
            product_sku="ELEC-001-USB-C-HUB",
            target_market="US",
        )
        state["inventory_status"] = InventoryStatus(
            product_sku="ELEC-001-USB-C-HUB",
            current_stock=5000,
            in_transit=0,
            reserved=100,
            available=4900,
            reorder_point=500,
            stock_status="sufficient",
            recommendation="库存充足",
        )

        result = agent(state)
        assert result["order_decision"].action == "hold"


class TestExecutionAgent:
    """执行Agent测试"""

    @pytest.fixture
    def agent(self):
        """创建Agent实例"""
        return ExecutionAgent()

    @pytest.fixture
    def state_with_decision(self):
        """创建带决策的状态"""
        state = create_initial_state(
            product_sku="ELEC-001-USB-C-HUB",
            target_market="US",
        )
        state["order_decision"] = OrderDecision(
            action="proceed",
            supplier_id="SUP-001",
            supplier_name="Test Supplier",
            order_quantity=500,
            logistics_method="air",
            logistics_provider="DHL",
            estimated_arrival=date.today() + timedelta(days=21),
            total_cost=8500,
            expected_margin=0.35,
            risk_level="medium",
            justification="测试决策",
        )
        return state

    def test_agent_initialization(self, agent):
        """测试Agent初始化"""
        assert agent.name == "execution"

    def test_agent_execution(self, agent, state_with_decision):
        """测试Agent执行"""
        result = agent(state_with_decision)

        assert "execution_result" in result
        assert result["execution_result"].status == "created"
        assert result["execution_result"].order_id != ""


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
