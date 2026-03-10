"""
LangGraph流程测试

测试完整的供应链优化流程。
"""

import pytest
from datetime import date
from unittest.mock import MagicMock, patch

from supply_chain_agent.models.state import create_initial_state, SupplyChainState
from supply_chain_agent.graph.router import (
    should_proceed_to_sourcing,
    requires_human_approval,
)
from supply_chain_agent.graph.builder import create_supply_chain_graph
from supply_chain_agent.models.schemas import (
    DemandForecast,
    InventoryStatus,
    OrderDecision,
)


class TestRouterFunctions:
    """路由函数测试"""

    def test_should_proceed_low_stock(self):
        """测试低库存时应该进入采购"""
        state = create_initial_state(
            product_sku="TEST-001",
            target_market="US",
        )
        state["inventory_status"] = InventoryStatus(
            product_sku="TEST-001",
            current_stock=100,
            in_transit=0,
            reserved=0,
            available=100,
            reorder_point=500,
            stock_status="low",
            recommendation="需要补货",
        )

        result = should_proceed_to_sourcing(state)
        assert result == "proceed"

    def test_should_proceed_out_of_stock(self):
        """测试缺货时应该进入采购"""
        state = create_initial_state(
            product_sku="TEST-001",
            target_market="US",
        )
        state["inventory_status"] = InventoryStatus(
            product_sku="TEST-001",
            current_stock=0,
            in_transit=0,
            reserved=0,
            available=0,
            reorder_point=500,
            stock_status="out_of_stock",
            recommendation="紧急补货",
        )

        result = should_proceed_to_sourcing(state)
        assert result == "proceed"

    def test_should_skip_sufficient_stock(self):
        """测试库存充足时应该跳过采购"""
        state = create_initial_state(
            product_sku="TEST-001",
            target_market="US",
        )
        state["inventory_status"] = InventoryStatus(
            product_sku="TEST-001",
            current_stock=5000,
            in_transit=0,
            reserved=100,
            available=4900,
            reorder_point=500,
            stock_status="sufficient",
            recommendation="库存充足",
        )

        result = should_proceed_to_sourcing(state)
        assert result == "skip"

    def test_should_proceed_demand_exceeds_stock(self):
        """测试需求大于库存时应该进入采购"""
        state = create_initial_state(
            product_sku="TEST-001",
            target_market="US",
        )
        state["inventory_status"] = InventoryStatus(
            product_sku="TEST-001",
            current_stock=500,
            in_transit=0,
            reserved=0,
            available=500,
            reorder_point=200,
            stock_status="sufficient",
            recommendation="库存充足",
        )
        state["demand_forecast"] = DemandForecast(
            product_sku="TEST-001",
            forecast_period=(date.today(), date.today()),
            predicted_quantity=1000,  # 需求大于库存
            confidence_level=0.8,
            reasoning="测试",
            key_factors=[],
        )

        result = should_proceed_to_sourcing(state)
        assert result == "proceed"

    def test_requires_approval_high_value(self):
        """测试高金额订单需要人工批准"""
        state = create_initial_state(
            product_sku="TEST-001",
            target_market="US",
        )
        state["order_decision"] = OrderDecision(
            action="proceed",
            supplier_id="SUP-001",
            order_quantity=1000,
            logistics_method="air",
            estimated_arrival=date.today(),
            total_cost=60000,  # 超过阈值
            expected_margin=0.3,
            risk_level="low",
            justification="测试",
        )

        result = requires_human_approval(state)
        assert result == "human_approve"

    def test_requires_approval_high_risk(self):
        """测试高风险订单需要人工批准"""
        state = create_initial_state(
            product_sku="TEST-001",
            target_market="US",
        )
        state["order_decision"] = OrderDecision(
            action="proceed",
            supplier_id="SUP-001",
            order_quantity=100,
            logistics_method="sea",
            estimated_arrival=date.today(),
            total_cost=5000,
            expected_margin=0.3,
            risk_level="high",  # 高风险
            justification="测试",
        )

        result = requires_human_approval(state)
        assert result == "human_approve"

    def test_auto_approve_normal_order(self):
        """测试普通订单自动批准"""
        state = create_initial_state(
            product_sku="TEST-001",
            target_market="US",
        )
        state["order_decision"] = OrderDecision(
            action="proceed",
            supplier_id="SUP-001",
            order_quantity=100,
            logistics_method="air",
            estimated_arrival=date.today(),
            total_cost=5000,  # 低于阈值
            expected_margin=0.3,
            risk_level="low",  # 低风险
            justification="测试",
        )

        result = requires_human_approval(state)
        assert result == "auto_approve"


class TestGraphBuilder:
    """流程图构建测试"""

    def test_create_graph(self):
        """测试创建流程图"""
        graph = create_supply_chain_graph()

        # 验证图已创建
        assert graph is not None

    def test_graph_execution_basic(self):
        """测试基本流程执行"""
        # Mock LLM
        mock_llm = MagicMock()

        # 创建图
        graph = create_supply_chain_graph(llm=mock_llm)

        # 创建初始状态
        initial_state = create_initial_state(
            product_sku="ELEC-001-USB-C-HUB",
            target_market="US",
            planning_horizon_days=90,
        )

        # 执行图
        result = graph.invoke(initial_state)

        # 验证结果
        assert result is not None
        assert "current_step" in result
        assert result.get("demand_forecast_status") == "completed"
        assert result.get("inventory_status_status") == "completed"

    def test_graph_execution_path(self):
        """测试执行路径记录"""
        mock_llm = MagicMock()
        graph = create_supply_chain_graph(llm=mock_llm)

        initial_state = create_initial_state(
            product_sku="ELEC-001-USB-C-HUB",
            target_market="US",
        )

        result = graph.invoke(initial_state)

        # 验证执行路径
        execution_path = result.get("execution_path", [])
        assert len(execution_path) > 0
        assert "demand_forecast" in execution_path


class TestStateManagement:
    """状态管理测试"""

    def test_create_initial_state(self):
        """测试创建初始状态"""
        state = create_initial_state(
            product_sku="TEST-001",
            target_market="US",
            planning_horizon_days=60,
        )

        assert state["product_sku"] == "TEST-001"
        assert state["target_market"] == "US"
        assert state["planning_horizon_days"] == 60
        assert state["demand_forecast_status"] == "pending"
        assert state["inventory_status_status"] == "pending"
        assert state["current_step"] == "start"

    def test_state_immutability(self):
        """测试状态不可变性（LangGraph特性）"""
        state1 = create_initial_state(
            product_sku="TEST-001",
            target_market="US",
        )

        # 修改返回的字典不应该影响原始状态
        state1_copy = dict(state1)
        state1_copy["product_sku"] = "MODIFIED"

        assert state1["product_sku"] == "TEST-001"


class TestIntegration:
    """集成测试"""

    @pytest.fixture
    def mock_llm(self):
        """创建Mock LLM"""
        llm = MagicMock()

        # 模拟结构化输出
        def mock_structured_output(schema):
            mock_chain = MagicMock()

            def mock_invoke(messages):
                # 根据schema返回适当的mock数据
                if hasattr(schema, "__name__"):
                    name = schema.__name__
                else:
                    name = str(schema)

                if "DemandForecast" in name or "forecast" in name.lower():
                    return MagicMock(
                        predicted_quantity=1500,
                        confidence_level=0.85,
                        reasoning="基于历史数据",
                        key_factors=["季节性", "市场趋势"],
                    )
                elif "Supplier" in name:
                    return MagicMock(
                        recommended_supplier_id="SUP-001",
                        reasoning="综合评分最高",
                        risk_notes=[],
                    )
                elif "Logistics" in name:
                    return MagicMock(
                        recommended_method="air",
                        reasoning="时效成本平衡",
                        considerations=[],
                    )
                elif "Decision" in name:
                    return MagicMock(
                        action="proceed",
                        supplier_id="SUP-001",
                        order_quantity=500,
                        logistics_method="air",
                        reasoning="最优方案",
                        risk_assessment="medium",
                    )
                else:
                    return MagicMock()

            mock_chain.invoke = mock_invoke
            return mock_chain

        llm.with_structured_output = mock_structured_output
        return llm

    def test_full_workflow(self, mock_llm):
        """测试完整工作流程"""
        graph = create_supply_chain_graph(llm=mock_llm)

        initial_state = create_initial_state(
            product_sku="ELEC-001-USB-C-HUB",
            target_market="US",
            planning_horizon_days=90,
        )

        result = graph.invoke(initial_state)

        # 验证所有阶段都已完成
        assert result.get("demand_forecast_status") == "completed"
        assert result.get("inventory_status_status") == "completed"

        # 验证最终结果
        assert result.get("execution_result") is not None

    def test_workflow_with_hold(self, mock_llm):
        """测试库存充足时的hold工作流"""
        graph = create_supply_chain_graph(llm=mock_llm)

        # 使用库存充足的产品
        initial_state = create_initial_state(
            product_sku="ELEC-002-WIRELESS-CHARGER",  # 这个产品库存较高
            target_market="US",
        )

        result = graph.invoke(initial_state)

        # 验证流程完成
        assert result is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
