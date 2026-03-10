# 跨境电商供应链优化系统

基于LangGraph的多Agent供应链优化系统，展示状态管理、并行执行、条件路由和人工介入等核心能力。

## ✨ 特性

- 🔮 **智能需求预测**：基于历史销售数据和市场趋势进行预测
- 📦 **实时库存监控**：多仓库库存状态跟踪和补货建议
- 🏭 **供应商智能评估**：综合价格、质量、交期、可靠性评估
- 🚚 **物流方案优化**：海运/空运/快递多种方案对比
- 🤖 **AI辅助决策**：使用LLM进行复杂决策分析
- 👤 **人工审批流程**：高金额/高风险订单人工介入

## 📋 系统架构

```
┌──────────────┐    ┌──────────────┐
│ 需求预测      │───▶│ 库存检查      │
│ Agent       │    │ Agent       │
└──────────────┘    └──────────────┘
       │                   │
       │              ┌────┴────┐
       │              ▼         ▼
       │        ┌──────────┐ ┌──────────┐
       └───────▶│ 供应商评估 │ │物流规划  │
                │ Agent   │ │ Agent  │
                └──────────┘ └──────────┘
                     │         │
                     └────┬────┘
                          ▼
                   ┌──────────┐
                   │ 订单决策  │
                   │ Agent   │
                   └──────────┘
                          │
                          ▼
                   ┌──────────┐
                   │ 执行跟踪  │
                   └──────────┘
```

## 🚀 快速开始

### 安装依赖

```bash
cd supply_chain_agent
pip install -e .
```

或手动安装核心依赖：

```bash
pip install langgraph langchain-openai pydantic
```

### 运行演示

```bash
# 基本演示（无需LLM）
python -m supply_chain_agent.examples.run_demo

# 使用LLM的完整演示
export OPENAI_API_KEY='your-api-key'
python -m supply_chain_agent.examples.run_demo --with-llm

# 查看流程图
python -m supply_chain_agent.examples.run_demo --visualize
```

### 代码示例

```python
from supply_chain_agent.graph import run_supply_chain_optimization

# 运行供应链优化
result = run_supply_chain_optimization(
    product_sku="ELEC-001-USB-C-HUB",
    target_market="US",
    planning_horizon_days=90,
)

# 查看决策结果
decision = result["order_decision"]
print(f"行动: {decision.action}")
print(f"供应商: {decision.supplier_id}")
print(f"数量: {decision.order_quantity}")
print(f"总成本: ${decision.total_cost:,.2f}")
```

## 📁 项目结构

```
supply_chain_agent/
├── models/           # 数据模型和状态定义
│   ├── state.py     # SupplyChainState
│   └── schemas.py   # Pydantic模型
├── agents/           # Agent实现
│   ├── base.py      # 基类
│   ├── demand_forecast.py
│   ├── inventory_check.py
│   ├── supplier_eval.py
│   ├── logistics_planner.py
│   ├── order_decision.py
│   └── execution.py
├── tools/            # 工具函数
│   ├── database.py  # Mock数据库
│   ├── external_api.py
│   └── analytics.py
├── graph/            # LangGraph构建
│   ├── builder.py
│   └── router.py
├── utils/            # 工具模块
│   ├── config.py
│   └── logger.py
├── tests/            # 测试代码
├── examples/         # 示例代码
└── docs/             # 文档
```

## 🧪 测试

```bash
# 运行所有测试
pytest supply_chain_agent/tests/ -v

# 带覆盖率
pytest supply_chain_agent/tests/ --cov=supply_chain_agent
```

## 📚 文档

详细实现文档请参阅 [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md)，包含：

- 状态流转详解
- 调用逻辑关系
- LLM交互细节
- 测试与调试指南

## 🔧 配置

### 环境变量

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `OPENAI_API_KEY` | OpenAI API密钥 | - |
| `LLM_PROVIDER` | LLM提供商 | openai |
| `LLM_MODEL_NAME` | 模型名称 | gpt-4o |

### 支持的LLM

- **OpenAI**: GPT-4o, GPT-4-turbo
- **智谱AI**: GLM-4 (兼容OpenAI接口)

```python
# 使用智谱GLM
from supply_chain_agent.utils.config import set_config, AppConfig, LLMConfig

config = AppConfig(
    llm=LLMConfig(
        provider="zhipu",
        model_name="glm-4",
        api_key="your-zhipu-api-key",
        base_url="https://open.bigmodel.cn/api/paas/v4/",
    )
)
set_config(config)
```

## 🤝 LangGraph核心概念展示

本系统展示了LangGraph的以下核心能力：

### 1. 状态管理
```python
class SupplyChainState(TypedDict):
    product_sku: str
    demand_forecast: Optional[DemandForecast]
    # ... 状态字段
```

### 2. 条件路由
```python
graph.add_conditional_edges(
    "inventory_check",
    should_proceed_to_sourcing,
    {"proceed": "supplier_eval", "skip": "order_decision"}
)
```

### 3. 并行执行
```python
# 供应商评估和物流规划可并行
graph.add_edge("supplier_eval", "logistics_plan")
```

### 4. 人工介入
```python
from langgraph.types import interrupt

def human_approval_node(state):
    human_input = interrupt({"type": "approval_request"})
    return {"human_feedback": human_input}
```

## 📄 License

MIT License

## 🙏 致谢

- [LangGraph](https://github.com/langchain-ai/langgraph) - 强大的Agent编排框架
- [LangChain](https://github.com/langchain-ai/langchain) - LLM应用开发框架
