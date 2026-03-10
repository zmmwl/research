# 跨境电商供应链优化系统 - 实现文档

## 目录

1. [项目概述](#1-项目概述)
2. [代码结构详解](#2-代码结构详解)
3. [状态流转详解](#3-状态流转详解)
4. [调用逻辑关系](#4-调用逻辑关系)
5. [LLM交互细节](#5-llm交互细节)
6. [测试与运行](#6-测试与运行)

---

## 1. 项目概述

### 1.1 系统目标

本系统是一个基于LangGraph的跨境电商供应链优化系统，旨在解决以下业务痛点：

- **需求预测不准**：通过分析历史销售数据和市场趋势，提高预测准确性
- **供应商选择困难**：综合评估价格、交期、质量等因素，推荐最优供应商
- **物流方案复杂**：自动计算多种物流方案的成本和时效
- **决策缺乏全局视角**：整合所有信息，做出全局最优决策

### 1.2 技术选型理由

| 技术 | 选型 | 理由 |
|------|------|------|
| 核心框架 | LangGraph | 原生支持状态管理、并行执行、人工介入 |
| 状态管理 | TypedDict + Pydantic | 类型安全，易于序列化和验证 |
| LLM | OpenAI GPT-4o | 支持structured output，function calling |
| 向量检索 | 可选ChromaDB | 用于历史记录检索（未实现） |

### 1.3 核心特性

1. **状态管理**：使用TypedDict定义全局状态，在各Agent间流转
2. **并行执行**：供应商评估和物流规划可同时进行
3. **条件路由**：根据库存状态和订单金额动态选择执行路径
4. **人工介入**：高金额或高风险订单需要人工审批

---

## 2. 代码结构详解

### 2.1 完整目录树

```
supply_chain_agent/
├── __init__.py                 # 包入口
├── models/                     # 数据模型
│   ├── __init__.py
│   ├── state.py               # SupplyChainState定义
│   └── schemas.py             # Pydantic数据模型
├── agents/                     # Agent实现
│   ├── __init__.py
│   ├── base.py                # BaseAgent抽象类
│   ├── demand_forecast.py     # 需求预测Agent
│   ├── inventory_check.py     # 库存检查Agent
│   ├── supplier_eval.py       # 供应商评估Agent
│   ├── logistics_planner.py   # 物流规划Agent
│   ├── order_decision.py      # 订单决策Agent
│   └── execution.py           # 执行Agent
├── tools/                      # 工具函数
│   ├── __init__.py
│   ├── database.py            # Mock数据库
│   ├── external_api.py        # Mock外部API
│   └── analytics.py           # 分析计算工具
├── graph/                      # LangGraph构建
│   ├── __init__.py
│   ├── builder.py             # 图构建逻辑
│   └── router.py              # 条件路由函数
├── utils/                      # 工具模块
│   ├── __init__.py
│   ├── config.py              # 配置管理
│   └── logger.py              # 日志工具
├── tests/                      # 测试代码
│   ├── __init__.py
│   ├── test_agents.py         # Agent测试
│   └── test_graph.py          # 流程测试
├── examples/                   # 示例代码
│   └── run_demo.py            # 运行演示
└── docs/                       # 文档
    └── IMPLEMENTATION.md      # 本文档
```

### 2.2 模块职责说明

#### models/state.py - 状态定义

```python
class SupplyChainState(TypedDict):
    """供应链优化系统的全局状态"""

    # 输入字段
    product_sku: str
    target_market: str
    planning_horizon_days: int

    # 中间状态
    product_info: Optional[ProductInfo]
    demand_forecast: Optional[DemandForecast]
    inventory_status: Optional[InventoryStatus]
    supplier_quotes: Optional[List[SupplierQuote]]
    logistics_options: Optional[List[LogisticsOption]]

    # 决策阶段
    order_decision: Optional[OrderDecision]
    execution_result: Optional[ExecutionResult]

    # 系统状态
    current_step: str
    error_message: Optional[str]
    human_input_required: bool
```

#### agents/base.py - Agent基类

```python
class BaseAgent(ABC):
    """所有Agent的基类"""

    def __init__(self, name: str, llm: Optional[BaseChatModel] = None):
        self.name = name
        self._llm = llm

    def __call__(self, state: SupplyChainState) -> Dict[str, Any]:
        """使Agent可调用，符合LangGraph节点要求"""
        return self.run(state)

    @abstractmethod
    def run(self, state: SupplyChainState) -> Dict[str, Any]:
        """执行Agent逻辑，返回状态更新字典"""
        pass
```

#### graph/builder.py - 图构建

```python
def create_supply_chain_graph(llm=None, checkpointer=None) -> StateGraph:
    """创建供应链优化流程图"""
    graph = StateGraph(SupplyChainState)

    # 添加节点
    graph.add_node("demand_forecast", DemandForecastAgent(llm))
    graph.add_node("inventory_check", InventoryCheckAgent(llm))
    # ...

    # 添加边和条件路由
    graph.add_edge("demand_forecast", "inventory_check")
    graph.add_conditional_edges("inventory_check", should_proceed_to_sourcing, {...})
    # ...

    return graph.compile(checkpointer=checkpointer)
```

---

## 3. 状态流转详解

### 3.1 State Schema 完整定义

状态分为以下几个类别：

| 类别 | 字段 | 类型 | 说明 |
|------|------|------|------|
| **输入** | product_sku | str | 产品SKU |
| | target_market | str | 目标市场 |
| | planning_horizon_days | int | 规划周期 |
| **中间状态** | demand_forecast | DemandForecast | 需求预测结果 |
| | demand_forecast_status | Literal | 预测状态 |
| | inventory_status | InventoryStatus | 库存状态 |
| | supplier_quotes | List[SupplierQuote] | 供应商报价 |
| | logistics_options | List[LogisticsOption] | 物流方案 |
| **决策** | order_decision | OrderDecision | 订单决策 |
| **执行** | execution_result | ExecutionResult | 执行结果 |
| **系统** | current_step | str | 当前节点 |
| | error_message | str | 错误信息 |
| | human_input_required | bool | 需要人工介入 |

### 3.2 节点状态流转详解

#### 状态流转: demand_forecast → inventory_check

| 字段 | 来源 | 去向 | 说明 |
|------|------|------|------|
| product_sku | 输入 | inventory_check | 保持不变 |
| demand_forecast | demand_forecast节点生成 | inventory_check读取 | 新增字段 |
| demand_forecast_status | demand_forecast节点设置 | - | "pending" → "completed" |

**代码示例**:
```python
# demand_forecast节点写入
def run(self, state: SupplyChainState) -> Dict[str, Any]:
    # ... 预测逻辑 ...
    forecast = DemandForecast(
        product_sku=state["product_sku"],
        predicted_quantity=1500,
        confidence_level=0.85,
        reasoning="基于历史数据的趋势预测",
        key_factors=["季节性增长", "市场趋势"],
    )

    return {
        "demand_forecast": forecast,
        "demand_forecast_status": "completed",
        "current_step": "demand_forecast",
    }

# inventory_check节点读取
def run(self, state: SupplyChainState) -> Dict[str, Any]:
    forecast = state.get("demand_forecast")
    if forecast:
        predicted_demand = forecast.predicted_quantity
    # ...
```

#### 状态流转: inventory_check → 并行阶段

| 字段 | 来源 | 去向 | 说明 |
|------|------|------|------|
| inventory_status | inventory_check节点生成 | supplier_eval读取 | 库存状态 |
| 路由决策 | should_proceed_to_sourcing() | - | 决定是否进入采购 |

**条件路由代码**:
```python
def should_proceed_to_sourcing(state: SupplyChainState) -> str:
    inventory = state.get("inventory_status")

    if inventory.stock_status in ["low", "out_of_stock"]:
        return "proceed"  # 进入采购流程

    if state["demand_forecast"].predicted_quantity > inventory.available:
        return "proceed"  # 需求大于库存

    return "skip"  # 跳过采购
```

#### 状态流转: 并行执行 (supplier_eval || logistics_plan)

| 字段 | 来源 | 去向 | 说明 |
|------|------|------|------|
| supplier_quotes | supplier_eval生成 | order_decision读取 | 供应商报价列表 |
| supplier_eval_status | supplier_eval设置 | - | 执行状态 |
| logistics_options | logistics_plan生成 | order_decision读取 | 物流方案列表 |
| logistics_planner_status | logistics_plan设置 | - | 执行状态 |

**并行执行示意**:
```python
# LangGraph中，这两个节点可以并行执行
graph.add_node("supplier_eval", SupplierEvalAgent(llm))
graph.add_node("logistics_plan", LogisticsPlannerAgent(llm))

# 供应商评估完成后自动进入物流规划
graph.add_edge("supplier_eval", "logistics_plan")

# 两个都完成后进入决策
graph.add_edge("logistics_plan", "order_decision")
```

#### 状态流转: order_decision → execution

| 字段 | 来源 | 去向 | 说明 |
|------|------|------|------|
| order_decision | order_decision生成 | execution读取 | 订单决策 |
| decision_status | order_decision设置 | - | 决策状态 |
| human_input_required | order_decision设置 | execution检查 | 是否需要审批 |

**人工审批判断**:
```python
def requires_human_approval(state: SupplyChainState) -> str:
    decision = state["order_decision"]

    if decision.total_cost > 50000:
        return "human_approve"  # 高金额需要审批

    if decision.risk_level == "high":
        return "human_approve"  # 高风险需要审批

    return "auto_approve"  # 自动批准
```

### 3.3 状态流转图

```
┌─────────────────────────────────────────────────────────────────┐
│                         INPUT STATE                             │
│  product_sku, target_market, planning_horizon_days             │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    demand_forecast NODE                         │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ 写入:                                                    │   │
│  │ - product_info: ProductInfo                             │   │
│  │ - demand_forecast: DemandForecast                       │   │
│  │ - demand_forecast_status: "completed"                   │   │
│  └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    inventory_check NODE                         │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ 读取: demand_forecast.predicted_quantity                │   │
│  │ 写入:                                                    │   │
│  │ - inventory_status: InventoryStatus                     │   │
│  │ - inventory_status_status: "completed"                  │   │
│  └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                              │
                    ┌─────────┴─────────┐
                    │ should_proceed()  │
                    └─────────┬─────────┘
                              │
              ┌───────────────┼───────────────┐
              │               │               │
         [proceed]        [skip]              │
              │               │               │
              ▼               │               │
┌─────────────────────────────┴───────────────┴─────────────────┐
│                      PARALLEL STAGE                            │
│  ┌─────────────────────────┐ ┌─────────────────────────────┐  │
│  │    supplier_eval        │ │     logistics_plan          │  │
│  │ 写入:                   │ │ 写入:                        │  │
│  │ - supplier_quotes       │ │ - logistics_options         │  │
│  │ - supplier_eval_status  │ │ - logistics_planner_status  │  │
│  └─────────────────────────┘ └─────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    order_decision NODE                          │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ 读取: demand_forecast, inventory_status,                │   │
│  │       supplier_quotes, logistics_options                │   │
│  │ 写入:                                                    │   │
│  │ - order_decision: OrderDecision                         │   │
│  │ - decision_status: "completed" | "requires_approval"    │   │
│  │ - human_input_required: bool                            │   │
│  └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                              │
                    ┌─────────┴─────────┐
                    │requires_approval()│
                    └─────────┬─────────┘
                              │
              ┌───────────────┼───────────────┐
              │               │               │
      [auto_approve]    [human_approve]       │
              │               │               │
              ▼               ▼               │
┌─────────────────────┐ ┌─────────────────────┐
│     execution       │ │   human_approval    │
│ 写入:               │ │ 写入:               │
│ - execution_result  │ │ - human_feedback    │
└─────────────────────┘ └─────────────────────┘
              │               │
              └───────┬───────┘
                      │
                      ▼
                    [END]
```

---

## 4. 调用逻辑关系

### 4.1 完整流程图

```mermaid
flowchart TD
    START([开始]) --> A[demand_forecast<br/>需求预测]
    A --> B[inventory_check<br/>库存检查]

    B --> C{需要补货?}
    C -->|是| D[supplier_eval<br/>供应商评估]
    C -->|否| F[order_decision<br/>订单决策]

    D --> E[logistics_plan<br/>物流规划]
    E --> F

    F --> G{需要审批?}
    G -->|否| H[execution<br/>执行]
    G -->|是| I[human_approval<br/>人工审批]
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

### 4.2 并行执行详解

系统在以下阶段实现并行执行：

1. **供应商评估 (supplier_eval)**
   - 同时请求多家供应商报价
   - 获取历史表现数据
   - 综合评分排序

2. **物流规划 (logistics_plan)**
   - 同时查询多种物流方式
   - 计算成本和时效
   - 生成多个方案

**并行实现方式**：
```python
# 在graph/builder.py中
# 供应商评估完成后自动触发物流规划
graph.add_edge("supplier_eval", "logistics_plan")

# 或者使用LangGraph的并行执行特性
# from langgraph.pregel import Channel
# graph.add_edge(["supplier_eval", "logistics_plan"], "order_decision")
```

### 4.3 条件分支决策树

```
inventory_check
        │
        ├── [stock_status == "out_of_stock"] ──→ proceed
        │
        ├── [stock_status == "low"] ──→ proceed
        │
        ├── [predicted_demand > available] ──→ proceed
        │
        └── [else] ──→ skip


order_decision
        │
        ├── [action == "hold"] ──→ auto_approve
        │
        ├── [total_cost > 50000] ──→ human_approve
        │
        ├── [risk_level == "high"] ──→ human_approve
        │
        └── [else] ──→ auto_approve
```

### 4.4 人工介入触发条件

| 条件 | 阈值 | 说明 |
|------|------|------|
| 订单金额 | > $50,000 | 高金额订单需要审批 |
| 风险等级 | = "high" | 高风险订单需要审批 |
| 库存状态 | = "out_of_stock" | 缺货情况可能需要特殊处理 |

---

## 5. LLM交互细节

### 5.1 Agent Prompt模板

#### 需求预测Agent

```
你是一位专业的供应链需求预测分析师。

你的任务是根据历史销售数据和市场趋势，预测未来一段时间的产品需求。

分析时请考虑以下因素：
1. 历史销售趋势（上升/下降/稳定）
2. 季节性因素（节假日、促销季等）
3. 市场整体趋势
4. 产品生命周期阶段

输出格式要求：
- predicted_quantity: 整数，预测的需求总量
- confidence_level: 0-1之间的浮点数，表示预测置信度
- reasoning: 简洁的预测理由说明
- key_factors: 影响预测的关键因素列表
```

#### 供应商评估Agent

```
你是一位专业的供应链采购专家。

你的任务是根据供应商报价和历史表现，推荐最合适的供应商。

评估标准（按重要性排序）：
1. 综合评分 (quality_score * 0.3 + reliability_score * 0.3 + price_score * 0.4)
2. 交货周期 vs 需求紧急程度
3. 最小起订量 (MOQ) 是否满足
4. 供应商认证和历史表现
```

### 5.2 Function Calling使用场景

本系统使用**Structured Output**而非传统的Function Calling：

```python
# 使用with_structured_output
structured_llm = self.llm.with_structured_output(DemandForecastOutput)
result = structured_llm.invoke(messages)

# result自动解析为Pydantic模型
print(result.predicted_quantity)  # int
print(result.confidence_level)    # float
```

### 5.3 Token消耗估算

| Agent | 输入Token | 输出Token | 说明 |
|-------|----------|----------|------|
| demand_forecast | ~1500 | ~300 | 历史数据+预测 |
| supplier_eval | ~800 | ~200 | 供应商信息+评估 |
| logistics_plan | ~500 | ~150 | 物流方案 |
| order_decision | ~1000 | ~300 | 综合决策 |
| **总计** | ~3800 | ~950 | 单次流程 |

### 5.4 响应解析策略

```python
# 1. 定义输出Schema
class DemandForecastOutput(BaseModel):
    predicted_quantity: int
    confidence_level: float
    reasoning: str
    key_factors: List[str]

# 2. 使用Structured Output
structured_llm = llm.with_structured_output(DemandForecastOutput)

# 3. 自动解析
try:
    result = structured_llm.invoke(messages)
    # result已自动解析为Pydantic模型
except ValidationError as e:
    # 处理解析错误
    result = self._fallback_prediction(...)
```

---

## 6. 测试与运行

### 6.1 运行示例

```bash
# 基本运行（无LLM）
python -m supply_chain_agent.examples.run_demo

# 使用LLM运行
export OPENAI_API_KEY='your-key'
python -m supply_chain_agent.examples.run_demo --with-llm

# 查看流程图
python -m supply_chain_agent.examples.run_demo --visualize
```

### 6.2 单元测试

```bash
# 运行所有测试
pytest supply_chain_agent/tests/ -v

# 运行特定测试
pytest supply_chain_agent/tests/test_agents.py -v
pytest supply_chain_agent/tests/test_graph.py -v

# 带覆盖率
pytest supply_chain_agent/tests/ --cov=supply_chain_agent --cov-report=html
```

### 6.3 调试技巧

#### 1. 启用详细日志

```python
import logging
from supply_chain_agent.utils.logger import setup_logger

setup_logger(level=logging.DEBUG)
```

#### 2. 检查中间状态

```python
# 在graph执行时添加回调
def state_printer(state):
    print(f"Current step: {state.get('current_step')}")
    print(f"State keys: {list(state.keys())}")
    return state

# 使用checkpointer保存状态
from langgraph.checkpoint.memory import MemorySaver
checkpointer = MemorySaver()
graph = create_supply_chain_graph(checkpointer=checkpointer)
```

#### 3. 单独测试Agent

```python
from supply_chain_agent.agents import DemandForecastAgent
from supply_chain_agent.models.state import create_initial_state

agent = DemandForecastAgent()
state = create_initial_state("ELEC-001-USB-C-HUB", "US")
result = agent(state)
print(result)
```

---

## 附录

### A. 配置选项

| 配置项 | 环境变量 | 默认值 | 说明 |
|--------|----------|--------|------|
| LLM Provider | LLM_PROVIDER | openai | openai/zhipu/anthropic |
| LLM Model | LLM_MODEL_NAME | gpt-4o | 模型名称 |
| API Key | OPENAI_API_KEY | - | API密钥 |
| High Value Threshold | - | 50000 | 高金额阈值 |

### B. 错误处理

系统在以下情况会返回错误：

1. **产品不存在**：SKU未在数据库中找到
2. **无可用供应商**：产品没有认证供应商
3. **LLM调用失败**：API错误或超时

### C. 扩展指南

#### 添加新Agent

1. 在 `agents/` 目录创建新文件
2. 继承 `BaseAgent` 或 `LLMEnabledAgent`
3. 实现 `run()` 方法
4. 在 `graph/builder.py` 中添加节点

#### 添加新工具

1. 在 `tools/` 目录创建新文件
2. 在 `tools/__init__.py` 中导出
3. 在Agent中导入使用

---

*文档版本: 1.0*
*最后更新: 2024年*
