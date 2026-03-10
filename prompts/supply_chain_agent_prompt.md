# 跨境电商供应链优化系统 - LangGraph实现提示词

---

## 第一部分：角色定义与目标

你是一位精通LangGraph和多Agent系统架构的AI工程专家。请设计并实现一个**跨境电商供应链优化系统**，这是一个典型的多Agent并行处理场景，需展示LangGraph的核心能力：状态管理、条件路由、并行执行和人工介入。

**项目定位**：生产级可运行的Demo，代码质量达到可直接教学和扩展的标准。

---

## 第二部分：业务场景详细描述

### 背景设定
- **公司类型**：跨境电商平台，主营3C电子产品
- **业务范围**：从中国供应商采购，销往美国、欧洲、东南亚
- **核心痛点**：
  - 需求预测不准导致库存积压或缺货
  - 多供应商选择困难（价格 vs 交期 vs 质量）
  - 国际物流方案复杂（海运/空运/快递）
  - 各环节数据孤岛，决策缺乏全局视角

### 需要优化的供应链流程

```
┌─────────────────────────────────────────────────────────────────┐
│                     供应链优化决策流程                            │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────────┐    ┌──────────────┐                          │
│  │ 需求预测      │───▶│ 库存检查      │                          │
│  │ Agent       │    │ Agent       │                          │
│  └──────────────┘    └──────────────┘                          │
│         │                   │                                   │
│         │              ┌────┴────┐                              │
│         │              ▼         ▼                              │
│         │        ┌──────────┐ ┌──────────┐                       │
│         └───────▶│ 供应商评估 │ │物流规划  │◀──────┐              │
│                  │ Agent   │ │ Agent  │       │              │
│                  └──────────┘ └──────────┘       │              │
│                         │         │              │              │
│                         └────┬────┘              │              │
│                              ▼                   │              │
│                        ┌──────────┐             │              │
│                        │ 订单决策  │─────────────┘              │
│                        │ Agent   │                            │
│                        └──────────┘                            │
│                              │                                  │
│                              ▼                                  │
│                        ┌──────────┐                            │
│                        │ 执行与跟踪│                            │
│                        └──────────┘                            │
└─────────────────────────────────────────────────────────────────┘
```

**关键并行点**：供应商评估和物流规划可以同时进行，二者都依赖需求预测和库存检查的结果。

---

## 第三部分：技术实现要求

### 3.1 技术栈
```yaml
核心框架: langgraph >= 0.4.0
LLM: OpenAI GPT-4o (支持function calling)，最好能兼容智谱glm-5模型
状态管理: Pydantic模型 (TypedDict)
向量检索: 可选 (ChromaDB用于供应商/物流历史记录)
可视化: LangGraph Studio / graphviz
```

### 3.2 系统架构

请实现以下模块结构：

```
supply_chain_agent/
├── __init__.py
├── models/
│   ├── __init__.py
│   ├── state.py           # 供应链状态定义 (SupplyChainState)
│   └── schemas.py         # Pydantic数据模型
├── agents/
│   ├── __init__.py
│   ├── base.py            # BaseAgent抽象类
│   ├── demand_forecast.py # 需求预测Agent
│   ├── inventory_check.py # 库存检查Agent
│   ├── supplier_eval.py   # 供应商评估Agent
│   ├── logistics_planner.py # 物流规划Agent
│   └── order_decision.py  # 订单决策Agent
├── tools/
│   ├── __init__.py
│   ├── database.py        # Mock数据库访问
│   ├── external_api.py    # Mock外部API (供应商、物流)
│   └── analytics.py       # 分析计算工具
├── graph/
│   ├── __init__.py
│   ├── builder.py         # LangGraph构建逻辑
│   └── router.py          # 条件路由函数
├── utils/
│   ├── __init__.py
│   ├── logger.py          # 日志工具
│   └── config.py          # 配置管理
├── tests/
│   ├── __init__.py
│   ├── test_agents.py     # 单个Agent测试
│   └── test_graph.py      # 完整流程测试
├── examples/
│   └── run_demo.py        # 运行示例
└── docs/
    └── IMPLEMENTATION.md  # 实现说明文档 (你将生成)
```

### 3.3 State Schema 详细定义

```python
from typing import TypedDict, List, Optional, Literal
from pydantic import BaseModel
from datetime import date

# ==================== 子模型 ====================
class ProductInfo(BaseModel):
    """产品信息"""
    sku: str
    name: str
    category: str
    unit_cost: float
    weight_kg: float

class DemandForecast(BaseModel):
    """需求预测结果"""
    product_sku: str
    forecast_period: tuple[date, date]  # (start, end)
    predicted_quantity: int
    confidence_level: float  # 0-1
    reasoning: str
    key_factors: List[str]   # 影响因素

class InventoryStatus(BaseModel):
    """库存状态"""
    product_sku: str
    current_stock: int
    in_transit: int
    reserved: int
    available: int
    reorder_point: int
    stock_status: Literal["sufficient", "low", "out_of_stock"]
    recommendation: str

class SupplierQuote(BaseModel):
    """供应商报价"""
    supplier_id: str
    supplier_name: str
    moq: int              # 最小起订量
    unit_price: float
    lead_time_days: int
    payment_terms: str
    quality_score: float  # 0-100
    reliability_score: float
    total_score: float    # 综合评分

class LogisticsOption(BaseModel):
    """物流方案"""
    provider: str
    method: Literal["sea", "air", "express"]
    transit_time_days: int
    cost_per_kg: float
    total_cost: float
    reliability: float
    carbon_footprint_kg: float

class OrderDecision(BaseModel):
    """订单决策"""
    action: Literal["proceed", "hold", "split"]
    supplier_id: str
    order_quantity: int
    logistics_method: str
    estimated_arrival: date
    total_cost: float
    expected_margin: float
    risk_level: Literal["low", "medium", "high"]
    justification: str

class ExecutionResult(BaseModel):
    """执行结果"""
    order_id: str
    status: Literal["created", "pending_approval", "failed"]
    supplier_po: Optional[str]
    tracking_number: Optional[str]
    next_steps: List[str]

# ==================== 主状态 ====================
class SupplyChainState(TypedDict):
    """供应链优化系统的全局状态"""

    # === 输入 ===
    product_sku: str                     # 产品SKU
    target_market: str                   # 目标市场 (US/EU/SEA)
    planning_horizon_days: int           # 规划周期

    # === 中间状态 (各Agent写入) ===
    product_info: Optional[ProductInfo]  # 从数据库获取

    demand_forecast: Optional[DemandForecast]
    demand_forecast_status: Literal["pending", "completed", "failed"]

    inventory_status: Optional[InventoryStatus]
    inventory_status_status: Literal["pending", "completed", "failed"]

    # 并行执行的Agent结果
    supplier_quotes: Optional[List[SupplierQuote]]
    supplier_eval_status: Literal["pending", "in_progress", "completed", "failed"]

    logistics_options: Optional[List[LogisticsOption]]
    logistics_planner_status: Literal["pending", "in_progress", "completed", "failed"]

    # === 决策阶段 ===
    order_decision: Optional[OrderDecision]
    decision_status: Literal["pending", "completed", "requires_approval"]

    # === 执行阶段 ===
    execution_result: Optional[ExecutionResult]

    # === 系统状态 ===
    current_step: str                    # 当前所在节点
    error_message: Optional[str]
    iteration_count: int                 # 循环次数
    human_input_required: bool           # 是否需要人工介入
    human_feedback: Optional[str]        # 人工反馈内容

    # === 元数据 ===
    timestamp_start: float               # 开始时间
    timestamp_end: Optional[float]       # 结束时间
```

---

## 第四部分：各Agent详细规格

### Agent 1: 需求预测 (DemandForecastAgent)

**职责**：基于历史销售数据、市场趋势、季节性因素预测未来需求

**输入**：
- `product_sku`, `target_market`, `planning_horizon_days`
- 历史销售数据 (从tools获取)

**输出**：
- 写入 `demand_forecast` (DemandForecast对象)
- 设置 `demand_forecast_status = "completed"`

**核心逻辑**：
```python
# 伪代码
1. 获取产品历史销售数据 (最近90天)
2. 获取同类产品趋势数据
3. 考虑季节性因素 (节假日、促销)
4. 调用LLM进行预测分析
5. 返回预测数量和置信度
```

---

### Agent 2: 库存检查 (InventoryCheckAgent)

**职责**：检查当前库存状态，判断是否需要补货

**输入**：
- `product_sku`
- `demand_forecast.predicted_quantity` (依赖需求预测)

**输出**：
- 写入 `inventory_status` (InventoryStatus对象)
- 设置 `inventory_status_status = "completed"`

**核心逻辑**：
```python
1. 查询当前仓库库存 (中国仓、美国仓、欧洲仓)
2. 查询在途库存
3. 计算可用库存
4. 对比预测需求，判断是否需要补货
5. 返回库存状态和建议
```

---

### Agent 3: 供应商评估 (SupplierEvalAgent) **[并行执行]**

**职责**：获取多家供应商报价并进行综合评估

**输入**：
- `product_sku`
- `demand_forecast.predicted_quantity` (依赖需求预测)
- `inventory_status` (判断需要补货的数量)

**输出**：
- 写入 `supplier_quotes` (List[SupplierQuote])
- 设置 `supplier_eval_status = "completed"`

**核心逻辑**：
```python
1. 识别该产品的认证供应商
2. 并行请求各供应商报价 (MOQ、单价、交期)
3. 获取供应商历史表现数据 (质量评分、准时率)
4. 综合评估并排序
```

---

### Agent 4: 物流规划 (LogisticsPlannerAgent) **[并行执行]**

**职责**：评估各种物流方案的时效和成本

**输入**：
- `target_market`
- `product_info.weight_kg`
- 预估订单数量 (从其他Agent推断)

**输出**：
- 写入 `logistics_options` (List[LogisticsOption])
- 设置 `logistics_planner_status = "completed"`

**核心逻辑**：
```python
1. 获取产品重量和尺寸
2. 查询各物流渠道时效和费率
3. 计算总成本和碳足迹
4. 考虑目标市场的清关时效
5. 返回多个方案供决策
```

---

### Agent 5: 订单决策 (OrderDecisionAgent)

**职责**：综合所有信息，做出最终采购决策

**输入**：
- `demand_forecast`
- `inventory_status`
- `supplier_quotes`
- `logistics_options`

**输出**：
- 写入 `order_decision` (OrderDecision对象)
- 设置 `decision_status`

**核心逻辑**：
```python
1. 计算各方案的边际利润
2. 评估风险 (库存积压 vs 缺货)
3. 平衡成本、时效、质量
4. 如果高金额订单，设置 human_input_required = True
5. 返回最优方案
```

---

### Agent 6: 执行跟踪 (ExecutionAgent)

**职责**：执行决策并跟踪结果

**输入**：
- `order_decision`
- `human_feedback` (如果有人工介入)

**输出**：
- 写入 `execution_result`

---

## 第五部分：LangGraph构建要求

### 5.1 Graph结构

```python
from langgraph.graph import StateGraph, END

# 构建流程图
graph = StateGraph(SupplyChainState)

# 添加节点
graph.add_node("demand_forecast", demand_forecast_agent)
graph.add_node("inventory_check", inventory_check_agent)
graph.add_node("supplier_eval", supplier_eval_agent)
graph.add_node("logistics_plan", logistics_planner_agent)
graph.add_node("order_decision", order_decision_agent)
graph.add_node("execution", execution_agent)

# 设置入口
graph.set_entry_point("demand_forecast")

# 添加边和条件边
# 1. 线性部分
graph.add_edge("demand_forecast", "inventory_check")

# 2. 条件路由：库存是否充足
graph.add_conditional_edges(
    "inventory_check",
    should_proceed_to_sourcing,
    {
        "proceed": "parallel_stage",  # 继续供应商评估和物流规划
        "skip": "order_decision"      # 库存充足，直接到决策
    }
)

# 3. 并行执行阶段
graph.add_edge(["supplier_eval", "logistics_plan"], "order_decision")

# 4. 决策后：是否需要人工批准
graph.add_conditional_edges(
    "order_decision",
    requires_human_approval,
    {
        "auto_approve": "execution",
        "human_approve": "human_approval_node"
    }
)

# 5. 执行结束
graph.add_edge("execution", END)
```

### 5.2 条件路由函数示例

```python
def should_proceed_to_sourcing(state: SupplyChainState) -> str:
    """判断是否需要进入采购流程"""
    if state["inventory_status"].stock_status in ["low", "out_of_stock"]:
        return "proceed"
    elif state["demand_forecast"].predicted_quantity > state["inventory_status"].available:
        return "proceed"
    else:
        return "skip"

def requires_human_approval(state: SupplyChainState) -> str:
    """判断是否需要人工批准"""
    decision = state["order_decision"]
    if decision.total_cost > 50000 or decision.risk_level == "high":
        return "human_approve"
    return "auto_approve"
```

### 5.3 人工介入节点

```python
from langgraph.types import interrupt

def human_approval_node(state: SupplyChainState):
    """等待人工输入的节点"""
    decision = state["order_decision"]

    # 使用interrupt暂停执行，等待人工输入
    human_input = interrupt({
        "type": "approval_request",
        "content": f"""
        请审批以下采购决策:

        供应商: {decision.supplier_id}
        订购数量: {decision.order_quantity}
        物流方式: {decision.logistics_method}
        总成本: ${decision.total_cost:,.2f}
        预计毛利: {decision.expected_margin:.1%}
        风险等级: {decision.risk_level}

        理由: {decision.justification}

        请输入: approve / reject / modify
        """,
        "state": state
    })

    # 处理人工输入
    state["human_feedback"] = human_input
    return state
```

---

## 第六部分：实现细节说明文档要求

请生成一份 `docs/IMPLEMENTATION.md` 文档，必须包含以下章节：

### 6.1 项目概述
- 系统目标和业务价值
- 技术选型理由

### 6.2 代码结构详解
- 完整的目录树
- 每个模块的职责说明
- 关键类和函数的签名

### 6.3 状态流转详解
**这是核心章节**，需要包含：
- StateSchema的完整定义和演进
- 每个节点的输入/输出状态字段
- 状态在节点间的传递图示
- LLM如何读取和修改State的代码示例

**示例格式**：
```markdown
#### 状态流转: demand_forecast → inventory_check

| 字段 | 来源 | 去向 | 说明 |
|------|------|------|------|
| product_sku | 输入 | inventory_check | 保持不变 |
| demand_forecast | demand_forecast节点生成 | inventory_check读取 | 新增字段 |
| demand_forecast_status | demand_forecast节点设置 | - | "pending" → "completed" |

**代码示例**:
\`\`\`python
# demand_forecast节点写入
state["demand_forecast"] = DemandForecast(
    product_sku=state["product_sku"],
    predicted_quantity=1500,
    ...
)
state["demand_forecast_status"] = "completed"

# inventory_check节点读取
forecast = state["demand_forecast"]
needed = forecast.predicted_quantity - state["inventory_status"].available
\`\`\`
```

### 6.4 调用逻辑关系
- 完整的流程图
- 并行执行的详细说明
- 条件分支的决策树
- 人工介入的触发条件

### 6.5 LLM交互细节
- 每个Agent的Prompt模板
- Function Calling的使用场景
- Token消耗估算
- 响应解析策略

### 6.6 测试与运行
- 运行示例
- 单元测试覆盖
- 调试技巧

---

## 第七部分：交付要求

### 代码交付
1. 所有 `.py` 文件需包含完整的类型注解
2. 关键函数需要docstring
3. 使用 `logging` 模块记录状态流转
4. 每个Agent需要独立的单元测试

### 文档交付
1. `docs/IMPLEMENTATION.md` (详细实现说明)
2. `README.md` (项目概述和快速开始)
3. 代码中必要的注释

### 示例运行
```python
# examples/run_demo.py
from supply_chain_agent.graph.builder import create_supply_chain_graph

# 创建图
graph = create_supply_chain_graph()

# 初始状态
initial_state = {
    "product_sku": "ELEC-001-USB-C-HUB",
    "target_market": "US",
    "planning_horizon_days": 90,
    "current_step": "start",
    "timestamp_start": time.time(),
    "iteration_count": 0,
    "human_input_required": False
}

# 执行
result = graph.invoke(initial_state)

# 输出决策
print(f"决策: {result['order_decision'].action}")
print(f"供应商: {result['order_decision'].supplier_id}")
print(f"物流: {result['order_decision'].logistics_method}")
```

---

## 第八部分：加分项

如果能实现以下功能会更好：
1. **可视化**：生成Graph的Mermaid图或PNG图片
2. **中间结果检查点**：使用 LangGraph的checkpoint功能
3. **监控面板**：简单的实时状态追踪
4. **A/B测试**：对比不同LLM的效果

---

## 开始实现

请按照以上规范，完整实现这个跨境电商供应链优化系统。代码应该是可运行的，文档应该是详尽的。

**重要**：在实现过程中，请确保代码结构清晰，注释充分，便于理解LangGraph的状态流转机制。
