# LangGraph 快速入门指南

## 目录

1. [概述](#概述)
2. [核心概念](#核心概念)
3. [核心设计原理](#核心设计原理)
4. [快速入门](#快速入门)
5. [高级特性](#高级特性)
6. [最佳实践](#最佳实践)
7. [参考资源](#参考资源)

---

## 概述

LangGraph 是一个用于构建、管理和部署**长期运行、有状态 Agent** 的低级编排框架和运行时。它提供了构建复杂 AI 工作流所需的基础设施。

### 为什么选择 LangGraph？

传统的 LLM 链（Chain）是线性的、无状态的，难以处理需要循环、分支和状态管理的复杂场景。LangGraph 的设计初衷就是解决这些问题：

| 特性 | 传统 Chain | LangGraph |
|------|-----------|-----------|
| 执行模式 | 线性 | 图结构（支持循环） |
| 状态管理 | 无状态 | 有状态 |
| 持久化 | 无 | 内置 Checkpointing |
| 人机协作 | 困难 | 原生支持 |
| 错误恢复 | 从头开始 | 从断点恢复 |

### 核心优势

1. **持久执行（Durable Execution）**：Agent 可以在故障后恢复，支持长时间运行
2. **人机协作（Human-in-the-loop）**：在任何节点暂停，等待人工审核或输入
3. **全面的内存管理**：短期工作记忆 + 跨会话长期记忆
4. **流式处理**：支持 Token 级别的实时流式输出
5. **生产就绪**：可扩展的基础设施，适合部署复杂的有状态工作流

---

## 核心概念

LangGraph 将 Agent 工作流建模为**图（Graph）**，由三个核心组件构成：

```
┌─────────────────────────────────────────────────────────┐
│                      State (状态)                        │
│         共享数据结构，表示应用当前快照                      │
└─────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────┐
│                    Nodes (节点)                          │
│      编码 Agent 逻辑的函数，接收状态，返回更新后的状态        │
└─────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────┐
│                    Edges (边)                            │
│      决定下一个执行哪个节点，可以是条件分支或固定转移          │
└─────────────────────────────────────────────────────────┘
```

### 1. State（状态）

状态是一个共享的数据结构，代表应用在任意时刻的快照。通常使用 `TypedDict` 或 `dataclass` 定义。

```python
from typing import TypedDict, Annotated
import operator

class State(TypedDict):
    # 简单字段
    topic: str
    joke: str

    # 使用 reducer 实现累积（并行执行时自动合并）
    messages: Annotated[list, operator.add]
```

**关键点**：
- 状态在图的整个生命周期中持续存在
- 节点返回的状态更新会被合并到当前状态中
- 使用 `Annotated` + reducer 可以实现并行节点的状态合并

### 2. Nodes（节点）

节点是执行实际工作的函数。它们接收当前状态，执行计算或副作用，返回状态更新。

```python
def generate_topic(state: State):
    """LLM 调用生成话题"""
    msg = model.invoke("给我一个有趣的话题")
    return {"topic": msg.content}  # 只返回要更新的字段

def write_joke(state: State):
    """根据话题写笑话"""
    msg = model.invoke(f"写一个关于 {state['topic']} 的笑话")
    return {"joke": msg.content}
```

**节点可以是**：
- 简单的 Python 函数
- LLM 调用
- 工具执行
- 任何计算逻辑

### 3. Edges（边）

边定义了节点之间的执行流程。

**固定边**：无条件跳转
```python
builder.add_edge("node_a", "node_b")
```

**条件边**：根据状态动态路由
```python
def should_continue(state: State) -> Literal["tool_node", END]:
    """决定是否继续调用工具"""
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tool_node"
    return END

builder.add_conditional_edges(
    "llm_call",
    should_continue,
    ["tool_node", END]
)
```

---

## 核心设计原理

### 1. 图结构设计

LangGraph 的核心洞见是：**Agent 工作流本质上是状态机**。

```
        ┌─────────┐
        │  START  │
        └────┬────┘
             │
             ▼
        ┌─────────┐
        │ llm_call│◄────────────┐
        └────┬────┘             │
             │                  │
        ┌────┴────┐             │
        │ 条件判断  │             │
        └────┬────┘             │
         ┌───┴───┐              │
         ▼       ▼              │
    ┌────────┐ ┌─────┐          │
    │tool_node│ │ END │          │
    └────┬───┘ └─────┘          │
         │                      │
         └──────────────────────┘
              (循环)
```

**为什么是图而不是链？**

- **支持循环**：Agent 可以反复调用工具直到完成任务
- **支持分支**：根据条件选择不同的执行路径
- **支持并行**：多个节点可以同时执行

### 2. 状态管理模式

LangGraph 采用**中心化状态管理**：

```
┌─────────────────────────────────────────┐
│              State Graph                │
│  ┌─────────────────────────────────┐    │
│  │           Shared State          │    │
│  │   {messages: [...], topic: ...} │    │
│  └─────────────────────────────────┘    │
│         ▲         ▲         ▲           │
│         │         │         │           │
│    ┌────┴───┐ ┌───┴────┐ ┌──┴─────┐    │
│    │ Node A │ │ Node B │ │ Node C │    │
│    └────────┘ └────────┘ └────────┘    │
└─────────────────────────────────────────┘
```

**状态 Reducer 机制**：

当多个并行节点返回相同字段的更新时，reducer 决定如何合并：

```python
import operator
from typing import Annotated

class State(TypedDict):
    # operator.add 使列表变成"追加模式"
    aggregate: Annotated[list, operator.add]

# 并行执行后，结果自动合并
# Node B 返回 {"aggregate": ["B"]}
# Node C 返回 {"aggregate": ["C"]}
# 最终 state["aggregate"] = ["A", "B", "C"]
```

### 3. 持久化设计

LangGraph 通过 **Checkpointer** 实现状态持久化：

```python
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

# 内存存储（开发/测试）
checkpointer = InMemorySaver()

# SQLite 存储（生产环境）
async with AsyncSqliteSaver.from_conn_string("checkpoints.db") as checkpointer:
    graph = builder.compile(checkpointer=checkpointer)
```

**持久化带来的能力**：

1. **时间旅行**：回放到任意历史状态
2. **错误恢复**：从断点继续执行
3. **人机协作**：暂停等待人工输入后恢复

### 4. 超步（Superstep）模型

LangGraph 采用**超步执行模型**：

```
Superstep 1:     Node A
                 ↓
Superstep 2:     Node B  ←→  Node C  (并行执行)
                 ↓           ↓
Superstep 3:     Node D
```

- 同一超步内的并行节点同时执行
- 超步之间有明确的同步点
- 状态在超步边界更新

---

## 快速入门

### 安装

```bash
pip install langgraph
```

### 示例 1：简单的顺序图

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

# 1. 定义状态
class State(TypedDict):
    count: int
    result: str

# 2. 定义节点
def increment(state: State):
    return {"count": state["count"] + 1}

def format_result(state: State):
    return {"result": f"计数结果: {state['count']}"}

# 3. 构建图
builder = StateGraph(State)
builder.add_node("increment", increment)
builder.add_node("format", format_result)

# 4. 添加边
builder.add_edge(START, "increment")
builder.add_edge("increment", "format")
builder.add_edge("format", END)

# 5. 编译并运行
graph = builder.compile()
result = graph.invoke({"count": 0, "result": ""})
print(result)  # {'count': 1, 'result': '计数结果: 1'}
```

### 示例 2：构建 ReAct Agent

一个完整的 Agent，支持工具调用和循环：

```python
from typing import Literal, Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import MessagesState
from langgraph.prebuilt import ToolNode
from langchain.chat_models import init_chat_model
from langchain.tools import tool

# 1. 定义工具
@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b

tools = [add, multiply]
llm = init_chat_model("openai:gpt-4o-mini").bind_tools(tools)

# 2. 定义节点
def llm_call(state: MessagesState):
    """LLM 决定是否调用工具"""
    response = llm.invoke(state["messages"])
    return {"messages": [response]}

def should_continue(state: MessagesState) -> Literal["tools", END]:
    """条件边：决定下一步"""
    last = state["messages"][-1]
    if last.tool_calls:
        return "tools"
    return END

# 3. 构建图
builder = StateGraph(MessagesState)
builder.add_node("llm_call", llm_call)
builder.add_node("tools", ToolNode(tools))

# 4. 添加边
builder.add_edge(START, "llm_call")
builder.add_conditional_edges("llm_call", should_continue, ["tools", END])
builder.add_edge("tools", "llm_call")  # 工具执行后返回 LLM

# 5. 编译
agent = builder.compile()

# 6. 运行
from langchain.messages import HumanMessage
result = agent.invoke({
    "messages": [HumanMessage(content="计算 3 + 4，然后乘以 2")]
})
print(result["messages"][-1].content)
```

### 示例 3：并行执行

```python
import operator
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    aggregate: Annotated[list, operator.add]

def node_a(state: State):
    return {"aggregate": ["A"]}

def node_b(state: State):
    return {"aggregate": ["B"]}

def node_c(state: State):
    return {"aggregate": ["C"]}

def node_d(state: State):
    return {"aggregate": ["D"]}

builder = StateGraph(State)
builder.add_node("a", node_a)
builder.add_node("b", node_b)
builder.add_node("c", node_c)
builder.add_node("d", node_d)

# 扇出：a -> b, c（并行）
builder.add_edge(START, "a")
builder.add_edge("a", "b")
builder.add_edge("a", "c")
# 扇入：b, c -> d
builder.add_edge("b", "d")
builder.add_edge("c", "d")
builder.add_edge("d", END)

graph = builder.compile()
result = graph.invoke({"aggregate": []})
print(result["aggregate"])  # ['A', 'B', 'C', 'D']（顺序可能不同）
```

---

## 高级特性

### 1. 持久化与人机协作

```python
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command

class State(TypedDict):
    email_content: str
    response: str
    approved: bool

def generate_response(state: State):
    response = llm.invoke(f"回复这封邮件: {state['email_content']}")
    return {"response": response}

def human_review(state: State):
    """暂停等待人工审核"""
    user_input = interrupt({
        "question": "是否批准此回复？",
        "draft": state["response"]
    })
    return {"approved": user_input["approved"]}

builder = StateGraph(State)
builder.add_node("generate", generate_response)
builder.add_node("review", human_review)
builder.add_edge(START, "generate")
builder.add_edge("generate", "review")
builder.add_edge("review", END)

# 必须使用 checkpointer 才能支持 interrupt
graph = builder.compile(checkpointer=InMemorySaver())

# 第一次调用 - 会暂停在 review 节点
config = {"configurable": {"thread_id": "email_123"}}
result = graph.invoke({"email_content": "我想退款"}, config)
print(result["__interrupt__"])  # 显示暂停信息

# 提供人工输入后恢复执行
final = graph.invoke(
    Command(resume={"approved": True}),
    config
)
```

### 2. 流式处理

```python
# Token 级别流式输出
async for chunk, metadata in graph.astream(
    {"topic": "人工智能"},
    stream_mode="messages"
):
    if chunk.content:
        print(chunk.content, end="", flush=True)

# 自定义流式数据
from langgraph.types import StreamWriter

async def my_node(state: State, writer: StreamWriter):
    writer({"progress": "开始处理..."})
    # ... 处理逻辑
    writer({"progress": "处理完成"})
    return {"result": "done"}

# 接收自定义流式数据
async for chunk in graph.astream(
    {"input": "test"},
    stream_mode="custom"
):
    print(chunk)
```

### 3. 持久化模式

LangGraph 支持三种持久化模式，平衡性能和数据一致性：

```python
# 模式 1: "exit" - 仅在退出时保存（性能最佳）
graph.stream({"input": "test"}, durability="exit")

# 模式 2: "async" - 异步保存（平衡性能和持久性）
graph.stream({"input": "test"}, durability="async")

# 模式 3: "sync" - 同步保存（最高持久性）
graph.stream({"input": "test"}, durability="sync")
```

### 4. 时间旅行

```python
# 查看历史执行
history = list(graph.get_state_history(config))
for state in history:
    print(f"Checkpoint: {state.config['configurable']['checkpoint_id']}")
    print(f"Values: {state.values}")

# 回放到特定检查点
graph.invoke(
    None,
    config={
        "configurable": {
            "thread_id": "1",
            "checkpoint_id": "previous_checkpoint_id"
        }
    }
)
```

---

## 最佳实践

### 1. 状态设计

```python
# ✅ 推荐：使用 TypedDict，字段明确
class State(TypedDict):
    messages: Annotated[list, operator.add]
    context: dict
    current_step: str

# ❌ 避免：过于宽泛的状态
class State(TypedDict):
    data: dict  # 太模糊
```

### 2. 节点设计

```python
# ✅ 推荐：单一职责
def retrieve_docs(state: State):
    docs = retriever.invoke(state["query"])
    return {"context": docs}

def generate_answer(state: State):
    response = llm.invoke(state["messages"])
    return {"answer": response}

# ❌ 避免：节点做太多事情
def do_everything(state: State):
    docs = retriever.invoke(state["query"])
    response = llm.invoke(state["messages"])
    save_to_db(response)
    send_email(response)
    return {"answer": response}
```

### 3. 图结构设计

```python
# ✅ 推荐：清晰的流程
builder.add_edge(START, "validate")
builder.add_conditional_edges("validate", check_input, ["process", "error"])
builder.add_edge("process", "output")
builder.add_edge("error", END)
builder.add_edge("output", END)

# 使用 add_sequence 简化顺序节点
builder = StateGraph(State).add_sequence([step_1, step_2, step_3])
```

### 4. 错误处理

```python
from langgraph.pregel import RetryPolicy

# 配置重试策略
graph = builder.compile(
    retry_policy=RetryPolicy(
        max_attempts=3,
        initial_interval=1.0,
        backoff_factor=2.0
    )
)
```

### 5. 测试策略

```python
# 使用 mock 隔离外部依赖
from unittest.mock import Mock, patch

def test_agent_flow():
    with patch("module.llm.invoke") as mock_invoke:
        mock_invoke.return_value = "test response"
        result = graph.invoke({"messages": ["hello"]})
        assert result["messages"][-1] == "test response"
```

---

## 架构图示例

### ReAct Agent 架构

```
┌─────────────────────────────────────────────────────────────┐
│                      ReAct Agent                            │
│                                                             │
│  ┌─────────┐      ┌─────────────────┐      ┌─────────┐     │
│  │  START  │─────▶│    LLM Call     │─────▶│  END    │     │
│  └─────────┘      └────────┬────────┘      └────▲────┘     │
│                            │                    │           │
│                     ┌──────┴──────┐             │           │
│                     │ 工具调用？   │             │           │
│                     └──────┬──────┘             │           │
│                      Yes   │   No               │           │
│                       ▼    └────────────────────┘           │
│                  ┌─────────────┐                             │
│                  │  Tool Node  │                             │
│                  └──────┬──────┘                             │
│                         │                                    │
│                         └──────────────┐                     │
│                                        │                     │
│                                        ▼                     │
│                                 ┌─────────────┐              │
│                                 │  LLM Call   │◀────────────┤
│                                 └─────────────┘   (循环)     │
└─────────────────────────────────────────────────────────────┘
```

### 并行处理架构

```
┌─────────────────────────────────────────────────────────────┐
│                    Parallel Graph                           │
│                                                             │
│                    ┌─────────┐                              │
│                    │  START  │                              │
│                    └────┬────┘                              │
│                         │                                   │
│                         ▼                                   │
│                    ┌─────────┐                              │
│                    │  Node A │                              │
│                    └────┬────┘                              │
│              ┌──────────┼──────────┐                        │
│              │          │          │                        │
│              ▼          ▼          ▼                        │
│         ┌────────┐ ┌────────┐ ┌────────┐                    │
│         │ Node B │ │ Node C │ │ Node D │  (并行执行)         │
│         └────┬───┘ └────┬───┘ └────┬───┘                    │
│              │          │          │                        │
│              └──────────┼──────────┘                        │
│                         │                                   │
│                         ▼                                   │
│                    ┌─────────┐                              │
│                    │  Node E │  (合并结果)                   │
│                    └────┬────┘                              │
│                         │                                   │
│                         ▼                                   │
│                    ┌─────────┐                              │
│                    │   END   │                              │
│                    └─────────┘                              │
└─────────────────────────────────────────────────────────────┘
```

---

## 参考资源

- [LangGraph 官方文档](https://langchain-ai.github.io/langgraph/)
- [LangGraph GitHub](https://github.com/langchain-ai/langgraph)
- [LangChain 文档](https://python.langchain.com/)
- [示例代码库](https://github.com/langchain-ai/langgraph/tree/main/examples)

---

## 总结

LangGraph 的核心价值在于：

1. **显式的状态管理**：让复杂工作流变得可控
2. **图结构**：支持循环、分支和并行，适合 Agent 场景
3. **持久化**：长时间运行、错误恢复、人机协作成为可能
4. **低抽象**：不隐藏提示词和架构，开发者有完全控制权

**记住核心口诀**：
> Nodes do the work, edges tell what to do next.
> （节点干活，边决定下一步）
