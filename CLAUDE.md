# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

这是一个研究大模型Agent的项目，用于编写和测试各种Agent，连接各种模型。

## 项目结构

```
research/
├── agents/          # 各种Agent实现
├── models/          # 模型连接器
├── tests/           # 测试代码
├── experiments/     # 实验记录
└── docs/            # 文档
```

## 开发指南

### Python 环境管理
- 使用虚拟环境：`python -m venv .venv`
- 激活环境：`source .venv/bin/activate`
- 安装依赖：`pip install -e .`

### 运行测试
- 运行所有测试：`pytest`
- 运行单个测试文件：`pytest tests/test_xxx.py`
- 带覆盖率报告：`pytest --cov=.`

### 代码质量
- 类型检查：`mypy .`
- 代码格式化：`black .`
- 导入排序：`isort .`

## 架构原则

### Agent 设计
- 所有Agent应继承自基类 `BaseAgent`
- Agent接口应统一支持 `run()`, `reset()`, `get_state()` 方法
- 使用依赖注入管理模型连接

### 模型连接
- 每个模型有独立的连接器类
- 连接器实现统一的 `chat()`, `stream()`, `embed()` 接口
- 配置通过环境变量或配置文件管理

### 测试策略
- 使用 mock 对外部API调用进行隔离测试
- 每个Agent应有对应的功能测试
- 实验结果应可复现
