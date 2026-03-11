#!/usr/bin/env python3
"""
供应链优化系统示例运行脚本

演示如何使用LangGraph构建的供应链优化系统。
"""

import os
import sys
import json
import time
from datetime import date

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from supply_chain_agent.graph import create_supply_chain_graph, run_supply_chain_optimization
from supply_chain_agent.models.state import create_initial_state, get_state_summary
from supply_chain_agent.utils.logger import setup_logger, get_logger
from supply_chain_agent.utils.config import get_config, use_zhipu, use_openai


def print_header(title: str):
    """打印标题"""
    width = 70
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def print_section(title: str):
    """打印章节"""
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print(f"{'─' * 60}")


def print_state_summary(state):
    """打印状态摘要"""
    print_section("当前状态")

    print(f"  产品SKU: {state.get('product_sku')}")
    print(f"  目标市场: {state.get('target_market')}")
    print(f"  规划周期: {state.get('planning_horizon_days')} 天")
    print(f"  当前步骤: {state.get('current_step')}")

    # 需求预测
    if state.get("demand_forecast"):
        df = state["demand_forecast"]
        print(f"\n  📊 需求预测:")
        print(f"     预测数量: {df.predicted_quantity:,} 件")
        print(f"     置信度: {df.confidence_level:.0%}")
        print(f"     理由: {df.reasoning}")

    # 库存状态
    if state.get("inventory_status"):
        inv = state["inventory_status"]
        print(f"\n  📦 库存状态:")
        print(f"     当前库存: {inv.current_stock:,} 件")
        print(f"     可用库存: {inv.available:,} 件")
        print(f"     在途库存: {inv.in_transit:,} 件")
        print(f"     状态: {inv.stock_status}")
        print(f"     建议: {inv.recommendation}")

    # 供应商报价
    if state.get("supplier_quotes"):
        print(f"\n  🏭 供应商报价 (共{len(state['supplier_quotes'])}家):")
        for i, quote in enumerate(state["supplier_quotes"][:3], 1):
            print(f"     {i}. {quote.supplier_name}")
            print(f"        单价: ${quote.unit_price:.2f}")
            print(f"        交期: {quote.lead_time_days} 天")
            print(f"        评分: {quote.total_score}/100")

    # 物流方案
    if state.get("logistics_options"):
        print(f"\n  🚚 物流方案 (共{len(state['logistics_options'])}种):")
        for opt in state["logistics_options"]:
            print(f"     • {opt.method.upper()}: ${opt.total_cost:.2f} ({opt.transit_time_days}天)")

    # 订单决策
    if state.get("order_decision"):
        od = state["order_decision"]
        print(f"\n  📋 订单决策:")
        print(f"     行动: {od.action}")
        print(f"     供应商: {od.supplier_name or od.supplier_id}")
        print(f"     数量: {od.order_quantity:,} 件")
        print(f"     物流: {od.logistics_method}")
        print(f"     总成本: ${od.total_cost:,.2f}")
        print(f"     预期毛利: {od.expected_margin:.1%}")
        print(f"     风险等级: {od.risk_level}")
        print(f"     理由: {od.justification}")

    # 执行结果
    if state.get("execution_result"):
        er = state["execution_result"]
        print(f"\n  ✅ 执行结果:")
        print(f"     订单ID: {er.order_id}")
        print(f"     状态: {er.status}")
        if er.supplier_po:
            print(f"     采购订单: {er.supplier_po}")
        if er.tracking_number:
            print(f"     物流单号: {er.tracking_number}")
        if er.next_steps:
            print(f"     后续步骤:")
            for step in er.next_steps:
                print(f"       {step}")


def run_demo_without_llm():
    """不使用LLM运行演示（使用规则引擎）"""
    print_header("跨境电商供应链优化系统 - 演示模式 (无LLM)")

    print("""
本演示展示LangGraph构建的供应链优化系统。

系统将：
1. 预测产品需求
2. 检查库存状态
3. 评估供应商报价（并行）
4. 规划物流方案（并行）
5. 做出采购决策
6. 执行订单

注意：本演示不使用LLM，使用规则引擎进行决策。
""")

    # 创建图
    print_section("创建供应链优化流程图")
    graph = create_supply_chain_graph()
    print("  ✓ 流程图创建成功")

    # 可视化流程图
    print_section("流程图结构")
    print("""
  ┌─────────────────┐
  │ demand_forecast │  需求预测
  └────────┬────────┘
           │
           ▼
  ┌─────────────────┐
  │ inventory_check │  库存检查
  └────────┬────────┘
           │
    ┌──────┴──────┐
    │             │
 [proceed]     [skip]
    │             │
    ▼             │
  ┌───────────┐   │
  │ supplier  │   │  ──┐
  │   _eval   │   │    │ 并行执行
  └─────┬─────┘   │    │
        │         │  ──┘
        ▼         │
  ┌───────────┐   │
  │ logistics │   │
  │   _plan   │   │
  └─────┬─────┘   │
        │         │
        └────┬────┘
             │
             ▼
  ┌─────────────────┐
  │ order_decision  │  订单决策
  └────────┬────────┘
           │
    ┌──────┴──────┐
    │             │
[auto]       [human]
    │             │
    ▼             ▼
  ┌───────────┐ ┌───────────┐
  │ execution │ │  human    │
  │           │ │ approval  │
  └─────┬─────┘ └─────┬─────┘
        │             │
        └──────┬──────┘
               │
               ▼
             [END]
    """)

    # 运行示例
    demo_products = [
        ("ELEC-001-USB-C-HUB", "US", "USB-C Hub - 美国市场"),
        ("ELEC-002-WIRELESS-CHARGER", "EU", "无线充电器 - 欧洲市场"),
    ]

    for sku, market, description in demo_products:
        print_header(f"案例: {description}")

        # 创建初始状态
        initial_state = create_initial_state(
            product_sku=sku,
            target_market=market,
            planning_horizon_days=90,
        )

        print(f"\n  开始执行供应链优化...")
        start_time = time.time()

        # 执行图
        result = graph.invoke(initial_state)

        duration = time.time() - start_time

        # 打印结果
        print_state_summary(result)

        print(f"\n  ⏱️  执行时间: {duration:.2f} 秒")
        print(f"  📍 执行路径: {' → '.join(result.get('execution_path', []))}")


def run_demo_with_llm():
    """使用LLM运行演示"""
    print_header("跨境电商供应链优化系统 - 完整演示 (含LLM)")

    # 获取当前配置
    config = get_config()
    provider = config.llm.provider
    model_name = config.llm.model_name

    print(f"""
本演示将使用LLM进行智能决策。

当前配置:
• Provider: {provider}
• Model: {model_name}
• Base URL: {config.llm.base_url or 'default'}

系统特性：
• 使用LLM进行需求预测分析
• 使用LLM评估供应商
• 使用LLM推荐物流方案
• 使用LLM做出采购决策
""")

    try:
        from langchain_openai import ChatOpenAI
        # from langchain.globals import set_debug, set_verbose
        # set_debug(True)
        # set_verbose(True)

        import openai

        # 保存原始方法
        _original_create = openai.resources.chat.completions.Completions.create

        def patched_create(self, *args, **kwargs):
            print("\n" + "=" * 60)
            print("【底层 API 调用参数】")
            print(f"args: {args}")
            print(f"kwargs: {kwargs}")
            print("=" * 60 + "\n")
            return _original_create(self, *args, **kwargs)

        # 替换方法
        openai.resources.chat.completions.Completions.create = patched_create

        # 使用配置中的LLM设置
        llm_kwargs = {
            "model": config.llm.model_name,
            "temperature": config.llm.temperature,
            "max_tokens": config.llm.max_tokens,
            "api_key": config.llm.api_key,
        }

        if config.llm.base_url:
            llm_kwargs["base_url"] = config.llm.base_url

        llm = ChatOpenAI(**llm_kwargs)

        print(f"✓ LLM初始化成功: {model_name}")

        # 运行优化
        print_section("开始供应链优化")

        result = run_supply_chain_optimization(
            product_sku="ELEC-001-USB-C-HUB",
            target_market="US",
            planning_horizon_days=90,
            llm=llm,
        )

        # 打印结果
        print_state_summary(result)

    except Exception as e:
        print(f"\n❌ 执行出错: {e}")
        import traceback
        traceback.print_exc()
        print("\n请检查API密钥和网络连接。")


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="供应链优化系统演示")
    parser.add_argument(
        "--with-llm",
        action="store_true",
        help="使用LLM运行演示",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="zhipu",
        choices=["zhipu", "openai"],
        help="LLM提供商 (默认: zhipu)",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="生成流程图可视化",
    )
    parser.add_argument(
        "--sku",
        type=str,
        default="ELEC-001-USB-C-HUB",
        help="产品SKU",
    )
    parser.add_argument(
        "--market",
        type=str,
        default="US",
        choices=["US", "EU", "SEA"],
        help="目标市场",
    )

    args = parser.parse_args()

    # 设置日志
    setup_logger(level=20)  # INFO level

    # 设置LLM提供商
    if args.provider == "zhipu":
        use_zhipu()
    elif args.provider == "openai":
        use_openai()

    if args.visualize:
        print_header("流程图可视化")
        from supply_chain_agent.graph import visualize_graph
        print(visualize_graph())
        return

    if args.with_llm:
        run_demo_with_llm()
    else:
        run_demo_without_llm()

    print_header("演示完成")
    print("""
感谢使用跨境电商供应链优化系统！

更多使用方式：
  python run_demo.py --with-llm                    # 使用默认LLM(智谱)运行
  python run_demo.py --with-llm --provider openai  # 使用OpenAI运行
  python run_demo.py --with-llm --provider zhipu   # 使用智谱GLM运行
  python run_demo.py --visualize                   # 查看流程图
  python run_demo.py --help                        # 查看帮助
    """)


if __name__ == "__main__":
    main()
