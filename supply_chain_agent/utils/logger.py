"""
日志工具模块

提供统一的日志记录功能，用于跟踪状态流转和调试。
"""

import logging
import sys
from datetime import datetime
from typing import Optional


def setup_logger(
    name: str = "supply_chain_agent",
    level: int = logging.INFO,
    log_file: Optional[str] = None,
) -> logging.Logger:
    """
    设置并返回日志记录器

    Args:
        name: 日志记录器名称
        level: 日志级别
        log_file: 日志文件路径(可选)

    Returns:
        配置好的日志记录器
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # 避免重复添加handler
    if logger.handlers:
        return logger

    # 控制台输出
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)

    # 日志格式
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件输出(如果指定)
    if log_file:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


# 全局日志记录器
_logger: Optional[logging.Logger] = None


def get_logger() -> logging.Logger:
    """获取全局日志记录器"""
    global _logger
    if _logger is None:
        _logger = setup_logger()
    return _logger


def log_state_transition(
    from_step: str,
    to_step: str,
    state_summary: str,
    duration_ms: Optional[float] = None,
) -> None:
    """
    记录状态转换

    Args:
        from_step: 源节点
        to_step: 目标节点
        state_summary: 状态摘要
        duration_ms: 执行时长(毫秒)
    """
    logger = get_logger()
    duration_str = f" [{duration_ms:.1f}ms]" if duration_ms else ""
    logger.info(f"[{from_step} → {to_step}]{duration_str} {state_summary}")


def log_agent_action(
    agent_name: str,
    action: str,
    details: Optional[str] = None,
) -> None:
    """
    记录Agent动作

    Args:
        agent_name: Agent名称
        action: 动作描述
        details: 详细信息
    """
    logger = get_logger()
    msg = f"[{agent_name}] {action}"
    if details:
        msg += f" | {details}"
    logger.info(msg)


def log_error(
    component: str,
    error: Exception,
    context: Optional[str] = None,
) -> None:
    """
    记录错误

    Args:
        component: 组件名称
        error: 异常对象
        context: 上下文信息
    """
    logger = get_logger()
    msg = f"[{component}] ERROR: {str(error)}"
    if context:
        msg += f" | Context: {context}"
    logger.error(msg, exc_info=True)


def log_llm_call(
    agent_name: str,
    prompt_tokens: int,
    completion_tokens: int,
    duration_ms: float,
) -> None:
    """
    记录LLM调用

    Args:
        agent_name: Agent名称
        prompt_tokens: 提示词token数
        completion_tokens: 完成token数
        duration_ms: 调用时长(毫秒)
    """
    logger = get_logger()
    total_tokens = prompt_tokens + completion_tokens
    logger.debug(
        f"[{agent_name}] LLM call: {total_tokens} tokens "
        f"({prompt_tokens} prompt + {completion_tokens} completion) "
        f"in {duration_ms:.1f}ms"
    )
