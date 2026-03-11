"""
BaseAgent抽象类

定义所有Agent的统一接口和基础功能。
"""

import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from supply_chain_agent.models.state import SupplyChainState
from supply_chain_agent.utils.config import get_config
from supply_chain_agent.utils.logger import get_logger, log_agent_action, log_error

S = TypeVar("S", bound=SupplyChainState)


class BaseAgent(ABC):
    """
    Agent基类

    所有供应链Agent都需要继承此类，实现run方法。
    """

    def __init__(
        self,
        name: str,
        llm: Optional[BaseChatModel] = None,
    ):
        """
        初始化Agent

        Args:
            name: Agent名称
            llm: LLM实例(可选，如不提供则使用默认配置)
        """
        self.name = name
        self.logger = get_logger()
        self._llm = llm
        self._start_time: Optional[float] = None

    @property
    def llm(self) -> BaseChatModel:
        """获取LLM实例"""
        if self._llm is None:
            config = get_config()
            self._llm = self._create_llm(config)
        return self._llm

    def _create_llm(self, config) -> BaseChatModel:
        """创建LLM实例

        支持:
        - openai: OpenAI GPT系列
        - zhipu: 智谱GLM系列 (兼容OpenAI接口)
        """
        llm_config = config.llm

        # 构建LLM参数
        llm_kwargs = {
            "model": llm_config.model_name,
            "temperature": llm_config.temperature,
            "max_tokens": llm_config.max_tokens,
            "request_timeout": getattr(llm_config, "request_timeout", 120),
        }

        # 根据provider设置不同的配置
        if llm_config.provider == "zhipu":
            # 智谱GLM - 使用配置中的base_url
            llm_kwargs["api_key"] = llm_config.api_key
            llm_kwargs["base_url"] = llm_config.base_url or "https://open.bigmodel.cn/api/coding/paas/v4"
            self.logger.info(f"Using Zhipu GLM: {llm_config.model_name} @ {llm_kwargs['base_url']}")
        elif llm_config.provider == "openai":
            # OpenAI
            llm_kwargs["api_key"] = llm_config.api_key
            if llm_config.base_url:
                llm_kwargs["base_url"] = llm_config.base_url
            self.logger.info(f"Using OpenAI: {llm_config.model_name}")
        else:
            # 默认使用OpenAI兼容接口
            llm_kwargs["api_key"] = llm_config.api_key
            if llm_config.base_url:
                llm_kwargs["base_url"] = llm_config.base_url

        return ChatOpenAI(**llm_kwargs)

    def __call__(self, state: SupplyChainState) -> Dict[str, Any]:
        """
        使Agent可调用，符合LangGraph节点要求

        Args:
            state: 当前状态

        Returns:
            状态更新字典
        """
        self._start_time = time.time()

        try:
            log_agent_action(self.name, "Starting execution")
            result = self.run(state)
            duration_ms = (time.time() - self._start_time) * 1000
            log_agent_action(
                self.name, "Completed", f"Duration: {duration_ms:.1f}ms"
            )
            return result

        except Exception as e:
            log_error(self.name, e, f"State: {state.get('current_step', 'unknown')}")
            return {
                "error_message": f"[{self.name}] {str(e)}",
                "current_step": f"{self.name}_error",
            }

    @abstractmethod
    def run(self, state: SupplyChainState) -> Dict[str, Any]:
        """
        执行Agent逻辑

        Args:
            state: 当前状态

        Returns:
            状态更新字典
        """
        pass

    def update_state(
        self,
        state: SupplyChainState,
        updates: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        创建状态更新字典

        Args:
            state: 当前状态
            updates: 更新内容

        Returns:
            状态更新字典
        """
        # 添加执行路径记录
        if "execution_path" not in updates:
            path = state.get("execution_path", []) or []
            updates["execution_path"] = path + [self.name]

        return updates

    def get_execution_time_ms(self) -> Optional[float]:
        """获取执行时间(毫秒)"""
        if self._start_time:
            return (time.time() - self._start_time) * 1000
        return None


class LLMEnabledAgent(BaseAgent):
    """
    支持LLM调用的Agent基类

    提供LLM调用和Prompt构建的通用功能。
    """

    def __init__(
        self,
        name: str,
        llm: Optional[BaseChatModel] = None,
        system_prompt: Optional[str] = None,
    ):
        """
        初始化Agent

        Args:
            name: Agent名称
            llm: LLM实例
            system_prompt: 系统提示词
        """
        super().__init__(name, llm)
        self.system_prompt = system_prompt or self._default_system_prompt()

    @abstractmethod
    def _default_system_prompt(self) -> str:
        """返回默认系统提示词"""
        pass

    def build_prompt(
        self,
        state: SupplyChainState,
        context: Optional[str] = None,
    ) -> str:
        """
        构建Prompt

        Args:
            state: 当前状态
            context: 额外上下文

        Returns:
            构建好的Prompt
        """
        prompt_parts = [self.system_prompt]

        if context:
            prompt_parts.append(f"\n## 上下文信息\n{context}")

        return "\n".join(prompt_parts)
