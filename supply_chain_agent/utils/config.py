"""
配置管理模块

提供系统配置和环境变量管理，支持OpenAI和智谱GLM切换。
"""

import os
from dataclasses import dataclass, field
from typing import Optional, Literal

# 预设的LLM配置
LLM_PRESETS = {
    "zhipu": {
        "provider": "zhipu",
        # "model_name": "glm-4.7",
        "model_name": "glm-4.7-flash",
        "base_url": "https://open.bigmodel.cn/api/coding/paas/v4",
        # "base_url": "https://open.bigmodel.cn/api/paas/v4/",
        "api_key": "942b9d71715e4c39a069e7eee6d9ed98.1Uv3EAsWT5NMarDa",
        "temperature": 0.7,
        "max_tokens": 4096,
    },
    "openai": {
        "provider": "openai",
        "model_name": "gpt-4o",
        "base_url": None,
        "api_key": None,  # 从环境变量获取
        "temperature": 0.7,
        "max_tokens": 4096,
    },
}


@dataclass
class LLMConfig:
    """LLM配置"""

    provider: Literal["openai", "zhipu", "anthropic"] = "zhipu"  # 默认使用智谱
    model_name: str = "glm-4.7"
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    temperature: float = 0.7
    max_tokens: int = 4096
    request_timeout: int = 120  # 请求超时时间（秒）

    def __post_init__(self):
        # 从环境变量获取API密钥（如果没有预设值）
        if not self.api_key:
            if self.provider == "openai":
                self.api_key = os.getenv("OPENAI_API_KEY")
            elif self.provider == "zhipu":
                self.api_key = os.getenv("ZHIPU_API_KEY")
            elif self.provider == "anthropic":
                self.api_key = os.getenv("ANTHROPIC_API_KEY")

    @classmethod
    def from_preset(cls, preset_name: str) -> "LLMConfig":
        """从预设创建配置"""
        if preset_name not in LLM_PRESETS:
            raise ValueError(f"未知的预设: {preset_name}，可选: {list(LLM_PRESETS.keys())}")
        preset = LLM_PRESETS[preset_name]
        return cls(**preset)


@dataclass
class DatabaseConfig:
    """数据库配置"""

    use_mock: bool = True
    connection_string: Optional[str] = None


@dataclass
class SupplierConfig:
    """供应商API配置"""

    use_mock: bool = True
    api_endpoints: dict = field(default_factory=dict)


@dataclass
class LogisticsConfig:
    """物流API配置"""

    use_mock: bool = True
    api_endpoints: dict = field(default_factory=dict)


@dataclass
class AppConfig:
    """应用总配置"""

    llm: LLMConfig = field(default_factory=LLMConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    supplier: SupplierConfig = field(default_factory=SupplierConfig)
    logistics: LogisticsConfig = field(default_factory=LogisticsConfig)

    # 业务规则配置
    high_value_threshold: float = 50000.0  # 高金额订单阈值(USD)
    low_stock_threshold: float = 0.2  # 低库存阈值(相对于预测需求)
    max_retry_count: int = 3  # 最大重试次数

    @classmethod
    def from_env(cls) -> "AppConfig":
        """从环境变量创建配置"""
        provider = os.getenv("LLM_PROVIDER", "zhipu")  # 默认使用智谱
        return cls.from_preset(provider)

    @classmethod
    def from_preset(cls, preset_name: str) -> "AppConfig":
        """从预设创建配置

        Args:
            preset_name: 预设名称，可选 "zhipu" 或 "openai"
        """
        config = cls()
        config.llm = LLMConfig.from_preset(preset_name)
        return config


# 全局配置实例
_config: Optional[AppConfig] = None


def get_config() -> AppConfig:
    """获取全局配置实例"""
    global _config
    if _config is None:
        _config = AppConfig.from_env()
    return _config


def set_config(config: AppConfig) -> None:
    """设置全局配置"""
    global _config
    _config = config


def use_zhipu() -> None:
    """切换到智谱GLM

    使用示例:
        from supply_chain_agent.utils.config import use_zhipu
        use_zhipu()  # 切换到智谱GLM
    """
    global _config
    _config = AppConfig.from_preset("zhipu")
    print(f"✓ 已切换到智谱GLM: {_config.llm.model_name} @ {_config.llm.base_url}")


def use_openai(api_key: Optional[str] = None) -> None:
    """切换到OpenAI

    Args:
        api_key: OpenAI API密钥，如果不提供则从环境变量读取

    使用示例:
        from supply_chain_agent.utils.config import use_openai
        use_openai("sk-xxx")  # 使用指定的API Key
        # 或
        use_openai()  # 从环境变量 OPENAI_API_KEY 读取
    """
    global _config
    _config = AppConfig.from_preset("openai")
    if api_key:
        _config.llm.api_key = api_key
    print(f"✓ 已切换到OpenAI: {_config.llm.model_name}")
