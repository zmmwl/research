"""
配置管理模块

提供系统配置和环境变量管理。
"""

import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class LLMConfig:
    """LLM配置"""

    provider: str = "openai"  # openai, zhipu, anthropic
    model_name: str = "gpt-4o"
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    temperature: float = 0.7
    max_tokens: int = 4096

    def __post_init__(self):
        # 从环境变量获取API密钥
        if not self.api_key:
            if self.provider == "openai":
                self.api_key = os.getenv("OPENAI_API_KEY")
            elif self.provider == "zhipu":
                self.api_key = os.getenv("ZHIPU_API_KEY")
            elif self.provider == "anthropic":
                self.api_key = os.getenv("ANTHROPIC_API_KEY")


@dataclass
class DatabaseConfig:
    """数据库配置"""

    # Mock数据库使用内存存储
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
        config = cls()

        # LLM配置
        provider = os.getenv("LLM_PROVIDER", "openai")
        config.llm.provider = provider
        config.llm.model_name = os.getenv("LLM_MODEL_NAME", "gpt-4o")
        config.llm.base_url = os.getenv("LLM_BASE_URL")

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
