"""
大模型配置模块

提供统一的模型配置管理，所有大模型相关配置应在此文件中定义。
"""

import os
from dataclasses import dataclass
from typing import Optional

try:
    from dotenv import load_dotenv
    _DOTENV_LOADED = True
except ImportError:
    _DOTENV_LOADED = False
    load_dotenv = lambda: None


class LLMConfigError(Exception):
    """配置错误异常"""
    pass


@dataclass
class ModelConfig:
    """模型配置"""
    name: str           # 模型名称
    api_url: str        # API 地址
    temperature: float  # 温度参数
    max_tokens: int    # 最大输出 tokens


# 预定义模型配置
MODELS = {
    "qwen-long": ModelConfig(
        name="qwen-long-latest",
        api_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        temperature=0.7,
        max_tokens=8192,
    ),
    "qwen-plus": ModelConfig(
        name="qwen-plus",
        api_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        temperature=0.7,
        max_tokens=16384,
    ),
    "qwen-turbo": ModelConfig(
        name="qwen-turbo",
        api_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        temperature=0.7,
        max_tokens=8192,
    ),
}


class LLMConfig:
    """
    大模型统一配置类
    """

    def __init__(self):
        self._api_key: Optional[str] = None
        self._model_name: str = "qwen-long"
        self._model: ModelConfig = MODELS["qwen-long"]

    @property
    def api_key(self) -> str:
        """获取 API Key"""
        if not self._api_key:
            raise ValueError(
                "API Key 未配置。请调用 load_from_env() 或 set_api_key()"
            )
        return self._api_key

    @property
    def model_name(self) -> str:
        """获取模型名称"""
        return self._model_name

    @property
    def api_url(self) -> str:
        """获取 API 地址"""
        return self._model.api_url

    @property
    def temperature(self) -> float:
        """获取温度参数"""
        return self._model.temperature

    @property
    def max_tokens(self) -> int:
        """获取最大 tokens"""
        return self._model.max_tokens

    def load_from_env(self, env_key: str = "DASHSCOPE_API_KEY") -> "LLMConfig":
        """
        从环境变量或文件加载配置
        """
        # 优先从环境变量读取
        self._api_key = os.getenv(env_key)

        # 如果环境变量没有，尝试读取 api_key.txt
        if not self._api_key:
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            key_file = os.path.join(project_root, "api_key.txt")
            if os.path.exists(key_file):
                try:
                    with open(key_file, "r", encoding="utf-8") as f:
                        content = f.read().strip()
                        if content:
                            if "=" in content:
                                self._api_key = content.split("=", 1)[1].strip()
                            else:
                                self._api_key = content
                except (IOError, UnicodeDecodeError):
                    pass

        return self

    def set_api_key(self, api_key: str) -> "LLMConfig":
        """设置 API Key"""
        self._api_key = api_key
        return self

    def set_model(self, model_name: str) -> "LLMConfig":
        """设置使用的模型"""
        if model_name not in MODELS:
            raise ValueError(f"未知模型: {model_name}，可选: {list(MODELS.keys())}")
        self._model_name = model_name
        self._model = MODELS[model_name]
        return self

    def get_headers(self) -> dict:
        """获取请求头"""
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def get_model_info(self) -> dict:
        """获取模型信息"""
        return {
            "model_name": self.model_name,
            "api_url": self.api_url,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

    def validate(self) -> bool:
        """验证配置是否有效"""
        _ = self.api_key
        return True


# 全局默认配置实例
_default_config: Optional[LLMConfig] = None


def get_config() -> LLMConfig:
    """获取全局默认配置（单例模式）"""
    global _default_config
    if _default_config is None:
        _default_config = LLMConfig()
        _default_config.load_from_env()
    return _default_config


def reset_config() -> None:
    """重置全局配置"""
    global _default_config
    _default_config = None
