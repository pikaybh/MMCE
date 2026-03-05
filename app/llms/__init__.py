from .anthropic import Anthropic
from .baseline import BaselineModels
from .deepseek import DeepSeek, DeepSeekAI
from .google import GeminiFamily, GeminiAPI
from .lgai import LGAI
from .llava import LlavaModels
from .meta import MetaLlama
from .openai import OpenAI, OpenAIOSS
from .qwen import QwenModels
from .xai import XAI

llm_models = [
    Anthropic(),
    BaselineModels(),
    DeepSeek(), DeepSeekAI(),
    GeminiFamily(),
    GeminiAPI(),
    LGAI(),
    LlavaModels(),
    MetaLlama(),
    OpenAI(), OpenAIOSS(),
    QwenModels(),
    XAI()
]

__all__ = [
    'llm_models',
    # ------- Individual LLM schemas -------
    'Anthropic',
    'BaselineModels',
    'DeepSeek',
    'DeepSeekAI',
    'GeminiFamily',
    'GeminiAPI',
    'LGAI',
    'LlavaModels',
    'MetaLlama',
    'OpenAI',
    'OpenAIOSS',
    'QwenModels',
    'XAI',
]