# Copyright (c) ModelScope Contributors. All rights reserved.
from .deepseek_v3_1 import DeepSeekV31AgentTemplate
from .deepseek_v4 import DeepSeekV4AgentTemplate
from .deepseek_v41 import DeepSeekV41AgentTemplate
from .extra import ReactGRPOAgentTemplate
from .flint import FlintAgentTemplate
from .gemma4 import Gemma4AgentTemplate
from .glm4 import (ChatGLM4AgentTemplate, GLM4_5AgentTemplate, GLM4_7AgentTemplate, GLM4AgentTemplate,
                   GLM5_1AgentTemplate)
from .hermes import HermesAgentTemplate, HunyuanHermesAgentTemplate
from .hy_v3 import HyV3AgentTemplate, HyV3PreviewAgentTemplate
from .kimi_k3 import KimiK3AgentTemplate
from .kimi_k25 import KimiK25AgentTemplate
from .lfm3 import LFM3AgentTemplate
from .ling3 import Ling3AgentTemplate
from .llama import Llama3AgentTemplate, Llama4AgentTemplate
from .minicpm5 import MiniCPM5AgentTemplate
from .minimax_m2 import MinimaxM2AgentTemplate
from .minimax_m3 import MinimaxM3AgentTemplate
from .mistral import Mistral2512AgentTemplate, MistralAgentTemplate
from .nanbeige import NanbeigeAgentTemplate
from .nemotron import Nemotron3_5AgentTemplate
from .qwen import QwenEnAgentTemplate, QwenEnParallelAgentTemplate, QwenZhAgentTemplate, QwenZhParallelAgentTemplate
from .qwen3_coder import Qwen3_5AgentTemplate, Qwen3CoderAgentTemplate
from .qwen4_moe import Qwen4MoeAgentTemplate
from .react import ReactEnAgentTemplate, ReactZnAgentTemplate
from .seed_oss import SeedAgentTemplate
from .spark import Spark2_5AgentTemplate
from .step3_vl import Step3VLAgentTemplate
from .tml import Inkling2LoopAgentTemplate
from .toolbench import ToolBenchAgentTemplate
from .xing4_0 import Xing4_0AgentTemplate
from .youtu import YoutuAgentTemplate

agent_template_map = {
    # ref: https://qwen.readthedocs.io/zh-cn/latest/framework/function_call.html#function-calling-templates
    'react_en': ReactEnAgentTemplate,
    'react_zh': ReactZnAgentTemplate,
    # ref: https://github.com/QwenLM/Qwen-Agent/blob/main/qwen_agent/llm/fncall_prompts/qwen_fncall_prompt.py
    'qwen_en': QwenEnAgentTemplate,
    'qwen_zh': QwenZhAgentTemplate,
    'qwen_en_parallel': QwenEnParallelAgentTemplate,
    'qwen_zh_parallel': QwenZhParallelAgentTemplate,
    'lfm3': LFM3AgentTemplate,
    'qwen3_coder': Qwen3CoderAgentTemplate,
    'qwen3_5': Qwen3_5AgentTemplate,
    'nanbeige': NanbeigeAgentTemplate,
    'qwen4_moe': Qwen4MoeAgentTemplate,
    'hermes': HermesAgentTemplate,
    'hunyuan_hermes': HunyuanHermesAgentTemplate,
    'hy_v3_preview': HyV3PreviewAgentTemplate,
    'hy_v3': HyV3AgentTemplate,
    'toolbench': ToolBenchAgentTemplate,  # ref: https://modelscope.cn/datasets/swift/ToolBench
    'chatglm4': ChatGLM4AgentTemplate,
    'glm4': GLM4AgentTemplate,  # ref: https://modelscope.cn/models/ZhipuAI/GLM-4-9B-0414
    'glm4_5': GLM4_5AgentTemplate,
    'glm4_7': GLM4_7AgentTemplate,
    'glm5_1': GLM5_1AgentTemplate,
    'llama3': Llama3AgentTemplate,
    'llama4': Llama4AgentTemplate,
    # ref: https://huggingface.co/deepseek-ai/DeepSeek-V3.1
    'deepseek_v3_1': DeepSeekV31AgentTemplate,
    # ref: https://modelscope.cn/models/deepseek-ai/DeepSeek-V4-Flash
    'deepseek_v4': DeepSeekV4AgentTemplate,
    'deepseek_v41': DeepSeekV41AgentTemplate,
    'minimax_m2': MinimaxM2AgentTemplate,
    'minimax_m3': MinimaxM3AgentTemplate,
    'seed_oss': SeedAgentTemplate,
    # ref: https://modelscope.cn/models/XHToken/Spark-X2.5-4B
    'spark2_5': Spark2_5AgentTemplate,
    # ref: https://modelscope.cn/models/XingChen-AGI/Xing4.0-29B-A4B
    'xing4_0': Xing4_0AgentTemplate,
    # ref: https://modelscope.cn/models/google/gemma-4-12B-it
    'gemma4': Gemma4AgentTemplate,
    # ref: https://modelscope.cn/models/RecursiveSI/flint
    'flint': FlintAgentTemplate,
    # ref: https://modelscope.cn/models/nv-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
    'nemotron3_5': Nemotron3_5AgentTemplate,
    # extra
    'react_grpo': ReactGRPOAgentTemplate,
    'mistral': MistralAgentTemplate,
    # ref: https://modelscope.cn/models/mistralai/Ministral-3-8B-Instruct-2512
    'mistral_2512': Mistral2512AgentTemplate,
    'youtu': YoutuAgentTemplate,
    'kimi_k25': KimiK25AgentTemplate,
    'kimi_k3': KimiK3AgentTemplate,
    'ling3': Ling3AgentTemplate,
    'step3_vl': Step3VLAgentTemplate,
    'minicpm5': MiniCPM5AgentTemplate,
    'inkling2_loop': Inkling2LoopAgentTemplate,
}
