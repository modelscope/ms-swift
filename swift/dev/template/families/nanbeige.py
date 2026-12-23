# Copyright (c) ModelScope Contributors. All rights reserved.
"""Nanbeige4.3 chat template (see the model's `tokenizer_config.json:chat_template`).

The official jinja wraps every assistant body in a fixed think frame:

    '<think>' + '\n' + reasoning + '\n' + '</think>' + '\n\n' + content

The frame is kept (with empty reasoning) for history without reasoning, and only history
reasoning is dropped when `preserve_thinking=False`. The generic Qwen template drops the frame
entirely and does not replay `reasoning_content`, so this family needs its own renderer.
"""
from dataclasses import dataclass, field
from typing import List, Optional

from ..base import Template
from ..constant import LLMTemplateType
from ..inputs import StdTemplateInputs
from ..register import register_template
from ..utils import Word
from .utils import ChatmlTemplateMeta

THINK_O = '<think>'
THINK_C = '</think>'
DEFAULT_SYSTEM = '你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。'
TOOL_SYSTEM = ('你是一位工具函数调用专家，你会得到一个问题和一组可能的工具函数。根据问题，你需要进行一个或多个函数/工具调用以实现目的，'
               '请尽量尝试探索通过工具解决问题。\n如果没有一个函数可以使用，请直接使用自然语言回复用户。\n'
               '如果给定的问题缺少函数所需的参数，请使用自然语言进行提问，向用户询问必要信息。\n'
               '如果调用结果已经足够回答用户问题，请对历史结果进行总结，使用自然语言回复用户。')


class NanbeigeTemplate(Template):
    """Render assistant turns exactly like Nanbeige's official chat template."""

    def _swift_prepare_inputs(self, inputs: StdTemplateInputs) -> None:
        super()._swift_prepare_inputs(inputs)
        if self.template_backend != 'swift':
            return
        preserve_thinking = self._get_preserve_thinking(inputs)
        last_user = self._get_last_user_index(inputs.messages)
        for i, message in enumerate(inputs.messages):
            if message['role'] != 'assistant' or message.get('content') is None:
                continue
            is_history = i < last_user
            message['content'] = self._assistant_body(message, is_history, preserve_thinking)
            message.pop('reasoning_content', None)
            message.pop('reasoning', None)

    @staticmethod
    def _reasoning_text(reasoning) -> str:
        # The official jinja only reads `reasoning_content` when it is a string.
        return reasoning if isinstance(reasoning, str) else ''

    def _assistant_body(self, message, is_history: bool, preserve_thinking: bool):
        content = message.get('content')
        token_parts = None
        if isinstance(content, list):
            parts = [part for part in content if part is not None]
            if all(isinstance(part, str) for part in parts):
                # Consecutive assistant turns are merged into fragments; fold them as one text.
                content = ''.join(parts)
            else:
                token_parts = parts
                content = ''
        reasoning = self._reasoning_text(message.get('reasoning_content'))
        # Training data may already carry the frame in `content`; split it instead of nesting.
        if not reasoning and content.startswith(THINK_O) and THINK_C in content:
            prefix, _, content = content.partition(THINK_C)
            reasoning = prefix[len(THINK_O):]
            content = content.lstrip('\n')
        reasoning = reasoning.strip()
        if is_history and not preserve_thinking:
            reasoning = ''
        head = f'{THINK_O}\n{reasoning}\n{THINK_C}\n\n'
        if token_parts is not None:
            # Token-backed responses keep their ids; only the frame is prepended.
            return [head] + token_parts
        return head + content.strip()

    def _get_system(self, inputs: StdTemplateInputs) -> Optional[str]:
        system = inputs.system
        tools = inputs.tools
        self.template_meta.check_system(system)
        if not tools:
            return system if system is not None else self.template_meta.default_system
        # The jinja concatenates the default tool prompt with '# Tools' directly and only adds
        # '\n\n' when the caller supplied a system message.
        block = self.agent_template._tools_block(tools)
        if system is None:
            return TOOL_SYSTEM + block
        return f'{system}\n\n{block}'

    def _get_preserve_thinking(self, inputs=None):
        # The official jinja keeps the think frame (preserve_thinking=True) unless told otherwise.
        if self._get_chat_template_arg('preserve_thinking', inputs) is None and self.preserve_thinking is None:
            return True
        return super()._get_preserve_thinking(inputs)

    def _add_non_thinking_prefix(self, inputs, **kwargs) -> None:
        # The think frame is part of `_assistant_body`, not the generic generation-prefix hook.
        return

    def _remove_history_thinking(self, inputs, keep_tool_call_history: bool = False) -> None:
        # `_assistant_body` already drops history reasoning when preserve_thinking is false.
        return


@dataclass
class NanbeigeTemplateMeta(ChatmlTemplateMeta):
    default_system: Optional[str] = DEFAULT_SYSTEM
    auto_add_bos: bool = False
    stop_words: List[Word] = field(default_factory=lambda: ['<|endoftext|>'])
    is_thinking: bool = True
    default_enable_thinking: bool = True
    thinking_prefix: str = f'{THINK_O}\n'
    non_thinking_prefix: str = f'{THINK_O}\n\n{THINK_C}\n\n'
    agent_template: str = 'nanbeige'


register_template(NanbeigeTemplateMeta(LLMTemplateType.nanbeige, template_cls=NanbeigeTemplate))
