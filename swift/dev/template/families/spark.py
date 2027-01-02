# Copyright (c) ModelScope Contributors. All rights reserved.
from dataclasses import dataclass, field
from typing import Optional

from ..base import Template
from ..constant import LLMTemplateType
from ..inputs import StdTemplateInputs
from ..register import TemplateMeta, register_template
from ..utils import Prompt

BOS = '<\uff5cstart\u2581of\u2581sentence\uff5c>'
EOS = '<\uff5cend\u2581of\u2581sentence\uff5c>'
# chat_template.jinja hardcodes this system block: it is emitted for every request, and a
# user-provided system message is appended after it instead of replacing it.
spark_builtin_system = 'you are a helpful assistant.'


class Spark2_5Template(Template):

    def _get_system(self, inputs: StdTemplateInputs) -> Optional[str]:
        system = super()._get_system(inputs)
        if system and not inputs.tools:
            # A user system is separated from the builtin one by a blank line. With tools, the
            # separator belongs to the tools block, which is glued to the builtin system.
            system = f'\n\n{system}'
        return system

    def _get_preserve_thinking(self, inputs=None):
        if self._get_chat_template_arg('preserve_thinking', inputs) is None and self.preserve_thinking is None:
            return True
        return super()._get_preserve_thinking(inputs)

    def _swift_encode(self, inputs: StdTemplateInputs):
        # The jinja writes '</think>' right after `<|Bot|>` on every assistant turn that carries no
        # reasoning -- history turns included, not just the one the base prefix logic reaches.
        for message in inputs.messages:
            content = message.get('content')
            assistant_text = message['role'] == 'assistant' and isinstance(content, str)
            if assistant_text and not content.startswith(('<think>', '</think>')):
                message['content'] = '</think>' + content
        return super()._swift_encode(inputs)


@dataclass
class Spark2_5TemplateMeta(TemplateMeta):
    prefix: Prompt = field(default_factory=lambda: [f'{BOS}<|System|>\n{spark_builtin_system}{EOS}'])
    prompt: Prompt = field(default_factory=lambda: [f'{BOS}<|User|>{{{{QUERY}}}}{EOS}'])
    # the jinja writes `<|Bot|>` once, right before the response
    response_opener: Optional[Prompt] = field(default_factory=lambda: [f'{BOS}<|Bot|>'])
    chat_sep: Optional[Prompt] = field(default_factory=lambda: [EOS])
    suffix: Prompt = field(default_factory=lambda: [EOS])
    system_prefix: Optional[Prompt] = field(
        default_factory=lambda: [f'{BOS}<|System|>\n{spark_builtin_system}{{{{SYSTEM}}}}{EOS}'])

    agent_template: str = 'spark2_5'
    # Hybrid thinking: `<think>` opens the reasoning channel, a bare `</think>` closes it
    # immediately, and history turns keep only the bare `</think>`.
    is_thinking: bool = True
    thinking_prefix: str = '<think>'
    non_thinking_prefix: str = '</think>'
    history_thinking_prefix: str = '</think>'


register_template(
    Spark2_5TemplateMeta(
        LLMTemplateType.spark2_5,
        template_cls=Spark2_5Template,
        default_enable_thinking=True,
    ))
