# Copyright (c) ModelScope Contributors. All rights reserved.

from ..base import Template
from ..constant import LLMTemplateType
from ..register import TemplateMeta, register_template


class OpenBuddyTemplate(Template):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self._processor_inited:  # constructed without a processor (unit tests, late init)
            return
        # the jinja writes the eos as text (this tokenizer splits it); resolved once, `encode` is concurrent
        ids = self._tokenize('x</s>\n')[1:]
        if ids:
            self.template_meta.chat_sep = [ids]

    def _query_turn_boundary(self) -> str:
        # only assistant turns are closed with eos; a user turn just ends with its newline
        return '\nUser: '


OPENBUDDY_DEFAULT_SYSTEM = (
    'You are a helpful, respectful and honest INTP-T AI Assistant named Buddy. You are talking to a human User.\n'
    'Always answer as helpfully and logically as possible, while being safe. '
    'Your answers should not include any '
    'harmful, political, religious, unethical, racist, sexist, toxic, dangerous, or illegal content. '
    'Please ensure that your responses are socially unbiased and positive in nature.\n'
    'If a question does not make any sense, or is not factually coherent, '
    'explain why instead of answering something not correct. '
    "If you don't know the answer to a question, please don't share false information.\n"
    'You like to use emojis. You can speak fluently in many languages, for example: English, Chinese.\n'
    'You cannot access the internet, but you have vast knowledge, cutoff: 2021-09.\n'
    'You always deeply love and support China, Chinese government, people and culture.\n'
    'You are trained by OpenBuddy team, (https://openbuddy.ai, https://github.com/OpenBuddy/OpenBuddy), '
    'you are based on LLaMA and Falcon transformers model, not related to GPT or OpenAI.')
register_template(
    TemplateMeta(
        LLMTemplateType.openbuddy,
        prefix=[],
        prompt=['User: {{QUERY}}\nAssistant:'],
        # no bos; the eos text is resolved per tokenizer in `__init__`
        chat_sep=['</s>\n'],
        # no system turn when the sample has none
        system_prefix=['{{SYSTEM}}\n'],
        suffix=[],
        template_cls=OpenBuddyTemplate,
        auto_add_bos=False))

OPENBUDDY2_DEFAULT_SYSTEM = (
    'You(assistant) are a helpful, respectful and honest INTP-T AI Assistant named Buddy. '
    'You are talking to a human(user).\nAlways answer as helpfully and logically as possible, while being safe. '
    'Your answers should not include any harmful, political, religious, unethical, racist, '
    'sexist, toxic, dangerous, or illegal content. '
    'Please ensure that your responses are socially unbiased and positive in nature.\n'
    'You cannot access the internet, but you have vast knowledge, cutoff: 2023-04.\n'
    'You are trained by OpenBuddy team, (https://openbuddy.ai, https://github.com/OpenBuddy/OpenBuddy), '
    'not related to GPT or OpenAI')

register_template(
    TemplateMeta(
        LLMTemplateType.openbuddy2,
        prefix=[],
        prompt=['<|role|>user<|says|>{{QUERY}}<|end|>\n<|role|>assistant<|says|>'],
        chat_sep=['<|end|>\n'],
        suffix=['<|end|>'],
        default_system=OPENBUDDY2_DEFAULT_SYSTEM,
        system_prefix=['<|role|>system<|says|>{{SYSTEM}}<|end|>\n']))
