# Copyright (c) ModelScope Contributors. All rights reserved.

from ..constant import LLMTemplateType
from ..register import TemplateMeta, register_template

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
        chat_sep=['\n'],
        default_system=OPENBUDDY_DEFAULT_SYSTEM,
        system_prefix=['{{SYSTEM}}\n\n'],
        auto_add_bos=True,
    ))

register_template(
    TemplateMeta(
        LLMTemplateType.openbuddy_v18,
        prefix=[],
        prompt=['User: {{QUERY}}\n'],
        # two user turns are two `User:` blocks; no eos in between
        response_opener=['Assistant: '],
        # the jinja keeps the space before a response but ends the generation prompt at ':'
        strip_opener_whitespace=True,
        chat_sep=['</s>\n'],
        suffix=[],
        system_prefix=['{{SYSTEM}}\n'],
    ))

register_template(
    TemplateMeta(
        LLMTemplateType.openbuddy2,
        prefix=[],
        prompt=['<|role|>user<|says|>{{QUERY}}<|end|>\n'],
        response_opener=['<|role|>assistant<|says|>'],
        chat_sep=['<|end|>\n'],
        suffix=['<|end|>\n'],
        system_prefix=['<|role|>system<|says|>{{SYSTEM}}<|end|>\n'],
    ))
