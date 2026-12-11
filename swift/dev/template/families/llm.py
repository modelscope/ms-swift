# Copyright (c) ModelScope Contributors. All rights reserved.
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from ..base import Template
from ..constant import LLMTemplateType, MLLMTemplateType
from ..inputs import StdTemplateInputs
from ..register import TemplateMeta, register_template
from ..runtime import get_env_args
from ..utils import Prompt
from .llama import Llama3_2Template, Llama3_2TemplateMeta
from .qwen import Qwen2VLTemplate, QwenTemplateMeta
from .utils import DEFAULT_SYSTEM, ChatmlTemplateMeta


class Ling3Template(Template):

    def _non_thinking_prefix_start(self, messages) -> int:
        # the jinja puts the empty think block on every assistant turn, history included
        return -1

    def _get_system(self, inputs):
        system = super()._get_system(inputs)
        if system and ('detailed thinking on' in system or 'detailed thinking off' in system):
            return system
        option = 'on' if self._get_enable_thinking(inputs) else 'off'
        return (system + '\n' if system else '') + 'detailed thinking ' + option

    def _get_preserve_thinking(self, inputs=None):
        explicit = self._get_chat_template_arg('preserve_thinking', inputs)
        if explicit is None and self.preserve_thinking is None:
            return True
        return super()._get_preserve_thinking(inputs)

    def _post_collate(self, inputs):
        if self.padding_free and not self.use_megatron:
            from ...model.loader._ling3_compat import get_packed_seq_params

            inputs.update(get_packed_seq_params(inputs['position_ids']))
        return inputs


register_template(
    TemplateMeta(
        'ling3',
        prefix=['<role>SYSTEM</role><|role_end|>'],
        system_prefix=['<role>SYSTEM</role>{{SYSTEM}}<|role_end|>'],
        prompt=['<role>HUMAN</role>{{QUERY}}<|role_end|>'],
        response_opener=['<role>ASSISTANT</role>\n'],
        chat_sep=['<|role_end|>'],
        suffix=['<|role_end|>'],
        template_cls=Ling3Template,
        is_thinking=True,
        thinking_prefix='<think>',
        non_thinking_prefix='<think></think>',
        train_final_think_block='<think></think>',
        default_enable_thinking=True,
        agent_template='ling3',
    ))

register_template(
    TemplateMeta(
        LLMTemplateType.default,
        prefix=[],
        prompt=['### Human:\n{{QUERY}}\n\n### Assistant:\n'],
        chat_sep=['\n\n'],
        default_system=DEFAULT_SYSTEM,
        system_prefix=['{{SYSTEM}}\n\n'],
        auto_add_bos=True,
    ))

register_template(
    TemplateMeta(
        LLMTemplateType.modelscope_agent,
        prefix=[],
        prompt=[' \n\n<|user|>:{{QUERY}} \n\n<|assistant|>:'],
        chat_sep=[],
        suffix=[' \n\n</s>'],
        system_prefix=[' \n\n<|system|>:{{SYSTEM}}'],
        default_system=DEFAULT_SYSTEM,
    ))


class GMETemplate(Qwen2VLTemplate):

    def _preprocess_inputs(self, inputs: StdTemplateInputs) -> None:
        super()._preprocess_inputs(inputs)
        if inputs.messages[-1]['role'] != 'assistant':
            inputs.messages.append({'role': 'assistant', 'content': ''})
        return inputs

    def _swift_encode(self, inputs: StdTemplateInputs):
        res, loss, answer_len = super()._swift_encode(inputs)
        # modeling_gme_qwen2vl.py::embed hard-codes the '...assistant\n<|endoftext|>' tail;
        # at inference the suffix never lands, so append it for the last-token pooling head.
        if not self.is_training and (not res or res[-1] != '<|endoftext|>'):
            res.append('<|endoftext|>')
            loss.append(0.0)
        return res, loss, answer_len


register_template(QwenTemplateMeta(MLLMTemplateType.qwen2_gme, template_cls=GMETemplate, suffix=['<|endoftext|>']))


class JinaRerankerM0Template(Qwen2VLTemplate):
    SCORE_TOKEN_ID = 100

    def _preprocess_inputs(self, inputs: StdTemplateInputs) -> None:
        super()._preprocess_inputs(inputs)
        instruction = ''
        if inputs.system is not None:
            instruction = inputs.system
            inputs.system = None
        query = inputs.messages[0]['content']
        document = inputs.messages[1]['content']
        # modeling.py::formatting_prompts_func joins document, then query, each as "**X**:\n<text>",
        # and puts the optional prefix on its own line in front -- do not reorder to query-first.
        parts = []
        if instruction:
            parts.append(instruction)
        parts.append('**Document**:\n' + document)
        parts.append('**Query**:\n' + query)
        inputs.messages = [{'role': 'user', 'content': '\n'.join(parts)}]
        return inputs

    def _swift_encode(self, inputs: StdTemplateInputs):
        res, loss, answer_len = super()._swift_encode(inputs)
        # compute_score appends the model's score token to every pair after tokenization; the
        # linear head reads the hidden state of that token, so the sequence must end with it.
        if not self.is_training and self.SCORE_TOKEN_ID not in (res[-1:] or []):
            res.append([self.SCORE_TOKEN_ID])
            loss.append(0.0)
        return res, loss, answer_len


register_template(
    TemplateMeta(
        MLLMTemplateType.jina_reranker_m0,
        template_cls=JinaRerankerM0Template,
        prefix=[],
        chat_sep=[],
        prompt=['{{QUERY}}'],
    ))

register_template(
    TemplateMeta(LLMTemplateType.baichuan, prefix=['{{SYSTEM}}'], prompt=[[195], '{{QUERY}}', [196]], chat_sep=[]))

register_template(
    TemplateMeta(
        LLMTemplateType.baichuan_m1,
        prefix=[],
        prompt=['<C_Q>{{QUERY}}'],
        response_opener=['<C_A>'],
        chat_sep=[],
        suffix=[],
        system_prefix=['<B_SYS>{{SYSTEM}}'],
    ))

# The official jinja renders a system message as an empty string (the format has no
# system slot) and emits no bos/eos.
register_template(
    TemplateMeta(
        LLMTemplateType.numina,
        prefix=[],
        prompt=['### Problem: {{QUERY}}\n'],
        response_opener=['### Solution: '],
        chat_sep=['\n'],
        suffix=[],
        system_prefix=[],
    ))

register_template(
    TemplateMeta(
        LLMTemplateType.mistral_nemo,
        prefix=['<s>[INST] '],
        prompt=['{{SYSTEM}}\n\n', '{{QUERY}}[/INST]'],
        # the jinja opens every response with a space after '[/INST]', but leaves the generation
        # prompt ending at '[/INST]'
        response_opener=[' '],
        opener_on_generation_prompt=False,
        chat_sep=['</s>[INST] '],
        suffix=['</s>'],
    ))

register_template(
    TemplateMeta(
        LLMTemplateType.xverse,
        prefix=['{{SYSTEM}}'],
        prompt=['Human: {{QUERY}}\n\nAssistant: '],
        chat_sep=[['eos_token_id']],
    ))


class YuanTemplate(Template):

    def _swift_encode(self, inputs: StdTemplateInputs):
        res_context_list, loss_scale_list, answer_len = super()._swift_encode(inputs)
        if not self.is_training:
            # The official jinja ends the conversation's last message with <sep> instead of
            # <n>; during inference that last message is the final query block.
            last = res_context_list[-1] if res_context_list else None
            if isinstance(last, str) and last.endswith('<n>'):
                res_context_list[-1] = last[:-len('<n>')] + '<sep>'
        return res_context_list, loss_scale_list, answer_len


register_template(
    TemplateMeta(
        LLMTemplateType.yuan,
        prefix=[],
        prompt=['{{QUERY}}<n>'],
        chat_sep=['<n>'],
        suffix=['<sep>'],
        system_prefix=['{{SYSTEM}}\n'],
        template_cls=YuanTemplate,
    ))
register_template(
    TemplateMeta(
        LLMTemplateType.ziya,
        prefix=[['bos_token_id'], '{{SYSTEM}}'],
        prompt=['<human>:{{QUERY}}\n<bot>:'],
        chat_sep=['\n'],
    ))

register_template(
    TemplateMeta(
        LLMTemplateType.skywork,
        prefix=['<s>{{SYSTEM}}'],
        prompt=['</s><s>[USER]{{QUERY}}[SEP][BOT]'],
        chat_sep=None,
        suffix=['[SEP]</s>'],
    ))

register_template(
    Llama3_2TemplateMeta(
        LLMTemplateType.skywork_o1,
        # no baked-in default system: the official jinja renders only the date block when the
        # conversation carries no system message, and callers pass their own system otherwise
        template_cls=Llama3_2Template,
    ))

register_template(
    TemplateMeta(
        LLMTemplateType.bluelm,
        prefix=[['bos_token_id'], '{{SYSTEM}}'],
        prompt=['[|Human|]:{{QUERY}}[|AI|]:'],
        chat_sep=[],
    ))

register_template(
    TemplateMeta(
        LLMTemplateType.codefuse_codellama,
        prefix=['{{SYSTEM}}'],
        prompt=['<|role_start|>human<|role_end|>{{QUERY}}<|role_start|>bot<|role_end|>'],
        chat_sep=[],
    ))

register_template(
    TemplateMeta(
        LLMTemplateType.codefuse,
        prefix=[],
        prompt=['<s>human\n{{QUERY}}\n<s>bot\n'],
        chat_sep=[['eos_token_id'], '\n'],
        system_prefix=['<s>system\n{{SYSTEM}}\n'],
    ))

register_template(
    TemplateMeta(
        LLMTemplateType.zephyr,
        prefix=[],
        # the opener belongs to the assistant turn: consecutive user messages render their own
        # query blocks and share one opener, the way the official jinja does
        prompt=['<|user|>\n{{QUERY}}</s>\n'],
        response_opener=['<|assistant|>\n'],
        chat_sep=['</s>\n'],
        suffix=['</s>\n'],
        system_prefix=['<|system|>\n{{SYSTEM}}</s>\n'],
    ))

register_template(
    TemplateMeta(
        LLMTemplateType.sus,
        prefix=['{{SYSTEM}}'],
        prompt=['### Human: {{QUERY}}\n\n### Assistant: '],
        chat_sep=['<|endoftext|>'],
        suffix=['<|endoftext|>'],
    ))

register_template(
    TemplateMeta(
        LLMTemplateType.orion,
        prefix=['<s>{{SYSTEM}}'],
        prompt=['Human: {{QUERY}}\n\nAssistant: </s>'],
        chat_sep=['</s>'],
        suffix=['</s>'],
    ))


@dataclass
class TeleChatTemplateMeta(TemplateMeta):
    prefix: Prompt = field(default_factory=list)
    prompt: Prompt = field(default_factory=lambda: [['user_token_id'], '{{QUERY}}', ['bot_token_id']])
    chat_sep: Optional[Prompt] = field(default_factory=lambda: [['eos_token_id']])
    suffix: Prompt = field(default_factory=lambda: [['eos_token_id']])
    system_prefix: Optional[Prompt] = field(default_factory=lambda: ['<_system>{{SYSTEM}}\n'])
    auto_add_bos: bool = True


register_template(TeleChatTemplateMeta(LLMTemplateType.telechat))

telechat_system = '你是中国电信星辰语义大模型，英文名是TeleChat，你是由中电信人工智能科技有限公司和中国电信人工智能研究院（TeleAI）研发的人工智能助手。'  # noqa: E501
register_template(TeleChatTemplateMeta(LLMTemplateType.telechat2, default_system=telechat_system))


# Flint's `chat_template.jinja` writes role markers without any separator, keeps optional reasoning
# inline at the start of the assistant turn, and ends a turn with `<|end_of_text|>`. There is no
# thinking switch and no default system prompt: the model decides per turn whether to reason.
class FlintTemplate(Template):
    # The checkpoint's four `eos_token_id` entries: the end of turn, plus the three role markers
    # that also end a turn. All four must be dropped from the answer, but the generic stop handling
    # only knows `tokenizer.eos_token_id` and the template suffix, i.e. `<|end_of_text|>`.
    stop_tokens = ['<|end_of_text|>', '<|user|>', '<|observation|>', '<|developer|>']

    def decode_generate_ids(self, generate_ids, **kwargs):
        stop_token_ids = {self._tokenize(token)[0] for token in self.stop_tokens}
        while generate_ids and generate_ids[-1] in stop_token_ids:
            generate_ids = generate_ids[:-1]
        return super().decode_generate_ids(generate_ids, **kwargs)


register_template(
    TemplateMeta(
        LLMTemplateType.flint,
        prefix=[],
        system_prefix=['<|system|>{{SYSTEM}}'],
        prompt=['<|user|>{{QUERY}}<|assistant|>'],
        chat_sep=[],
        suffix=['<|end_of_text|>'],
        # No BOS for chat, matching the reference tokenizer (`add_bos_token: false`).
        auto_add_bos=False,
        template_cls=FlintTemplate,
        agent_template='flint',
        # Generation already stops on the role markers through the checkpoint's `eos_token_id`,
        # and FlintTemplate drops them from the response; nothing to add.
    ))


class Xing4_0Template(Template):
    """ref: https://modelscope.cn/models/XingChen-AGI/Xing4.0-29B-A4B (chat_template.jinja)"""

    def __init__(self, *args, **kwargs):
        if not kwargs.get('use_chat_template', True) and kwargs.get('enable_thinking') is None:
            meta = kwargs.get('template_meta') if 'template_meta' in kwargs else args[1]
            kwargs['enable_thinking'] = meta.default_enable_thinking
        super().__init__(*args, **kwargs)

    def _get_preserve_thinking(self, inputs=None):
        # The official jinja drops the reasoning of historical turns; match it so the rendered
        # prompt is byte-for-byte identical to chat_template.jinja in every mode.
        if self._get_chat_template_arg('preserve_thinking', inputs) is None and self.preserve_thinking is None:
            return False
        return super()._get_preserve_thinking(inputs)

    def _non_thinking_prefix_start(self, messages) -> int:
        # The jinja splits assistant turns at the last user message: earlier ones close the thinking
        # channel with a bare `</think>`, later ones (tool-call turns included) open and close it.
        return self._get_last_user_index(messages)


register_template(
    TemplateMeta(
        LLMTemplateType.xing4_0,
        prefix=['<_system>'],
        system_prefix=['<_system>{{SYSTEM}}'],
        prompt=['<_user>{{QUERY}}'],
        # the opener belongs to the response, so a run of consecutive user turns gets one only
        # before the answer
        response_opener=['<_bot>'],
        chat_sep=['<_end>\n'],
        suffix=['<_end>\n'],
        template_cls=Xing4_0Template,
        agent_template='xing4_0',
        is_thinking=True,
        default_enable_thinking=True,
        thinking_prefix='<think>\n',
        non_thinking_prefix='</think>',
        history_thinking_prefix='</think>',
        # an assistant turn at or after the last user message opens and closes the thinking channel
        train_final_think_block='<think>\n\n</think>',
    ))


class Olmo3Template(Template):
    # Packed/padding-free paths do not preserve Olmo3's separate
    # sliding-window and full-attention masks.
    support_padding_free = False

    def _preprocess_inputs(self, inputs: StdTemplateInputs) -> None:
        # The official Think template uses its own function_calls/environment
        # protocol. Do not silently apply another model's agent format to it.
        if inputs.is_multimodal:
            raise ValueError('olmo3 only supports text conversations; images, videos and audio are not supported.')
        if inputs.tools or inputs.extra_kwargs.get('functions') is not None or any(
                message['role'] not in {'user', 'assistant'} or any(
                    message.get(key) is not None for key in ['functions', 'function_calls', 'tool_calls'])
                for message in inputs.messages):
            raise ValueError('olmo3 currently supports text-only user/assistant conversations without tools.')
        super()._preprocess_inputs(inputs)


# https://huggingface.co/allenai/Olmo-3-7B-Think/blob/main/chat_template.jinja
_OLMO3_NO_TOOLS = ' You do not currently have access to any functions. <functions></functions>'
register_template(
    ChatmlTemplateMeta(
        LLMTemplateType.olmo3,
        template_cls=Olmo3Template,
        # An explicitly empty system still receives the official function notice.
        prefix=['<|im_start|>system\n' + _OLMO3_NO_TOOLS + '<|im_end|>\n'],
        system_prefix=['<|im_start|>system\n{{SYSTEM}}' + _OLMO3_NO_TOOLS + '<|im_end|>\n'],
        default_system=('You are OLMo, a helpful function-calling AI assistant built by Ai2. '
                        'Your date cutoff is November 2024, and your model weights are available at '
                        'https://huggingface.co/allenai.'),
        # Historical assistant turns end in im_end; the final response ends in EOS.
        suffix=[['eos_token_id']],
        auto_add_bos=False,
        is_thinking=True,
        force_thinking=True,
        thinking_prefix='<think>',
    ))

DBRX_SYSTEM = (
    'You are DBRX, created by Databricks. You were last updated in December 2023. '
    'You answer questions based on information available up to that point.\n'
    'YOU PROVIDE SHORT RESPONSES TO SHORT QUESTIONS OR STATEMENTS, '
    'but provide thorough responses to more complex and open-ended questions.\n'
    'You assist with various tasks, from writing to coding (using markdown for code blocks '
    '— remember to use ``` with code, JSON, and tables).\n'
    '(You do not have real-time data access or code execution capabilities.'
    ' You avoid stereotyping and provide balanced perspectives on controversial topics. '
    'You do not provide song lyrics, poems, or news articles and do not divulge details of your training data.)\n'
    'This is your system prompt, guiding your responses. Do not reference it, just respond to the user. '
    'If you find yourself talking about this message, stop. You should be responding appropriately '
    'and usually that means not mentioning this.\n'
    'YOU DO NOT MENTION ANY OF THIS INFORMATION ABOUT YOURSELF UNLESS THE INFORMATION IS DIRECTLY '
    "PERTINENT TO THE USER'S QUERY.")

register_template(ChatmlTemplateMeta(LLMTemplateType.dbrx, default_system=DBRX_SYSTEM, suffix=['<|im_end|>']))

register_template(
    TemplateMeta(
        LLMTemplateType.mengzi,
        prefix=[],
        prompt=['输入：{{QUERY}}输出：\n'],
        chat_sep=[],
        system_prefix=['指令：{{SYSTEM}}'],
    ))

register_template(
    TemplateMeta(
        LLMTemplateType.c4ai,
        prefix=['<BOS_TOKEN>'],
        prompt=['<|START_OF_TURN_TOKEN|><|USER_TOKEN|>{{QUERY}}<|END_OF_TURN_TOKEN|>'],
        response_opener=['<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>'],
        chat_sep=['<|END_OF_TURN_TOKEN|>'],
        suffix=['<|END_OF_TURN_TOKEN|>'],
        system_prefix=['<BOS_TOKEN><|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>{{SYSTEM}}<|END_OF_TURN_TOKEN|>'],
    ))

register_template(
    TemplateMeta(
        LLMTemplateType.wizardlm2,
        prefix=['{{SYSTEM}}'],
        prompt=['User:\n{{QUERY}}\n\nAssistant:\n'],
        chat_sep=['\n\n'],
        suffix=['</s>'],
    ))

_wizardlm2_system = ('A chat between a curious user and an artificial intelligence assistant. '
                     "The assistant gives helpful, detailed, and polite answers to the user's questions.")


class WizardLM2MoeTemplate(Template):

    def _swift_encode(self, inputs: StdTemplateInputs):
        # the jinja prefixes the first query with ' USER: ' and every later one with '\nUSER: ',
        # so a run of consecutive users becomes several USER lines under one ASSISTANT opener
        seen_user = False
        for message in inputs.messages:
            if message['role'] == 'user' and isinstance(message.get('content'), str):
                prefix = '\nUSER: ' if seen_user else ' USER: '
                message['content'] = prefix + message['content'].strip()
                seen_user = True
        return super()._swift_encode(inputs)

    def _get_response_prefix(self, inputs=None):
        explicit = None if inputs is None else inputs.chat_template_kwargs.get('response_prefix')
        if explicit is not None:
            return explicit
        if self.response_prefix is not None:
            return self.response_prefix
        # the generation prompt ends with ' ASSISTANT:' (no trailing space)
        return ' ASSISTANT:'


register_template(
    TemplateMeta(
        LLMTemplateType.wizardlm2_moe,
        prefix=['{{SYSTEM}}'],
        prompt=['{{QUERY}}'],
        response_opener=[' ASSISTANT: '],
        # the generation prompt carries ' ASSISTANT:' alone (see _get_response_prefix)
        opener_on_generation_prompt=False,
        chat_sep=['</s>'],
        suffix=['</s>'],
        default_system=_wizardlm2_system,
        template_cls=WizardLM2MoeTemplate,
    ))

register_template(
    TemplateMeta(
        LLMTemplateType.atom,
        prefix=['{{SYSTEM}}'],
        prompt=['<s>Human: {{QUERY}}\n</s><s>Assistant: '],
        chat_sep=['</s>'],
        suffix=['</s>'],
    ))

register_template(
    TemplateMeta(
        LLMTemplateType.aya,
        prefix=['<BOS_TOKEN>'],
        prompt=['<|START_OF_TURN_TOKEN|><|USER_TOKEN|>{{QUERY}}<|END_OF_TURN_TOKEN|>'],
        response_opener=['<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>'],
        chat_sep=['<|END_OF_TURN_TOKEN|>'],
        suffix=['<|END_OF_TURN_TOKEN|>'],
        system_prefix=['<BOS_TOKEN><|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>{{SYSTEM}}<|END_OF_TURN_TOKEN|>'],
    ))

register_template(
    TemplateMeta(
        LLMTemplateType.ling,
        prefix=[],
        system_prefix=['<role>SYSTEM</role>{{SYSTEM}}'],
        prompt=['<role>HUMAN</role>{{QUERY}}'],
        response_opener=['<role>ASSISTANT</role>'],
        # turns are separated by the end-of-text marker like the final response is
        chat_sep=['<|endoftext|>'],
        suffix=['<|endoftext|>'],
    ))

register_template(
    QwenTemplateMeta(
        LLMTemplateType.mimo_rl,
        default_system='You are MiMo, an AI assistant developed by Xiaomi.',
    ))

register_template(
    TemplateMeta(
        LLMTemplateType.dots1,
        prefix=['<|system|><|endofsystem|>'],
        # the official template always renders the system block; with no system message
        # it is empty, so prefix carries the bare block and system_prefix fills it
        system_prefix=['<|system|>{{SYSTEM}}<|endofsystem|>'],
        prompt=['<|userprompt|>{{QUERY}}<|endofuserprompt|>'],
        response_opener=['<|response|>'],
        chat_sep=['<|endofresponse|>'],
        suffix=['<|endofresponse|>'],
    ))


class HunyuanMoeTemplate(Template):
    """The jinja prefixes '<|startoftext|>' to every user turn except the first one.

    The first turn's marker comes from prefix / system_prefix, and chat_sep no longer carries it,
    so a user turn following another user turn (no assistant between) still gets its marker.
    """

    def _swift_prepare_inputs(self, inputs):
        super()._swift_prepare_inputs(inputs)
        seen_user = False
        for message in inputs.messages:
            if message['role'] != 'user':
                continue
            if seen_user and isinstance(message['content'], str):
                message['content'] = '<|startoftext|>' + message['content']
            seen_user = True


register_template(
    TemplateMeta(
        LLMTemplateType.hunyuan_moe,
        prefix=['<|startoftext|>'],
        system_prefix=['<|startoftext|>{{SYSTEM}}<|extra_4|>'],
        prompt=['{{QUERY}}<|extra_0|>'],
        chat_sep=['<|eos|>'],
        suffix=['<|eos|>'],
        template_cls=HunyuanMoeTemplate,
    ))


class HunyuanTemplate(Template):

    def _remove_thinking_content(self, content: str) -> str:
        content = content.split('<answer>')[-1].rstrip()
        if content.endswith('</answer>'):
            content = content[:-len('</answer>')]
        return self.template_meta.history_thinking_prefix + content.strip()


register_template(
    TemplateMeta(
        LLMTemplateType.hunyuan,
        prefix=['<｜hy_begin▁of▁sentence｜>'],
        system_prefix=['<｜hy_begin▁of▁sentence｜>{{SYSTEM}}<｜hy_place▁holder▁no▁3｜>'],
        prompt=['<｜hy_User｜>{{QUERY}}<｜hy_Assistant｜>'],
        chat_sep=['<｜hy_place▁holder▁no▁2｜>'],
        suffix=['<｜hy_place▁holder▁no▁2｜>'],
        template_cls=HunyuanTemplate,
        is_thinking=True,
        non_thinking_prefix='<think>\n\n</think>\n',
        agent_template='hunyuan_hermes',
        default_enable_thinking=True,
    ))


class HyV3PreviewTemplate(Template):
    HYTK = ''

    def _swift_encode(self, inputs: StdTemplateInputs):
        # the official jinja bakes the empty thinking block into every response, history turns
        # included; a turn that arrives with a think block already keeps it
        block = self.template_meta.non_thinking_prefix
        if block:
            for message in inputs.messages:
                if message['role'] == 'assistant':
                    content = message.get('content')
                    if isinstance(content, str) and not content.startswith('<think'):
                        message['content'] = block + content
        return super()._swift_encode(inputs)

    def _remove_thinking_content(self, content: str, thinking_suffix='</think>') -> str:
        # this family closes the block with '<slash>think{HYTK}>', not plain '</think>': the base
        # split would miss it and the history prefix would stack on top of the block already added
        content = content.split(f'</think{self.HYTK}>')[-1].strip()
        return self.template_meta.history_thinking_prefix + content

    def _get_response_prefix(self, inputs=None):
        # the generation prompt carries the same block: the jinja marks it according to
        # reasoning_effort (empty think block for no_think, the bare opener otherwise)
        explicit = None if inputs is None else inputs.chat_template_kwargs.get('response_prefix')
        if explicit is not None:
            return explicit
        if self.response_prefix is not None:
            return self.response_prefix
        if not self.use_chat_template:
            return ''
        if self._get_enable_thinking(inputs):
            return self.template_meta.thinking_prefix or None
        return self.template_meta.non_thinking_prefix

    def init_env_args(self):
        super().init_env_args()
        # reasoning_effort: "no_think", "low", "high" (deep chain-of-thought)
        # TODO: sample level
        self.reasoning_effort = get_env_args('reasoning_effort', str, None)
        if self.reasoning_effort is None:
            self.reasoning_effort = 'high' if self.enable_thinking else 'no_think'
        self.enable_thinking = self.reasoning_effort != 'no_think'
        self.chat_template_kwargs['reasoning_effort'] = self.reasoning_effort

    def _get_enable_thinking(self, inputs=None):
        reasoning_effort = None if inputs is None else inputs.chat_template_kwargs.get('reasoning_effort')
        if reasoning_effort is not None:
            return reasoning_effort != 'no_think'
        return super()._get_enable_thinking(inputs)

    def _get_system(self, inputs):
        system = super()._get_system(inputs)
        reasoning_effort = inputs.chat_template_kwargs.get('reasoning_effort')
        if reasoning_effort is None:
            reasoning_effort = self.reasoning_effort
        if inputs.tools:
            # For tool calls, append reasoning_mode after </tool_calls> in the tool instruction
            system = system.replace(
                f'you should print </tool_calls{self.HYTK}>',
                f'you should print </tool_calls{self.HYTK}><｜reasoning_mode{self.HYTK}｜>'
                f'reasoning_effort:{reasoning_effort}',
            )
        else:
            # For non-tool calls, append reasoning_mode to the system/prefix area
            mode_str = f'<｜reasoning_mode{self.HYTK}｜>reasoning_effort:{reasoning_effort}'
            system = (system or '') + mode_str
        return system


register_template(
    TemplateMeta(
        LLMTemplateType.hy_v3_preview,
        prefix=['<｜hy_begin▁of▁sentence｜>'],
        system_prefix=['<｜hy_begin▁of▁sentence｜>{{SYSTEM}}'],
        prompt=['<｜hy_User｜>{{QUERY}}'],
        response_opener=['<｜hy_Assistant｜>'],
        chat_sep=['<｜hy_eos｜>'],
        # the official jinja closes the conversation without a trailing eos, like hy_v3
        suffix=[],
        template_cls=HyV3PreviewTemplate,
        is_thinking=True,
        thinking_prefix='<think>',
        # the jinja defaults to reasoning_effort=no_think and renders the empty block on every
        # response; declaring it also keeps the default enable_thinking at False
        non_thinking_prefix='<think></think>',
        history_thinking_prefix='<think></think>',
        agent_template='hy_v3_preview',
        default_enable_thinking=False,
    ))


class HyV3Template(HyV3PreviewTemplate):
    HYTK = ':opensource'

    def _get_preserve_thinking(self, inputs=None):
        explicit = self._get_chat_template_arg('preserve_thinking', inputs)
        if explicit is None and self.preserve_thinking is None and inputs is not None and inputs.tools:
            return True
        return super()._get_preserve_thinking(inputs)


register_template(
    TemplateMeta(
        LLMTemplateType.hy_v3,
        prefix=['<｜hy_begin_of_sentence:opensource｜>'],
        system_prefix=['<｜hy_begin_of_sentence:opensource｜>{{SYSTEM}}'],
        prompt=['<｜hy_User:opensource｜>{{QUERY}}'],
        response_opener=['<｜hy_Assistant:opensource｜>'],
        chat_sep=['<｜hy_eos:opensource｜>'],
        # the official jinja closes the conversation without a trailing eos: only the
        # separators between rounds carry '<｜hy_eos:opensource｜>'
        suffix=[],
        template_cls=HyV3Template,
        is_thinking=True,
        thinking_prefix='<think:opensource>',
        non_thinking_prefix='<think:opensource></think:opensource>',
        history_thinking_prefix='<think:opensource></think:opensource>',
        agent_template='hy_v3',
        default_enable_thinking=False,
    ))


class GptTemplate(Template):
    support_padding_free = False

    def _get_gpt_oss_prefix(self):
        today = datetime.now().strftime('%Y-%m-%d')
        return ('<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n'
                f'Knowledge cutoff: 2024-06\nCurrent date: {today}\n\nReasoning: medium\n\n'
                '# Valid channels: analysis, commentary, final. '
                'Channel must be included for every message.<|end|>')

    def _swift_prepare_inputs(self, inputs: StdTemplateInputs):
        super()._swift_prepare_inputs(inputs)
        messages = inputs.messages
        if self.use_chat_template:
            if inputs.system is None:
                inputs.system = self._get_gpt_oss_prefix()
            elif not inputs.system.startswith('<|start|>'):
                # the jinja renders the developer message followed by a blank line in the gpt-oss
                # template; the internvl variant closes it right after the instructions
                separator = '\n\n' if self.template_meta.developer_trailing_newline else ''
                inputs.system = self._get_gpt_oss_prefix() + (
                    f'<|start|>developer<|message|># Instructions\n\n{inputs.system}{separator}<|end|>')
            for _i, message in enumerate(messages):
                if message['role'] == 'assistant' and isinstance(message['content'], str):
                    if not message['content'].startswith('<|channel|>'):
                        message['content'] = '<|channel|>final<|message|>' + message['content']


@dataclass
class GptOssTemplateMeta(TemplateMeta):
    prefix: Prompt = field(default_factory=lambda: ['{{SYSTEM}}'])
    prompt: Prompt = field(default_factory=lambda: ['<|start|>user<|message|>{{QUERY}}<|end|>'])
    response_opener: Optional[Prompt] = field(default_factory=lambda: ['<|start|>assistant'])
    chat_sep: Optional[Prompt] = field(default_factory=lambda: ['<|end|>'])
    suffix: Prompt = field(default_factory=lambda: ['<|return|>'])
    #: blank line between the developer instructions and '<|end|>' (gpt-oss; internvl omits it)
    developer_trailing_newline: bool = True


register_template(GptOssTemplateMeta(LLMTemplateType.gpt_oss, template_cls=GptTemplate))


class LongchatTemplate(Template):

    def _swift_encode(self, inputs: StdTemplateInputs):
        # the jinja numbers user messages by their position in the conversation, which differs
        # from the round index when several users share one round
        index = 0
        for message in inputs.messages:
            if message['role'] == 'user' and isinstance(message.get('content'), str):
                message['content'] = f"[Round {index}] USER:{message['content']} "
                index += 1
        return super()._swift_encode(inputs)


register_template(
    TemplateMeta(
        LLMTemplateType.longchat,
        prefix=[],
        system_prefix=['SYSTEM:{{SYSTEM}} '],
        prompt=['{{QUERY}}'],
        response_opener=['ASSISTANT:'],
        chat_sep=['</longcat_s> '],
        suffix=['</longcat_s>'],
        template_cls=LongchatTemplate,
    ))

register_template(
    TemplateMeta(
        LLMTemplateType.ling2,
        prefix=['<role>SYSTEM</role>detailed thinking off<|role_end|>'],
        system_prefix=['<role>SYSTEM</role>{{SYSTEM}}\ndetailed thinking off<|role_end|>'],
        prompt=['<role>HUMAN</role>{{QUERY}}<|role_end|>'],
        response_opener=['<role>ASSISTANT</role>'],
        chat_sep=['<|role_end|>'],
        suffix=['<|role_end|>'],
    ))

register_template(
    TemplateMeta(
        LLMTemplateType.ring2,
        prefix=[],
        system_prefix=['<role>SYSTEM</role>{{SYSTEM}}'],
        prompt=['<role>HUMAN</role>{{QUERY}}'],
        response_opener=['<role>ASSISTANT</role>'],
        chat_sep=[],
        suffix=[],
        is_thinking=True,
        thinking_prefix='<think>\n',
        default_enable_thinking=True,
        force_thinking=True,
    ))

register_template(
    TemplateMeta(
        LLMTemplateType.ring2_5,
        prefix=[],
        system_prefix=['<role>SYSTEM</role>\n{{SYSTEM}}\n\n'],
        prompt=['<role>HUMAN</role>\n{{QUERY}}<|role_end|>\n\n'],
        response_opener=['<role>ASSISTANT</role>\n'],
        chat_sep=['<|role_end|>\n\n'],
        suffix=['<|role_end|>\n\n'],
        is_thinking=True,
        strip_opener_whitespace=True,
        default_enable_thinking=True,
        force_thinking=True,
    ))

register_template(
    QwenTemplateMeta(
        LLMTemplateType.iquestcoder,
        default_system='You are LoopCoder, a helpful assistant developed by IQuest.',
        # the shipped jinja prints a string arguments value verbatim, like the qwen3 family
        agent_template='qwen3',
    ))


class YoutuLLMTemplate(Template):

    def _remove_thinking_content(self, content: str) -> str:
        if '</think>' in content:
            content = content.rsplit('</think>', 1)[-1].lstrip('\n')
        return self.template_meta.history_thinking_prefix + content.strip()

    def _add_non_thinking_prefix(self, inputs) -> None:
        messages = inputs.messages
        non_thinking_prefix = self.template_meta.non_thinking_prefix
        if non_thinking_prefix and messages:
            # Find the last assistant message
            for i in range(len(messages) - 1, -1, -1):
                message = messages[i]
                if message['role'] == 'assistant' and isinstance(message['content'], str):
                    if '<think>' not in message['content'] and '</think>' not in message['content']:
                        message['content'] = non_thinking_prefix + message['content']
                    break

    def _remove_history_thinking(self, inputs) -> None:
        messages = inputs.messages
        first_tool_index = len(messages)
        for i, message in enumerate(messages):
            if message['role'] == 'tool' or (message['role'] == 'user' and isinstance(message.get('content'), str)
                                             and message['content'].startswith('<tool_response>')
                                             and message['content'].endswith('</tool_response>')):
                first_tool_index = i
                break
        # Only remove thinking content for assistant messages before first_tool_index - 1
        for i, message in enumerate(messages):
            if message['role'] == 'assistant' and isinstance(message['content'], str):
                is_last = i == len(messages) - 1
                if not is_last and i < first_tool_index - 1:
                    message['content'] = self._remove_thinking_content(message['content'])


register_template(
    TemplateMeta(
        LLMTemplateType.youtu_llm,
        template_cls=YoutuLLMTemplate,
        prefix=[['bos_token_id']],
        system_prefix=[['bos_token_id'], '{{SYSTEM}}'],
        prompt=['<|User|>{{QUERY}}'],
        response_opener=['<|Assistant|>'],
        chat_sep=['<|end_of_text|>'],
        suffix=['<|end_of_text|>'],
        is_thinking=True,
        non_thinking_prefix='<think>\n\n</think>\n\n',
        # only the final response carries the empty block (see _add_non_thinking_prefix)
        train_final_think_block='<think>\n\n</think>\n\n',
        agent_template='youtu',
        default_enable_thinking=True,
    ))

register_template(
    TemplateMeta(
        LLMTemplateType.olmoe,
        prefix=['|||IP_ADDRESS|||'],
        system_prefix=['|||IP_ADDRESS|||<|system|>\n{{SYSTEM}}\n'],
        prompt=['<|user|>\n{{QUERY}}\n'],
        # the jinja closes a user turn with its newline; the assistant opener belongs to the response
        response_opener=['<|assistant|>\n'],
        chat_sep=['|||IP_ADDRESS|||\n'],
        suffix=['|||IP_ADDRESS|||'],
        stop_words=['<|endoftext|>'],
    ))

register_template(
    TemplateMeta(
        LLMTemplateType.olmoe_0924,
        prefix=['<|endoftext|>'],
        system_prefix=['<|endoftext|><|system|>\n{{SYSTEM}}\n'],
        prompt=['<|user|>\n{{QUERY}}\n'],
        response_opener=['<|assistant|>\n'],
        chat_sep=['<|endoftext|>\n'],
        # the 0924 jinja keeps the newline that follows each message block, the last one included
        suffix=['<|endoftext|>\n'],
        stop_words=['<|endoftext|>'],
    ))
