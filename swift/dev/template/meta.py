# Copyright (c) ModelScope Contributors. All rights reserved.

from copy import deepcopy
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Type

from transformers import PreTrainedTokenizerBase

from .base import Template
from .utils import Prompt, Word


@dataclass
class TemplateMeta:
    """The six rendering pieces a family declares, shown as chatml's concatenation:

    <s>                                     # prefix (or system_prefix: <s><|im_start|>system\n{{SYSTEM}}<|im_end|>\n)
    <|im_start|>user\n{{QUERY}}<|im_end|>\n   # prompt, once per query message (user or tool)
    <|im_start|>assistant\n                # response_opener, before every assistant response
    {{RESPONSE}}<|im_end|>\n                # chat_sep between turns...
    <|im_start|>user\n{{QUERY}}<|im_end|>\n   # ...prompt again for the next round's query...
    {{RESPONSE}}<|im_end|>                  # ...suffix ends the final response

    The opener is split out of ``prompt`` so a round can hold several query messages -- consecutive
    user messages, or a tool response followed by a user message -- each rendering its own block
    like the official jinja does, with the opener appearing once, before the response.
    ``response_opener=None`` marks a family whose prompt carries no opener (agent react style:
    queries are bare blocks and responses start wherever the response text starts).
    """

    template_type: str
    prefix: Prompt
    prompt: Prompt
    chat_sep: Optional[Prompt]
    suffix: Prompt = field(default_factory=lambda: [["eos_token_id"]])
    template_cls: Type[Template] = Template
    system_prefix: Optional[Prompt] = None
    default_system: Optional[str] = None
    response_opener: Optional[Prompt] = None

    auto_add_bos: bool = False
    stop_words: List[Word] = field(default_factory=list)
    agent_template: Optional[str] = None
    # thinking
    is_thinking: bool = False
    #: Default thinking policy; None leaves the official template's switch unspecified.
    default_enable_thinking: Optional[bool] = False
    #: The family's official default splits by checkpoint (e.g. by model size), so no single boolean
    #: above fits every checkpoint: ``Template.init_processor`` then takes the default from the
    #: checkpoint's own chat jinja. An explicit ``enable_thinking`` from the caller still wins.
    detect_thinking_default_from_jinja: bool = False
    #: Thinking-only models ignore an explicit request to disable reasoning.
    force_thinking: bool = False
    thinking_prefix: str = ""  # response prefix when thinking is enabled
    non_thinking_prefix: str = ""  # response prefix without thinking (the empty thinking block)
    #: empty think block the official jinja places before the final response of a training render
    #: (Qwen3-style templates); None when the official renders the final turn as bare content.
    train_final_think_block: Optional[str] = None
    #: an assistant turn that continues right after tool outputs renders without the turn opener
    #: (DeepSeek V3.1-style: the tool outputs close the assistant turn, the follow-up text just
    #: continues); default keeps the opener before every response.
    suppress_opener_after_tool: bool = False
    #: the jinja prints the tools block AFTER the system block (Mistral 2512: '[AVAILABLE_TOOLS]'
    #: follows '[/SYSTEM_PROMPT]') instead of inside it; the encoder emits the agent template's
    #: tools text on its own between the two. Not combinable with a post-system prompt.
    tools_after_system: bool = False
    #: control tokens the TEXT tokenizer may split into pieces although the vocabulary holds them
    #: as one token (tekken's chat markers: only the conversation encoder emits their ids). A
    #: template piece that is exactly one of them is emitted as its token id whenever this
    #: tokenizer's text path splits it; a tokenizer whose text path already yields the single id
    #: leaves it as text.
    wire_tokens: Tuple[str, ...] = ()
    #: the jinja keeps no trailing whitespace after the opener when the opener ends the generation
    #: prompt but keeps it before a response (GLM-4-0414 and Idefics3 both do this); strip only in
    #: the prompt-final case.
    strip_opener_whitespace: bool = False
    #: the jinja omits the response opener entirely at the generation prompt (Mistral-Nemo-style:
    #: '[/INST] ' before a response, '[/INST]' when the prompt ends there)
    opener_on_generation_prompt: bool = True
    #: a prompt-final opener that is not the response opener at all: some jinjas write
    #: '<|im_start|>assistant \n' before a response but '<|im_start|>assistant\n' when the prompt
    #: ends there (LLaVA-OneVision), which stripping a whitespace character cannot express.
    generation_opener: Optional[Prompt] = None
    history_thinking_prefix: str = ""  # head of a history turn once its thinking is removed
    #: Content markers to encode as ordinary text, like the official `allow_special=False` path.
    content_text_markers: List[str] = field(default_factory=list)

    def to_generate_template_meta(self) -> "TemplateMeta":
        """The generation-only variant for ``use_chat_template=False``: bare ``{{QUERY}}`` prompt, bos on."""
        self = deepcopy(self)  # stop_words: the copy keeps init()'s eos append off the registry meta
        return TemplateMeta(
            self.template_type,
            prefix=[],
            prompt=["{{QUERY}}"],
            chat_sep=None,
            template_cls=self.template_cls,
            auto_add_bos=True,
            stop_words=self.stop_words,
        )

    @staticmethod
    def _has_system(prefix_or_prompt: Prompt) -> bool:
        return any("{{SYSTEM}}" in p for p in prefix_or_prompt)

    @staticmethod
    def _replace_system(prefix: Prompt) -> Prompt:
        return [p.replace("{{SYSTEM}}", "") if isinstance(p, str) else p for p in prefix]

    def _check_template_meta(self):
        # check
        for x in [self.prefix, self.prompt, self.suffix]:
            assert isinstance(x, list)
        for x in [self.chat_sep, self.system_prefix, self.response_opener]:
            assert x is None or isinstance(x, list)

    def __post_init__(self):
        if self.force_thinking:
            self.default_enable_thinking = True
        if self._has_system(self.prefix):
            assert self.system_prefix is None, "The prefix already contains {{SYSTEM}}."
            self.system_prefix = self.prefix
            self.prefix = self._replace_system(self.prefix)

        self.is_post_system = self._has_system(self.prompt)  # mistral_nemo
        assert not (self.tools_after_system and self.is_post_system), (
            "tools_after_system needs a system block ahead of the turns, not a post-system prompt"
        )
        if self.is_post_system:
            self.system_prompt = self.prompt
            self.prompt = [context for context in self.prompt if "{{SYSTEM}}" not in context]

        if self.system_prefix is None and not self.is_post_system:
            self.support_system = False
        else:
            self.support_system = True
        self.check_system(self.default_system)

        self.support_multi_round = self.chat_sep is not None

    @staticmethod
    def _token_attr_to_id(tokenizer: PreTrainedTokenizerBase, value: Optional[Prompt]) -> Optional[Prompt]:
        """Resolve token-attribute names to ids, e.g. [['eos_token_id']] -> [[2]]."""
        if value is None:
            return None
        res_value = []
        for v in value:
            if isinstance(v, list):
                v = [getattr(tokenizer, sub_v) if isinstance(sub_v, str) else sub_v for sub_v in v]
            res_value.append(v)
        return res_value

    def init(self, tokenizer: PreTrainedTokenizerBase) -> None:
        for key in ["prefix", "prompt", "chat_sep", "suffix", "system_prefix", "response_opener"]:
            value = getattr(self, key)
            value = self._token_attr_to_id(tokenizer, value)
            setattr(self, key, value)

        suffix_stop = self.suffix[-1] if self.suffix else None
        if isinstance(suffix_stop, str):
            suffix_stop = suffix_stop.strip()
        self.suffix_stop = suffix_stop
        if suffix_stop and suffix_stop not in self.stop_words:
            self.stop_words.append(suffix_stop)
        if tokenizer.eos_token not in self.stop_words:
            self.stop_words.append(tokenizer.eos_token)

        self.stop_token_id = tokenizer.eos_token_id
        if suffix_stop:
            if isinstance(suffix_stop, str):
                stop_token_id = tokenizer.convert_tokens_to_ids(suffix_stop)
            elif isinstance(suffix_stop, list) and len(suffix_stop) == 1:
                stop_token_id = suffix_stop[0]
            else:
                stop_token_id = None
            if stop_token_id is not None:
                self.stop_token_id = stop_token_id

    def check_system(self, system: Optional[str]) -> None:
        if system is not None and not self.support_system:
            raise NotImplementedError(
                f"The template does not support `system`, template_type: {self.template_type}, system: {system}"
            )
