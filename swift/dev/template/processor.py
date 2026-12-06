# Copyright (c) ModelScope Contributors. All rights reserved.

"""Processor protocol helpers for dev-native templates."""

from __future__ import annotations
import os
from typing import Union

from transformers import FeatureExtractionMixin, PreTrainedTokenizerBase
from transformers import ProcessorMixin as HfProcessorMixin

try:
    from transformers import BaseImageProcessor

    Processor = Union[PreTrainedTokenizerBase, BaseImageProcessor, FeatureExtractionMixin, HfProcessorMixin]
except ImportError:
    Processor = Union[PreTrainedTokenizerBase, FeatureExtractionMixin, HfProcessorMixin]

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def unwrap_tokenizer(processor):
    """The tokenizer behind ``processor``; ``processor`` itself when it already is a tokenizer.

    ``.tokenizer`` is unwrapped only when the processor is not a ``PreTrainedTokenizerBase``.
    ``MistralCommonBackend`` (tekken) IS a ``PreTrainedTokenizerBase`` -- it carries the pad / eos
    ids -- yet also exposes a ``.tokenizer`` holding the raw ``mistral_common`` object, which has
    neither; an unconditional unwrap grabs that inner object. Every caller that needs "the tokenizer
    of whatever ``load_model_processor`` returned" goes through here, so the rule has one owner.
    """
    if not isinstance(processor, PreTrainedTokenizerBase) and hasattr(processor, "tokenizer"):
        return processor.tokenizer
    return processor


class ProcessorMixin:
    @property
    def tokenizer(self):
        return unwrap_tokenizer(self.processor)

    @tokenizer.setter
    def tokenizer(self, value):
        if self.processor is self.tokenizer:
            self.processor = value
        elif self.tokenizer is not value:
            raise AttributeError("Please use `self.processor` for assignment.")
