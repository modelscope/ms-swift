# Copyright (c) ModelScope Contributors. All rights reserved.

from __future__ import annotations

import os
from transformers import FeatureExtractionMixin, PreTrainedTokenizerBase
from transformers import ProcessorMixin as HfProcessorMixin
from typing import Union

try:
    from transformers import BaseImageProcessor

    Processor = Union[PreTrainedTokenizerBase, BaseImageProcessor, FeatureExtractionMixin, HfProcessorMixin]
except ImportError:
    Processor = Union[PreTrainedTokenizerBase, FeatureExtractionMixin, HfProcessorMixin]

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')


def unwrap_tokenizer(processor):
    """Return the tokenizer behind ``processor``, or ``processor`` itself if it is one.

    Never unwrap a ``PreTrainedTokenizerBase``: e.g. MistralCommonBackend's ``.tokenizer``
    is the raw mistral_common object without pad/eos ids.
    """
    if not isinstance(processor, PreTrainedTokenizerBase) and hasattr(processor, 'tokenizer'):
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
            raise AttributeError('Please use `self.processor` for assignment.')
