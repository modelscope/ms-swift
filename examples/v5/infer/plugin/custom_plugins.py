# Copyright (c) ModelScope Contributors. All rights reserved.
"""All hand-writable plugin kinds in one file, loaded via ``--external_plugins <this file>``.

A custom ``--sampler`` must live in a separate file (see custom_sampler.py); loss / lr_scheduler /
metric are not external plugin kinds.
"""
from __future__ import annotations

import asyncio
from typing import Any, Dict, List

from datasets import Dataset as HfDataset

from swift.dev.dataset.loader import DatasetLoader, register_dataset
from swift.dev.model.loader import ModelLoader, register_model
from swift.dev.reward.reward import RewardRule
from swift.dev.utils.plugin import PluginRegistry, ToolPlugin
# The v5 dev stack resolves --template against swift.dev.template's registry, not legacy
# swift.template's; registering into the legacy table would leave the name unresolvable.
from swift.dev.template.meta import TemplateMeta
from swift.dev.template.register import register_template
from twinkle.data_format.message import Tool as ToolInfo

# --- reward: a sync rule and an async rule, one extension point ---------------------------
# Each row is a trajectory dict; __call__ returns one float per row (None records NaN).


@PluginRegistry.register('reward', 'length_bonus')
class LengthBonus(RewardRule):
    """A synchronous reward: longer answers score higher, capped at 1.0. Selected with ``--orm length_bonus``."""

    def __call__(self, trajectories: List[Any], **kwargs: Any) -> List[float]:
        return [min(len(self.completion(trajectory)) / 100.0, 1.0) for trajectory in trajectories]


@PluginRegistry.register('reward', 'async_length_bonus')
class AsyncLengthBonus(RewardRule):
    """Async reward rule on the SAME base: the coroutine is run to completion; use it for real I/O scoring."""

    async def __call__(self, trajectories: List[Any], **kwargs: Any) -> List[float]:
        await asyncio.sleep(0)  # the yield point a real async scorer's I/O would provide
        return [min(len(self.completion(trajectory)) / 200.0, 1.0) for trajectory in trajectories]


# --- tool: a multi-turn rollout tool ------------------------------------------------------
# build() returns twinkle Tools (copied per episode); a run naming a tool also needs --max_turns.


class _WordCount:
    """A minimal twinkle ``Tool``: count the words of a passage and return the tally as a string."""

    def __call__(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        text = str(arguments.get('text', ''))
        return str(len(text.split()))

    def tool_info(self) -> ToolInfo:
        return {
            'type': 'function',
            'function': {
                'name': 'word_count',
                'description': 'Count the whitespace-separated words in a passage and return the number.',
                'parameters': {
                    'type': 'object',
                    'properties': {
                        'text': {
                            'type': 'string',
                            'description': 'The passage to count words in.'
                        }
                    },
                    'required': ['text'],
                },
            },
        }


@PluginRegistry.register('tool', 'word_count')
class WordCountTools(ToolPlugin):
    """Expose the word_count tool. Selected with ``--tools word_count``. It touches no workspace; tools
    that act in the sandbox are the env's own (``--tools sandbox``)."""

    def build(self) -> List[Any]:
        return [_WordCount()]


# --- model loader: a family declaration ---------------------------------------------------
# Declares covered checkpoints, template and transformers class; --model_type selects it by name.


@register_model
class DemoQwen2Loader(ModelLoader):
    """Thin Qwen2 family: ``--model_type demo_qwen2``; everything but identity is the plain transformers path."""

    model_type = 'demo_qwen2'
    models = ['Qwen/Qwen2.5-0.5B-Instruct']
    architectures = ['Qwen2ForCausalLM']
    template = 'qwen2_5'
    model_cls = 'transformers:Qwen2ForCausalLM'


# --- dataset loader: a family that synthesises its own rows -------------------------------
# build_dataset synthesises rows in code; unregistered --dataset names are treated as hub id/file/dir.


@register_dataset
class DemoSyntheticLoader(DatasetLoader):
    """``--dataset demo_synthetic``: rows synthesised in ``build_dataset``, no hub access."""

    dataset_type = 'demo_synthetic'

    def build_dataset(self, subset, split, **kwargs):
        rows = [{
            'messages': [{
                'role': 'user',
                'content': question
            }]
        } for question in ('What is 2+2?', 'Name a primary colour.', 'Say hello in one word.')]
        return HfDataset.from_list(rows)


# --- template: registered as TemplateMeta data, selected by --template ---------------------
# agent_template is REQUIRED for tool rollouts (renders/parses tool calls); 'hermes' suits Qwen2.5.

register_template(
    TemplateMeta(
        template_type='demo_chatml',
        prefix=[],
        prompt=['<|im_start|>user\n{{QUERY}}<|im_end|>\n<|im_start|>assistant\n'],
        chat_sep=['<|im_end|>\n'],
        suffix=['<|im_end|>'],
        system_prefix=['<|im_start|>system\n{{SYSTEM}}<|im_end|>\n'],
        agent_template='hermes',
    ))