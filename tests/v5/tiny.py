# Copyright (c) ModelScope Contributors. All rights reserved.
"""Offline checkpoint/dataset stand-ins on the plain transformers path: nothing here imports
``swift.dev``; the dev-only family-loader builder lives in ``tiny_loader.py``."""
import importlib
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import json

#: A builder receives the snapshot directory (config/tokenizer files) plus the size fields to force,
#: and returns a fresh, randomly-initialised model.
Builder = Callable[[str, Dict[str, Any]], Any]


class TinyModel:
    """Build a 4-layer randomly-initialised model with a REAL tokenizer (vocab ~151k, hence tied
    bf16 weights and tiny dims); head counts stay divisible by 2 so tp=2 / cp=2 can shard them.

    Weights must be randomly initialised, not left uninitialised: ``no_init_weights()`` yields
    non-finite memory; the real initialiser lands the first loss on ``ln(vocab_size)``.
    """

    LAYERS = 4
    TOKENIZER = 'Qwen/Qwen2.5-0.5B-Instruct'
    CONFIG_CLS = 'transformers.Qwen2Config'
    #: Dense architectures are ambiguous in the registry and a locally built directory has no hub
    #: id to disambiguate it -- callers must always pass model_type explicitly.
    MODEL_TYPE = 'qwen2'
    TEMPLATE = 'qwen2_5'
    DIMS = {
        'hidden_size': 128,
        'intermediate_size': 256,
        'num_attention_heads': 4,
        'num_key_value_heads': 2,
        'max_position_embeddings': 1024,
        'tie_word_embeddings': True,
    }

    @staticmethod
    def tokenizer_dir(model_id: Optional[str] = None) -> str:
        """Snapshot only the tokenizer/config files, never the weights; a LOCAL directory passes
        through untouched so a cached box never depends on the hub being reachable."""
        from modelscope import snapshot_download
        resolved = model_id or TinyModel.TOKENIZER
        import os

        if os.path.isdir(resolved):
            return resolved
        return snapshot_download(
            resolved,
            # '*.tiktoken' covers tiktoken BPE vocab files shipped by QWen-style remote tokenizers;
            # without them the remote code receives vocab_file=None and dies.
            allow_patterns=['*.json', '*.txt', '*.jinja', '*.model', '*.py', '*.tiktoken'],
        )

    @staticmethod
    def transformers_builder(config_cls: Optional[str] = None) -> Builder:
        """The default builder: instantiate a config class (dotted path), then ``from_config`` it.

        Depends on nothing but transformers; the snapshot directory is unused (the loader-backed
        builder in ``tiny_loader.py`` reads the real checkpoint instead).
        """

        def _build(snapshot_dir: str, dims: Dict[str, Any]):
            from transformers import AutoModelForCausalLM
            module, _, name = (config_cls or TinyModel.CONFIG_CLS).rpartition('.')
            config = getattr(importlib.import_module(module), name)(**dims)
            # transformers 5.x folds rope_theta into config.rope_parameters; from_config's random
            # init still reads config.rope_theta, so mirror it back (setattr sticks, the kwarg doesn't).
            if getattr(config, 'rope_theta', None) is None:
                rope_parameters = getattr(config, 'rope_parameters', None) or {}
                config.rope_theta = rope_parameters.get('rope_theta', 10000.0)
            return AutoModelForCausalLM.from_config(config)

        return _build

    @staticmethod
    def build(dest: Union[str, Path],
              config_cls: Optional[str] = None,
              *,
              tokenizer_id: Optional[str] = None,
              builder: Optional[Builder] = None,
              **overrides) -> str:
        """Write a loadable model directory to ``dest`` and return its path.

        ``overrides`` go straight into the config; ``config_cls`` selects the default builder's
        architecture, or pass ``builder`` (e.g. ``tiny_loader.loader_builder(model_type)``) instead.
        """
        import torch
        from transformers import AutoTokenizer

        tok_dir = TinyModel.tokenizer_dir(tokenizer_id)
        tokenizer = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)

        dims = {
            'num_hidden_layers': TinyModel.LAYERS,
            'vocab_size': len(tokenizer),
            'dtype': torch.bfloat16,
            **TinyModel.DIMS,
            **overrides,
        }
        model = (builder or TinyModel.transformers_builder(config_cls))(tok_dir, dims)

        dest = Path(dest)
        model.save_pretrained(dest)
        tokenizer.save_pretrained(dest)
        return str(dest)

    @staticmethod
    def initial_loss(model_dir: Union[str, Path]) -> float:
        """The loss a randomly-initialised model must start near: ``ln(vocab_size)``; a first loss
        far from it means shifted, masked or double-normalised labels."""
        with (Path(model_dir) / 'config.json').open() as f:
            return math.log(json.load(f)['vocab_size'])


class TinyData:
    """Write the smallest dataset each task type accepts, in dev's own column names."""

    PROMPTS = ('What is 2+2?', 'Name a colour.', 'Say hello.', 'Count to three.')
    ANSWERS = ('4', 'blue', 'hello', 'one two three')

    @staticmethod
    def _dump(path: Union[str, Path], rows: List[dict]) -> str:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        return str(path)

    @staticmethod
    def _turns(i: int) -> List[dict]:
        n = len(TinyData.PROMPTS)
        return [
            {
                'role': 'user',
                'content': TinyData.PROMPTS[i % n]
            },
            {
                'role': 'assistant',
                'content': TinyData.ANSWERS[i % n]
            },
        ]

    @staticmethod
    def sft(path: Union[str, Path], n: int = 8) -> str:
        return TinyData._dump(path, [{'messages': TinyData._turns(i)} for i in range(n)])

    @staticmethod
    def pretrain(path: Union[str, Path], n: int = 8) -> str:
        rows = [{'messages': [{'role': 'assistant', 'content': f'{p} {a}'}]} for p, a in zip(TinyData.PROMPTS * n,
                                                                                            TinyData.ANSWERS * n)]
        return TinyData._dump(path, rows[:n])

    @staticmethod
    def preference(path: Union[str, Path], n: int = 8) -> str:
        """dpo / orpo / simpo / cpo / rm: a chosen turn plus a ``rejected_response``."""
        rows = [{'messages': TinyData._turns(i), 'rejected_response': 'wrong'} for i in range(n)]
        return TinyData._dump(path, rows)

    @staticmethod
    def prompt_only(path: Union[str, Path], n: int = 8) -> str:
        """ppo / grpo / sampling / infer: prompts with no assistant turn to learn from."""
        rows = [{'messages': [TinyData._turns(i)[0]]} for i in range(n)]
        return TinyData._dump(path, rows)

    @staticmethod
    def seq_cls(path: Union[str, Path], n: int = 8, num_labels: int = 2) -> str:
        """seq_cls: one integer ``label`` per sequence rather than a target turn."""
        rows = [{'messages': [TinyData._turns(i)[0]], 'label': i % num_labels} for i in range(n)]
        return TinyData._dump(path, rows)

    @staticmethod
    def embedding(path: Union[str, Path], n: int = 8) -> str:
        """embedding: ``positive_messages`` / ``negative_messages`` are lists OF message lists, each
        entry its own conversation holding a single user turn (shape copied from a registered loader)."""
        rows = [{
            'messages': [{
                'role': 'user',
                'content': TinyData.PROMPTS[i % len(TinyData.PROMPTS)]
            }],
            'positive_messages': [[{
                'role': 'user',
                'content': TinyData.ANSWERS[i % len(TinyData.ANSWERS)]
            }]],
            'negative_messages': [[{
                'role': 'user',
                'content': 'unrelated text'
            }]],
        } for i in range(n)]
        return TinyData._dump(path, rows)
