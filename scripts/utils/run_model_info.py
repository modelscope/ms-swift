# Copyright (c) ModelScope Contributors. All rights reserved.
"""Regenerate the ``models`` block of ``docs/v5/**/get-started/models-and-datasets.mdx`` from the dev model registry.

Reads ``swift.dev.model.loader.MODEL_MAPPING`` (not legacy's ``MODEL_MAPPING``), emits one row per
checkpoint id grouped by family, split into large-language and multimodal tables, and replaces only
the text between the block's markers; the surrounding prose is preserved. The ``datasets`` and
``tags`` blocks of the same files are owned by ``run_dataset_info.py``.

Run from the repository root (CI does this after every merge to ``main``)::

    MCORE_BRIDGE_SRC=../mcore-bridge/src/mcore_bridge python scripts/utils/run_model_info.py

``MCORE_BRIDGE_SRC`` names the ``mcore_bridge`` package directory of a mcore-bridge checkout; the
Megatron column is read from its source, so no Megatron stack has to be importable here.
"""

from __future__ import annotations

import ast
import os
from doc_common import DOC_PATHS, PROSE, hub_link, read_doc, replace_block, write_doc
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Set, Tuple

from swift.dev.model.loader import MODEL_MAPPING, family_task_types

# Quantization markers whose checkpoints cannot be converted to Megatron weights, so a family that
# would otherwise support Megatron is marked down for these specific ids.
_QUANT_WORDS = ('gptq', 'awq', 'bnb', 'aqlm', 'int4', 'int8', 'nf4')

_MODEL_HEADER = (
    '| Model ID | Model Type | Default Template | Task Type | Requires | Support Megatron | Tags | HF Model ID |\n'
    '| -------- | ---------- | ---------------- | --------- | -------- | ---------------- | ---- | ----------- |\n')

_CHECK = '&#x2714;'
_CROSS = '&#x2718;'

# Per-language column legend. dev's ``ModelLoader`` has no agent template (that lived on legacy's
# template registry), so the column legacy carried is dropped here rather than emitted empty.
_LEGEND: Dict[str, List[str]] = {
    'zh': [
        '下表介绍了 ms-swift 接入的模型的相关信息:',
        '- Model ID: ModelScope 模型 id（链接）',
        '- Model Type: 模型类型',
        '- Default Template: 默认对话模板',
        '- Task Type: 模型家族绑定的训练任务（`--task_type`）。'
        '`causal_lm` 为通用生成模型，可按需改用 `seq_cls`、`embedding`、'
        '`reranker` 或 `generative_reranker` 任务头；`seq_cls` '
        '为奖励模型家族；`seq_cls / embedding` 为裸编码器 backbone'
        '（不能生成）；其余取值为任务专用模型（含多模态 embedding / reranker），只能用于对应任务',
        '- Requires: 使用该模型的额外依赖（**如果训练时遇到 transformers 版本不匹配的问题，可以查看模型 '
        '`config.json` 中的 `transformers_version` 字段**）',
        '- Support Megatron: 是否支持 Megatron 训练',
        '- Tags: 模型的 tags（取值见文末的 Tags 说明）',
        '- HF Model ID: HuggingFace 模型 id（链接）',
    ],
    'en': [
        'The table below lists the models supported by ms-swift:',
        '- Model ID: the ModelScope model id (linked)',
        '- Model Type: the model type',
        '- Default Template: the default chat template',
        '- Task Type: the training task that the model family is bound to (`--task_type`). `causal_lm` is a general '
        'generative model, which can switch to a `seq_cls`, '
        '`embedding`, `reranker`, or `generative_reranker` task head '
        'as needed. `seq_cls` is a reward model family. `seq_cls / embedding` is a bare encoder backbone (it cannot '
        'generate). Any other value is a task-dedicated model (including multimodal embedding / reranker) that can '
        'only be used for that task',
        '- Requires: extra dependencies for using this model (**if you hit a transformers version mismatch '
        'during training, check the `transformers_version` field in the model `config.json`**)',
        '- Support Megatron: whether Megatron training is supported',
        '- Tags: the tags of the model (values are explained in Tags at the end of this page)',
        '- HF Model ID: the HuggingFace model id (linked)',
    ],
}


def _iter_ids(models) -> Iterator[Tuple[Optional[str], Optional[str]]]:
    """Expand ``ModelLoader.models`` into ``(ms_id, hf_id)`` pairs.

    Mirrors the registry's own shorthand: a bare string means both hubs use the same id, a pair is
    written only when they differ. Kept local rather than importing the registry's private
    ``_iter_ids`` so this script depends only on the loader's public class attributes.
    """
    for entry in models:
        if isinstance(entry, str):
            yield entry, entry
        else:
            yield entry[0], entry[1]


def _model_types_literal(meta: ast.Call, path: Path) -> List[str]:
    """The ``model_types`` list of one ``ModelMeta(...)`` call, which must be string literals."""
    node = meta.args[1] if len(meta.args) >= 2 else None
    for keyword in meta.keywords:
        if keyword.arg == 'model_types':
            node = keyword.value
    if not isinstance(node, (ast.List, ast.Tuple)) or not all(
            isinstance(item, ast.Constant) and isinstance(item.value, str) for item in node.elts):
        raise ValueError(f'{path}: ModelMeta.model_types must be a list of string literals to be read from source; '
                         'a computed list would silently drop families from the Megatron column.')
    return [item.value for item in node.elts]


def _mcore_supported_types() -> Set[str]:
    """The dev ``model_type``s some Megatron conversion covers, read from the bridge's source tree.

    A family supports Megatron when it declares its own ``mcore_model_type`` or when its
    ``model_type`` appears in one of the bridge's ``register_model(ModelMeta(...))`` calls. Those
    lists are read with ``ast`` rather than imported: importing ``mcore_bridge`` applies its
    Megatron patches, which require Transformer Engine -- a CUDA library this CPU-only generator
    cannot install. Anything unreadable (no checkout, no registration, a computed list) raises
    instead of publishing a table that marks every model unsupported.
    """
    src = os.environ.get('MCORE_BRIDGE_SRC')
    if not src:
        raise ValueError('MCORE_BRIDGE_SRC must name the mcore_bridge package directory of a mcore-bridge checkout '
                         '(e.g. ../mcore-bridge/src/mcore_bridge); the Megatron column is read from its source.')
    root = Path(src)
    if not root.is_dir():
        raise ValueError(f'MCORE_BRIDGE_SRC={src!r} is not a directory.')
    covered: Set[str] = set()
    registrations = 0
    for path in sorted(root.rglob('*.py')):
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'), filename=str(path))):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == 'register_model'):
                continue
            meta = node.args[0] if node.args else None
            if not (isinstance(meta, ast.Call) and isinstance(meta.func, ast.Name) and meta.func.id == 'ModelMeta'):
                raise ValueError(f'{path}: register_model must be called with a ModelMeta(...) literal.')
            covered.update(_model_types_literal(meta, path))
            registrations += 1
    if not registrations:
        raise ValueError(f'no register_model(ModelMeta(...)) call under {root}; MCORE_BRIDGE_SRC must name a directory '
                         'holding the bridge source (its mcore_bridge package directory, or the checkout root).')
    return covered


def _support_megatron(loader_cls, ms_id: Optional[str], supported: Set[str]) -> str:
    ok = loader_cls.mcore_model_type is not None or loader_cls.model_type in supported
    if ok and ms_id and any(word in ms_id.lower() for word in _QUANT_WORDS):
        ok = False
    return _CHECK if ok else _CROSS


def _task_type(loader_cls) -> str:
    """The Task Type cell: the heads the family trains with (``seq_cls / embedding`` for a bare encoder
    backbone), from ``family_task_types`` so the docs column and the registry can never disagree.
    """
    return ' / '.join(family_task_types(loader_cls))


def _build_rows(supported: Set[str]) -> Tuple[List[str], List[str], int, int]:
    """Return ``(llm_rows, mllm_rows, llm_megatron_count, mllm_megatron_count)``.

    Families are visited in sorted ``model_type`` order so every checkpoint of one family lands
    contiguously -- that is the family grouping the table shows.
    """
    llm_rows: List[str] = []
    mllm_rows: List[str] = []
    llm_mg = mllm_mg = 0
    for model_type in sorted(MODEL_MAPPING):
        loader_cls = MODEL_MAPPING[model_type]
        template = loader_cls.template or '-'
        # Code spans: a bound like ``transformers>=4.54,<4.56`` would otherwise open a JSX tag in MDX.
        requires = ', '.join(f'`{req}`' for req in loader_cls.requires) or '-'
        tags = ', '.join(loader_cls.tags) or '-'
        task = _task_type(loader_cls)
        for ms_id, hf_id in _iter_ids(loader_cls.models):
            support = _support_megatron(loader_cls, ms_id, supported)
            row = (f"|{hub_link(ms_id, 'ms', 'model')}|{model_type}|{template}|{task}|{requires}|"
                   f"{support}|{tags}|{hub_link(hf_id, 'hf', 'model')}|\n")
            if loader_cls.is_multimodal:
                mllm_rows.append(row)
                mllm_mg += support == _CHECK
            else:
                llm_rows.append(row)
                llm_mg += support == _CHECK
    return llm_rows, mllm_rows, llm_mg, mllm_mg


def _render_block(lang: str, supported: Set[str]) -> str:
    """The body of the ``models`` block: a summary, the column legend, then the two family tables."""
    p = PROSE[lang]
    llm_rows, mllm_rows, llm_mg, mllm_mg = _build_rows(supported)
    total = len(llm_rows) + len(mllm_rows)
    if lang == 'zh':
        summary = f'共 {len(MODEL_MAPPING)} 个模型系列、{total} 个模型，其中 {llm_mg + mllm_mg} 个支持 Megatron 训练。'
    else:
        summary = (f'{len(MODEL_MAPPING)} model families and {total} models in total, '
                   f'{llm_mg + mllm_mg} of which support Megatron training.')

    parts = [
        f"### {p['list']}",
        '',
        summary,
        '',
        *_LEGEND[lang],
        '',
        f"#### {p['llm']} ({len(llm_rows)})",
        '',
        _MODEL_HEADER.rstrip('\n'),
        ''.join(llm_rows).rstrip('\n'),
        '',
        f"#### {p['mllm']} ({len(mllm_rows)})",
        '',
        _MODEL_HEADER.rstrip('\n'),
        ''.join(mllm_rows).rstrip('\n'),
    ]
    print(f'[{lang}] LLM: {len(llm_rows)} (Megatron {llm_mg}), MLLM: {len(mllm_rows)} (Megatron {mllm_mg})')
    return '\n'.join(parts) + '\n'


def main() -> None:
    supported = _mcore_supported_types()
    for lang, path in DOC_PATHS:
        write_doc(path, replace_block(read_doc(path), 'models', _render_block(lang, supported)))
        print(f'[{lang}] wrote {path}')


if __name__ == '__main__':
    main()
