# Copyright (c) ModelScope Contributors. All rights reserved.
"""T1 structural-family gate: non-Qwen families via tiny random checkpoints.

Mirrors ``test_train_infer_consistency.py`` but builds the checkpoint through the family's own
registered loader (``tests.v5.tiny_loader.loader_builder``) from its cached config/tokenizer snapshot
so every architecture keeps its family hooks without downloading weights. Plan:

  case | input | expected | failure it kills
  glm4 | tiny glm4 (partial RoPE) | P1 mean<=1.5e-2; ids match; P2 med<=5e-2 | GLM RoPE/head_dim drift
  gemma3_text | tiny gemma3_text | as above | Gemma3 QK-norm/sliding-window drift
  mistral | tiny mistral | as above | sliding-window / GQA drift
  phi3 | tiny phi3 | as above | Phi3 rope/attention drift
  mixtral | tiny mixtral (4 experts) | as above | non-Qwen MoE routing drift
  olmo3 | tiny olmo3 | as above | OLMo3 attention/rope drift
  lfm3 | tiny lfm3 | as above | hybrid linear-attention drift
  c4ai | tiny cohere | as above | Command-R logit scaling/rope drift
  gemma | tiny gemma | as above | GeGLU/head_dim drift
  hunyuan_v1_dense | tiny Hunyuan dense | as above | Hunyuan rope/attention drift
  ernie4_5 | tiny ERNIE 4.5 dense | as above | ERNIE attention drift
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.v5.feature.rl.test_train_infer_consistency import (
    P1_BUDGET,
    _assert_same_weight,
)

os.environ.setdefault('SWIFT_AUDIO_LOAD_BACKEND', 'soundfile_pyav')

RUNNER = Path(__file__).resolve().parents[2] / '_runners' / 'rl_same_weight_probe.py'

#: (case name, model_type, template, tokenizer/config snapshot, family, dim overrides)
FAMILIES = [
    ('tiny_glm4', 'glm4', 'glm4', 'ZhipuAI/GLM-4-9B-0414', 'text_dense', {'head_dim': 32}),
    ('tiny_gemma3_text', 'gemma3_text', 'gemma3_text', 'LLM-Research/gemma-3-1b-it', 'text_dense',
     {'head_dim': 32, 'query_pre_attn_scalar': 32}),
    ('tiny_mistral', 'mistral', 'llama', 'AI-ModelScope/Mistral-Small-Instruct-2409', 'text_dense',
     {'head_dim': 32}),
    ('tiny_phi3', 'phi3', 'phi3', 'LLM-Research/Phi-3-mini-4k-instruct', 'text_dense', {}),
    ('tiny_mixtral', 'mixtral', 'llama', 'OpenBuddy/openbuddy-mixtral-7bx8-v18.1-32k', 'text_moe',
     {'head_dim': 32, 'num_local_experts': 4, 'num_experts_per_tok': 2}),
    ('tiny_olmo3', 'olmo3', 'olmo3', 'allenai/Olmo-3-7B-Think', 'text_dense', {'head_dim': 32}),
    ('tiny_lfm3', 'lfm3', 'lfm3', 'LiquidAI/LFM3-1.7B', 'text_dense', {'head_dim': 32}),
    ('tiny_c4ai', 'c4ai', 'c4ai', 'AI-ModelScope/c4ai-command-r-v01', 'text_dense', {}),
    ('tiny_gemma', 'gemma', 'gemma', 'AI-ModelScope/gemma-2b-it', 'text_dense', {'head_dim': 32}),
    ('tiny_hunyuan_v1_dense', 'hunyuan_v1_dense', 'hunyuan', 'Tencent-Hunyuan/Hunyuan-0.5B-Instruct',
     'text_dense', {'head_dim': 32}),
    ('tiny_ernie4_5', 'ernie4_5', 'ernie', 'PaddlePaddle/ERNIE-4.5-0.3B-Base-PT', 'text_dense', {'head_dim': 32}),
]


def _build_tiny(dest: Path, model_type: str, tokenizer_id: str, overrides: dict) -> Path:
    from tests.v5.tiny import TinyModel
    from tests.v5.tiny_loader import loader_builder

    path = Path(
        TinyModel.build(
            dest, tokenizer_id=tokenizer_id, builder=loader_builder(model_type), **overrides))
    # The snapshot config can carry remote-code/quantization hooks that do not match the random bf16
    # tiny weights; the registered loader path already ran the family hooks. Keep auto_map only when
    # the loader copied the referenced remote modules into the tiny directory.
    config_path = path / 'config.json'
    config = json.loads(config_path.read_text())
    auto_map = config.get('auto_map') or {}
    modules = {value.split('.')[0] for value in auto_map.values() if isinstance(value, str)}
    if any(not (path / f'{module}.py').exists() for module in modules):
        config.pop('auto_map', None)
    config.pop('quantization_config', None)
    config_path.write_text(json.dumps(config, indent=2))
    return path


@pytest.mark.slow
@pytest.mark.accel(1)
@pytest.mark.parametrize(
    'name, model_type, template, tokenizer_id, family, overrides',
    FAMILIES,
    ids=[f[0] for f in FAMILIES],
)
def test_structural_family_same_weight_matches_transformers(tmp_path, name, model_type, template, tokenizer_id, family,
                                                            overrides):
    model = _build_tiny(tmp_path / 'model', model_type, tokenizer_id, overrides)
    out = tmp_path / f'{name}.json'
    cmd = [
        sys.executable,
        str(RUNNER),
        '--model-path', str(model),
        '--model-type', model_type,
        '--template', template,
        '--family', family,
        '--mode', 'same_weight',
        '--limit-specs', '2',
        '--max-new-tokens', '8',
        '--max-model-len', '512',
        '--gpu-mem-util', '0.08',
        '--out', str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=os.environ.copy(), check=False)
    assert out.exists(), f'probe wrote no artifact\nstdout:\n{proc.stdout[-4000:]}\nstderr:\n{proc.stderr[-4000:]}'
    result = json.loads(out.read_text())
    assert proc.returncode == 0 and 'error' not in result, (
        f'probe failed: {result.get("error")}\n{result.get("traceback", "")}\n'
        f'stdout:\n{proc.stdout[-4000:]}\nstderr:\n{proc.stderr[-4000:]}')
    stage = result['stages']['baseline']
    _assert_same_weight(stage, family, P1_BUDGET, has_media=False)
    assert stage['drift'] == 0
