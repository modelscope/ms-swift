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
  qwen3_thinking | tiny Qwen3 thinking variant | as above | reasoning template/rope variant drift
  qwen2_5_math | tiny Qwen2.5-Math | as above | math template variant drift
  qwq_preview | tiny QwQ preview | as above | long-form template variant drift
  marco_o1 | tiny Marco-o1 | as above | reasoning template variant drift
  llama3 | tiny Llama-3 | as above | Llama3 template/rope drift
  phi2 | tiny Phi-2 | as above | Phi2 attention/rope drift
  phi4 | tiny Phi-4 | as above | Phi3-family phi4 template drift
  aya | tiny Aya/Cohere | as above | Cohere family template drift
  minicpm5 | tiny MiniCPM5 | as above | MiniCPM5 loader/hook drift
  minimind | tiny MiniMind2 | as above | MiniMind2 loader drift
  megrez | tiny Megrez | as above | Megrez loader/template drift
  codefuse_codellama | tiny CodeFuse CodeLlama | as above | Llama code template drift
  numina | tiny NuminaMath | as above | math template drift
  dots1 | tiny dots1 MoE | as above | non-Qwen dense-MoE routing drift
  qwen3_moe_coder | tiny Qwen3-MoE coder | as above | Qwen3-MoE coder template drift
"""
import json
import os
import pytest
import shutil
import subprocess
import sys
from pathlib import Path

from tests.v5.feature.rl.test_train_infer_consistency import P1_BUDGET, _assert_same_weight

os.environ.setdefault('SWIFT_AUDIO_LOAD_BACKEND', 'soundfile_pyav')

RUNNER = Path(__file__).resolve().parents[2] / '_runners' / 'rl_same_weight_probe.py'

#: Generic tiny geometry shared by the structural families; shrink() applies a key only when
#: the family config has that field.
BASE_OVERRIDES = {
    'hidden_size': 128,
    'intermediate_size': 256,
    'num_attention_heads': 4,
    'num_key_value_heads': 2,
    'head_dim': 32,
    'query_pre_attn_scalar': 32,
    'num_hidden_layers': 4,
    'max_position_embeddings': 1024,
    'tie_word_embeddings': True,
    'num_experts': 4,
    'n_routed_experts': 4,
    'num_local_experts': 4,
    'num_experts_per_tok': 2,
    'moe_intermediate_size': 128,
    'n_shared_experts': 1,
    'shared_expert_intermediate_size': 128,
    'first_k_dense_replace': 1,
}

#: (case name, model_type, template, tokenizer/config snapshot, family, dim overrides)
FAMILIES = [
    ('tiny_glm4', 'glm4', 'glm4', 'ZhipuAI/GLM-4-9B-0414', 'text_dense', {
        'head_dim': 32
    }),
    ('tiny_gemma3_text', 'gemma3_text', 'gemma3_text', 'LLM-Research/gemma-3-1b-it', 'text_dense', {
        'head_dim': 32,
        'query_pre_attn_scalar': 32
    }),
    ('tiny_mistral', 'mistral', 'llama', 'AI-ModelScope/Mistral-Small-Instruct-2409', 'text_dense', {
        'head_dim': 32
    }),
    ('tiny_phi3', 'phi3', 'phi3', 'LLM-Research/Phi-3-mini-4k-instruct', 'text_dense', {}),
    ('tiny_mixtral', 'mixtral', 'llama', 'OpenBuddy/openbuddy-mixtral-7bx8-v18.1-32k', 'text_moe', {
        'head_dim': 32,
        'num_local_experts': 4,
        'num_experts_per_tok': 2
    }),
    ('tiny_olmo3', 'olmo3', 'olmo3', 'allenai/Olmo-3-7B-Think', 'text_dense', {
        'head_dim': 32
    }),
    ('tiny_lfm3', 'lfm3', 'lfm3', 'LiquidAI/LFM3-1.7B', 'text_dense', {
        'head_dim': 32
    }),
    ('tiny_c4ai', 'c4ai', 'c4ai', 'AI-ModelScope/c4ai-command-r-v01', 'text_dense', {}),
    ('tiny_gemma', 'gemma', 'gemma', 'AI-ModelScope/gemma-2b-it', 'text_dense', {
        'head_dim': 32
    }),
    ('tiny_hunyuan_v1_dense', 'hunyuan_v1_dense', 'hunyuan', 'Tencent-Hunyuan/Hunyuan-0.5B-Instruct', 'text_dense', {
        'head_dim': 32
    }),
    ('tiny_ernie4_5', 'ernie4_5', 'ernie', 'PaddlePaddle/ERNIE-4.5-0.3B-Base-PT', 'text_dense', {
        'head_dim': 32
    }),
    ('tiny_qwen3_thinking', 'qwen3', 'qwen3_thinking', 'Qwen/Qwen3-4B-Thinking-2507', 'text_dense', {}),
    ('tiny_qwen2_5_math', 'qwen2', 'qwen2_5_math', 'Qwen/Qwen2.5-Math-1.5B-Instruct', 'text_dense', {}),
    ('tiny_qwq_preview', 'qwen2', 'qwq_preview', 'Qwen/QwQ-32B-Preview', 'text_dense', {}),
    ('tiny_marco_o1', 'qwen2', 'marco_o1', 'AIDC-AI/Marco-o1', 'text_dense', {}),
    ('tiny_llama3', 'llama', 'llama3', 'LLM-Research/Meta-Llama-3-8B-Instruct', 'text_dense', {}),
    ('tiny_phi2', 'phi2', 'default', 'AI-ModelScope/phi-2', 'text_dense', {}),
    ('tiny_phi4', 'phi3', 'phi4', 'LLM-Research/phi-4', 'text_dense', {}),
    ('tiny_aya', 'aya', 'aya', 'AI-ModelScope/aya-expanse-8b', 'text_dense', {}),
    ('tiny_minicpm5', 'llama', 'minicpm5', 'OpenBMB/MiniCPM5-1B', 'text_dense', {}),
    ('tiny_minimind', 'llama', 'minimind', 'gongjy/MiniMind2', 'text_dense', {}),
    ('tiny_megrez', 'llama', 'megrez', 'InfiniAI/Megrez-3b-Instruct', 'text_dense', {}),
    ('tiny_codefuse_codellama', 'llama', 'codefuse_codellama', 'codefuse-ai/CodeFuse-CodeLlama-34B', 'text_dense', {}),
    ('tiny_numina', 'llama', 'numina', 'AI-ModelScope/NuminaMath-7B-TIR', 'text_dense', {}),
    ('tiny_dots1', 'dots1', 'dots1', 'rednote-hilab/dots.llm1.base', 'text_moe', {}),
    ('tiny_qwen3_moe_coder', 'qwen3_moe', 'qwen3_coder', 'Qwen/Qwen3-Coder-30B-A3B-Instruct', 'text_moe', {}),
    ('tiny_glm_edge', 'glm_edge', 'chatglm4', 'ZhipuAI/glm-edge-1.5b-chat', 'text_dense', {}),
    ('tiny_deepseek_llm', 'llama', 'deepseek', 'deepseek-ai/deepseek-llm-7b-base', 'text_dense', {}),
    ('tiny_deepseek_coder', 'llama', 'deepseek', 'deepseek-ai/deepseek-coder-1.3b-base', 'text_dense', {}),
    ('tiny_gemma2', 'gemma2', 'gemma', 'LLM-Research/gemma-2-2b-it', 'text_dense', {}),
    ('tiny_mimo', 'mimo', 'qwen', 'XiaomiMiMo/MiMo-7B-Base', 'text_dense', {}),
    ('tiny_nemotron_h', 'nemotron_h', 'nemotron_h', 'nv-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16',
     'text_moe', {}),
    ('tiny_qwen3_guard', 'qwen3', 'qwen3_guard', 'Qwen/Qwen3Guard-Gen-0.6B', 'text_dense', {}),
    ('tiny_qwen3_moe_thinking', 'qwen3_moe', 'qwen3_thinking', 'Qwen/Qwen3-30B-A3B-Thinking-2507', 'text_moe', {}),
    ('tiny_code_qwen', 'qwen2', 'qwen', 'Qwen/CodeQwen1.5-7B', 'text_dense', {}),
    ('tiny_qwen2_5_coder', 'qwen2', 'qwen2_5', 'Qwen/Qwen2.5-Coder-0.5B-Instruct', 'text_dense', {}),
    ('tiny_yi', 'llama', 'chatml', '01ai/Yi-6B', 'text_dense', {}),
    ('tiny_qwen2_moe', 'qwen2_moe', 'qwen', 'Qwen/Qwen1.5-MoE-A2.7B-Chat', 'text_moe', {}),
    ('tiny_ernie4_5_moe', 'ernie4_5_moe', 'ernie', 'PaddlePaddle/ERNIE-4.5-21B-A3B-Base-PT', 'text_moe', {}),
    ('tiny_olmoe', 'olmoe', 'olmoe', 'allenai/OLMoE-1B-7B-0125', 'text_moe', {}),
    ('tiny_olmoe_0924', 'olmoe', 'olmoe_0924', 'allenai/OLMoE-1B-7B-0924', 'text_moe', {}),
    ('tiny_devstral', 'mistral', 'devstral', 'mistralai/Devstral-Small-2505', 'text_dense', {
        'max_position_embeddings': 4096
    }),
    ('tiny_glm4_moe', 'glm4_moe', 'glm4_5', 'ZhipuAI/GLM-4.5-Air-Base', 'text_moe', {
        'tie_word_embeddings': False
    }),
    ('tiny_glm4_7', 'glm4_moe', 'glm4_7', 'ZhipuAI/GLM-4.7', 'text_moe', {
        'tie_word_embeddings': False
    }),
    ('tiny_ling', 'bailing_moe', 'ling', 'inclusionAI/Ling-lite', 'text_moe', {
        'tie_word_embeddings': False
    }),
    ('tiny_minimax_m2', 'minimax_m2', 'minimax_m2', 'MiniMax/MiniMax-M2', 'text_moe', {
        'tie_word_embeddings': False
    }),
    ('tiny_minimax_m2_1', 'minimax_m2', 'minimax_m2_1', 'MiniMax/MiniMax-M2.1', 'text_moe', {
        'tie_word_embeddings': False
    }),
    ('tiny_minimax_m2_5', 'minimax_m2', 'minimax_m2_5', 'MiniMax/MiniMax-M2.5', 'text_moe', {
        'tie_word_embeddings': False
    }),
    ('tiny_minimax_m2_7', 'minimax_m2', 'minimax_m2_7', 'MiniMax/MiniMax-M2.7', 'text_moe', {
        'tie_word_embeddings': False
    }),
    ('tiny_qwen3_next', 'qwen3_next', 'qwen3_nothinking', 'Qwen/Qwen3-Next-80B-A3B-Instruct', 'text_moe', {
        'tie_word_embeddings': False
    }),
    ('tiny_qwen3_next_thinking', 'qwen3_next', 'qwen3_thinking', 'Qwen/Qwen3-Next-80B-A3B-Thinking', 'text_moe', {
        'tie_word_embeddings': False
    }),
    ('tiny_qwen3_next_coder', 'qwen3_next', 'qwen3_coder', 'Qwen/Qwen3-Coder-Next-Base', 'text_moe', {
        'tie_word_embeddings': False
    }),
    ('tiny_qwen3_5_moe', 'qwen3_5_moe', 'qwen3_5', 'Qwen/Qwen3.5-35B-A3B-Base', 'text_moe', {
        'tie_word_embeddings': False
    }),
    ('tiny_qwen3_8', 'qwen3_5', 'qwen3_8', 'Qwen/Qwen3.8-27B', 'text_dense', {
        'tie_word_embeddings': False
    }),
    ('tiny_qwen3_8_moe', 'qwen3_5_moe', 'qwen3_8', 'Qwen/Qwen3.8-2.4T-A95B', 'text_moe', {
        'tie_word_embeddings': False
    }),
    ('tiny_glm4_moe_lite', 'glm4_moe_lite', 'glm4_7', 'ZhipuAI/GLM-4.7-Flash', 'text_moe', {
        'tie_word_embeddings': False,
        'qk_rope_head_dim': 64
    }),
]

#: Extra probe args for families whose engine/template configuration differs from the default.
PROBE_EXTRAS = {
    'tiny_qwen3_5': ('--gdn-prefill-backend', 'triton'),
    'tiny_qwen2_moe': ('--vllm-moe-backend', 'triton'),
    'tiny_ernie4_5_moe': ('--vllm-moe-backend', 'triton'),
    'tiny_olmoe': ('--vllm-moe-backend', 'triton'),
    'tiny_olmoe_0924': ('--vllm-moe-backend', 'triton'),
    'tiny_devstral': ('--max-model-len', '2048', '--template-max-length', '2048'),
    'tiny_glm4_moe': ('--vllm-moe-backend', 'triton'),
    'tiny_glm4_7': ('--vllm-moe-backend', 'triton'),
    'tiny_ling': ('--vllm-moe-backend', 'triton'),
    'tiny_minimax_m2': ('--vllm-moe-backend', 'triton'),
    'tiny_minimax_m2_1': ('--vllm-moe-backend', 'triton'),
    'tiny_minimax_m2_5': ('--vllm-moe-backend', 'triton'),
    'tiny_minimax_m2_7': ('--vllm-moe-backend', 'triton'),
    'tiny_qwen3_next': ('--gdn-prefill-backend', 'triton'),
    'tiny_qwen3_next_thinking': ('--gdn-prefill-backend', 'triton'),
    'tiny_qwen3_next_coder': ('--gdn-prefill-backend', 'triton'),
    'tiny_qwen3_5_moe': ('--gdn-prefill-backend', 'triton', '--vllm-moe-backend', 'triton'),
    'tiny_qwen3_8': ('--gdn-prefill-backend', 'triton'),
    'tiny_qwen3_8_moe': ('--gdn-prefill-backend', 'triton', '--vllm-moe-backend', 'triton'),
    'tiny_glm4_moe_lite': ('--vllm-attn-backend', 'TRITON_MLA', '--vllm-moe-backend', 'triton'),
}


def _build_tiny(dest: Path, model_type: str, tokenizer_id: str, overrides: dict) -> Path:
    from tests.v5.tiny import TinyModel
    from tests.v5.tiny_loader import loader_builder

    path = Path(
        TinyModel.build(
            dest, tokenizer_id=tokenizer_id, builder=loader_builder(model_type), **{
                **BASE_OVERRIDES,
                **overrides
            }))
    snapshot = Path(TinyModel.tokenizer_dir(tokenizer_id))
    for filename in ('preprocessor_config.json', 'video_preprocessor_config.json'):
        src = snapshot / filename
        if src.exists() and not (path / filename).exists():
            shutil.copy2(src, path / filename)
    # The snapshot config can carry remote-code/quantization hooks that do not match the random bf16
    # tiny weights; the registered loader path already ran the family hooks. Keep auto_map only when
    # the loader copied the referenced remote modules into the tiny directory.
    config_path = path / 'config.json'
    config = json.loads(config_path.read_text())

    def _fix_mrope(obj):
        if isinstance(obj, dict):
            section = obj.get('mrope_section')
            if isinstance(section, list) and section:
                text_cfg = config.get('text_config') or {}
                head_dim = obj.get('head_dim') or text_cfg.get('head_dim') or config.get('head_dim')
                partial = obj.get('partial_rotary_factor')
                if partial is None:
                    partial = text_cfg.get('partial_rotary_factor', config.get('partial_rotary_factor', 1.0))
                if head_dim:
                    target = int(head_dim * (partial or 1.0)) // 2
                    total = sum(section)
                    if target > 0 and total != target:
                        raw = [max(1, int(x * target / total)) for x in section]
                        while sum(raw) > target:
                            idx = max(range(len(raw)), key=lambda i: raw[i])
                            raw[idx] -= 1
                        while sum(raw) < target:
                            idx = raw.index(max(raw))
                            raw[idx] += 1
                        obj['mrope_section'] = raw
            for value in obj.values():
                _fix_mrope(value)
        elif isinstance(obj, list):
            for value in obj:
                _fix_mrope(value)

    _fix_mrope(config)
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
        '--model-path',
        str(model),
        '--model-type',
        model_type,
        '--template',
        template,
        '--family',
        family,
        '--mode',
        'same_weight',
        '--limit-specs',
        '2',
        '--max-new-tokens',
        '8',
        '--max-model-len',
        '512',
        '--gpu-mem-util',
        '0.08',
        '--out',
        str(out),
        *PROBE_EXTRAS.get(name, ()),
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
