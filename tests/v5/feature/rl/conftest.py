# Copyright (c) ModelScope Contributors. All rights reserved.
"""Suite conventions: RL always runs ``mode='ray'`` through the real CLI lifecycle (no local-mode RL
exists); megatron and transformers must behave identically outside ``generate``; no mocks --
post-conditions are read back from the written checkpoint. Heavy tests are ``slow`` (+ ``accel(N)``)
gated."""
import json
import os
import pytest
from typing import Any, Dict, List, Optional

#: Real cached 0.5B, for the paths that need genuine generation quality (vLLM rollout determinism,
#: legacy loss parity). Wiring-only paths use the tiny random checkpoints below instead.
MODEL_TEXT = 'Qwen/Qwen2.5-0.5B-Instruct'

#: The online family rolls out on an independent vLLM/SGLang sampler and weight-syncs into it; the
#: offline preference family only forwards a fixed chosen/rejected dataset. Mirrors run_rl's dispatch.
ONLINE_TYPES = frozenset({'grpo', 'ppo', 'rft', 'gkd'})
OFFLINE_TYPES = frozenset({'dpo', 'kto', 'cpo', 'orpo', 'simpo', 'rm'})

# --- the driver -----------------------------------------------------------------------------


def _force_rl_placement(configs: Dict[str, Any]) -> None:
    """Replicate the CLI's Ray/vLLM placement forcing, which lives in the argv parser and is
    bypassed by programmatic callers of ``run_rl_configs``.

    Online types get a vLLM sampler on their own GPUs (standalone by default) and Ray mode; the
    offline family is Ray with no sampler. Colocate time-sharing must be requested explicitly via
    ``sampler_mode='colocate'`` so the shipped default stays under test.
    """
    rl_config = configs['rl_config']
    rollout_config = configs['rollout_config']
    distributed_config = configs['distributed_config']
    if rl_config.rl_type in ONLINE_TYPES:
        rollout_config.use_vllm = True
        rollout_config.sampler_mode = rollout_config.sampler_mode or 'standalone'
        distributed_config.mode = 'ray'
    elif rl_config.rl_type in OFFLINE_TYPES:
        distributed_config.mode = 'ray'


def run_rl(configs: Dict[str, Any]) -> List[dict]:
    """Drive one RL run through the real CLI lifecycle and return its loss history.

    Tears down any Ray session left by an earlier ``run_rl`` in the SAME test first, so tests that
    run twice (backend equivalence, parity) need no manual reset.
    """
    from swift.dev.cli.rl import run_rl_configs
    from tests.v5._twinkle_runtime import reset_twinkle_runtime

    reset_twinkle_runtime()
    _force_rl_placement(configs)
    return run_rl_configs(configs)


#: RolloutConfig fields that place or size the sampler; a test naming any of it places the sampler itself.
_SAMPLER_PLACEMENT_FIELDS = frozenset({
    'sampler_parallel_spec', 'sampler_mode', 'vllm_tensor_parallel_size', 'vllm_pipeline_parallel_size',
    'vllm_data_parallel_size', 'sglang_tp_size', 'sglang_pp_size', 'sglang_dp_size'
})


def _trainer_spec(cards: int, dist_over: Optional[Dict[str, Any]]) -> str:
    """The one layout ``cards`` cards and the bare Megatron knobs in ``dist_over`` describe.

    tensor/pipeline/context parallel spend the cards; the rest is data parallel. Experts, virtual
    stages and the sequence-parallel flag ride along in the same ``parallel_spec``.
    """
    over = dist_over or {}

    def size(name, default=1):
        return int(over.get(name) or default)

    tp, pp, cp = size('tensor_model_parallel_size'), size('pipeline_model_parallel_size'), size('context_parallel_size')
    spec = f'dp{cards // (tp * pp * cp)}'
    for axis, width in (('tp', tp), ('pp', pp), ('cp', cp), ('ep', size('expert_model_parallel_size')),
                        ('etp', size('expert_tensor_parallel_size')), ('vpp',
                                                                       size('virtual_pipeline_model_parallel_size'))):
        if width > 1:
            spec += f'{axis}{width}'
    if over.get('sequence_parallel'):
        spec += 'sp'
    return spec


def rl_configs(
    *,
    rl_type: str,
    model: str,
    dataset: Any,
    out_dir: str,
    nproc: int = 1,
    backend: Optional[str] = None,
    tuner: Optional[str] = 'lora',
    model_type: Optional[str] = None,
    template: Optional[str] = None,
    max_steps: int = 2,
    model_over: Optional[Dict[str, Any]] = None,
    template_over: Optional[Dict[str, Any]] = None,
    dataset_over: Optional[Dict[str, Any]] = None,
    train_over: Optional[Dict[str, Any]] = None,
    dist_over: Optional[Dict[str, Any]] = None,
    ckpt_over: Optional[Dict[str, Any]] = None,
    tuner_over: Optional[Dict[str, Any]] = None,
    rollout_over: Optional[Dict[str, Any]] = None,
    rlhf_over: Optional[Dict[str, Any]] = None,
    reward_over: Optional[Dict[str, Any]] = None,
    generation_over: Optional[Dict[str, Any]] = None,
    megatron_over: Optional[Dict[str, Any]] = None,
    moe_over: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the ``run_rl_configs`` config mapping with tiny-run defaults; each ``*_over`` dict is
    merged onto that Config's defaults, so a test states only what its dimension varies.

    Defaults suit a 1-2 step run on one card: batch 1 / ga 1, eager vLLM at low memory utilisation,
    greedy generation, ``logging_steps=1``, and ``dataset_shuffle`` off for reproducible
    parity/resume runs.
    """
    from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, GenerationConfig, LoggingConfig,
                                  MegatronConfig, ModelConfig, MoEConfig, PluginConfig, QuantizeConfig, RewardConfig,
                                  RLConfig, RolloutConfig, TemplateConfig, TrainConfig, TunerConfig)

    def _merge(cls, over, **base):
        return cls(**{**base, **(over or {})})

    datasets = [dataset] if isinstance(dataset, str) else list(dataset)
    model_config = _merge(ModelConfig, model_over, model=model, model_type=model_type, torch_dtype='bfloat16')
    template_config = _merge(TemplateConfig, template_over, template=template, max_length=1024)
    dataset_config = _merge(DatasetConfig, dataset_over, dataset=datasets, dataset_shuffle=False, data_seed=42)
    train_base = dict(
        learning_rate=1e-4,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        max_steps=max_steps,
        seed=42,
    )
    # On megatron leave optim unnamed: naming it (even at TrainConfig's own default) is an opt-in
    # under the _explicit_fields contract, and validate.py's _HF_ONLY row then rejects it.
    if backend != 'megatron':
        train_base['optim'] = 'adamw'
    train_config = _merge(TrainConfig, train_over, **train_base)
    distributed_config = _merge(
        DistributedConfig, dist_over, backend=backend, mode='ray', parallel_spec=_trainer_spec(nproc, dist_over))
    checkpoint_config = _merge(
        CheckpointConfig, ckpt_over, output_dir=out_dir, save_strategy='steps', save_steps=max_steps)
    tuner_config = None
    if tuner is not None:
        tuner_config = _merge(
            TunerConfig, tuner_over, tuner=tuner, lora_rank=8, lora_alpha=32, target_modules=['all-linear'])
    # vLLM at low utilisation + eager (no CUDA-graph capture) so a colocated sampler fits beside the
    # trainer on one card; a short model_len bounds the KV cache. Overridable per dimension.
    rollout_base = dict(
        rollout_sampler='vllm', vllm_gpu_memory_utilization=0.4, vllm_enforce_eager=True, vllm_max_model_len=512)
    # A run without colocation gives the sampler its own card, so its layout has to be named.
    if not _SAMPLER_PLACEMENT_FIELDS & set(rollout_over or {}):
        rollout_base['sampler_parallel_spec'] = 'dp1'
    rollout_config = _merge(RolloutConfig, rollout_over, **rollout_base)
    rl_config = _merge(RLConfig, rlhf_over, rl_type=rl_type, max_completion_length=64)
    # The reward channels (--orm/--prm, their weights and rule hyperparameters) live on their OWN
    # RewardConfig, not on RLConfig -- a test varies them through reward_over.
    reward_config = _merge(RewardConfig, reward_over)
    generation_config = _merge(GenerationConfig, generation_over, max_new_tokens=32, temperature=0.0)
    logging_config = LoggingConfig(report_to=['none'], logging_steps=1)
    megatron_config = _merge(MegatronConfig, megatron_over) if megatron_over else None
    moe_config = _merge(MoEConfig, moe_over) if moe_over else None

    return {
        'model_config': model_config,
        'plugin_config': PluginConfig(),
        'template_config': template_config,
        'dataset_config': dataset_config,
        'train_config': train_config,
        'distributed_config': distributed_config,
        'checkpoint_config': checkpoint_config,
        'logging_config': logging_config,
        'tuner_config': tuner_config,
        'generation_config': generation_config,
        'rollout_config': rollout_config,
        'rl_config': rl_config,
        'reward_config': reward_config,
        'quantize_config': QuantizeConfig(),
        'megatron_config': megatron_config,
        'moe_config': moe_config,
    }


# --- checkpoint read-back helpers (post-conditions read the artifact, not memory) -------------


def read_args_json(ckpt_dir: str) -> dict:
    with open(os.path.join(ckpt_dir, 'args.json')) as f:
        return json.load(f)


def lora_b_nonzero(ckpt_dir: str) -> bool:
    """True if some ``lora_B`` read back from the checkpoint safetensors is non-zero; it starts at
    exactly zero, so non-zero on disk proves the optimizer really updated the adapter."""
    import glob
    from safetensors.torch import load_file

    for path in glob.glob(os.path.join(ckpt_dir, '*.safetensors')):
        tensors = load_file(path)
        for name, tensor in tensors.items():
            if 'lora_B' in name and float(tensor.abs().max()) > 0.0:
                return True
    return False


# --- fixtures ---------------------------------------------------------------------------------


@pytest.fixture(scope='session')
def text_model_path():
    """Local path to the real cached 0.5B text model, resolved once per session."""
    from modelscope import snapshot_download
    return snapshot_download(MODEL_TEXT)


@pytest.fixture(scope='session')
def tiny_qwen2_5(tmp_path_factory):
    """A 4-layer random-weight dense Qwen2.5 checkpoint (real tokenizer) for wiring-only RL runs."""
    from tests.v5.tiny import TinyModel
    dest = tmp_path_factory.mktemp('tiny_qwen2_5') / 'model'
    return TinyModel.build(dest)


@pytest.fixture(scope='session')
def tiny_qwen2_5_teacher(tmp_path_factory):
    """A second tiny dense checkpoint with DIFFERENT random weights, for a real (non-self) teacher:
    a self teacher equals the student at init, so the divergence and its gradient would be exactly
    zero and ``lora_B`` would never move."""
    from tests.v5.tiny import TinyModel
    dest = tmp_path_factory.mktemp('tiny_qwen2_5_teacher') / 'model'
    return TinyModel.build(dest)


@pytest.fixture(scope='session')
def tiny_qwen3_moe(tmp_path_factory):
    """A tiny random-weight Qwen3-MoE checkpoint (4 experts) for the R2/R3 + MoE-backend dimensions."""
    from tests.v5.tiny import TinyModel
    from tests.v5.tiny_loader import loader_builder
    dest = tmp_path_factory.mktemp('tiny_qwen3_moe') / 'model'
    return TinyModel.build(
        dest,
        tokenizer_id='Qwen/Qwen3-30B-A3B',
        builder=loader_builder('qwen3_moe'),
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
    )


@pytest.fixture(scope='session')
def tiny_qwen3_moe_teacher(tmp_path_factory):
    """A distinct tiny Qwen3-MoE checkpoint for non-self teacher parallelism tests."""
    from tests.v5.tiny import TinyModel
    from tests.v5.tiny_loader import loader_builder
    dest = tmp_path_factory.mktemp('tiny_qwen3_moe_teacher') / 'model'
    return TinyModel.build(
        dest,
        tokenizer_id='Qwen/Qwen3-30B-A3B',
        builder=loader_builder('qwen3_moe'),
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
    )


@pytest.fixture(scope='session')
def tiny_qwen3_5(tmp_path_factory):
    """A tiny random-weight Qwen3.5 checkpoint (linear-attention/GDN layers) with its VL processor
    files for the GDN prefill-backend consistency dimension."""
    import os
    import shutil

    from tests.v5.tiny import TinyModel
    from tests.v5.tiny_loader import build_tiny_multimodal

    dest = tmp_path_factory.mktemp('tiny_qwen3_5') / 'model'
    model = build_tiny_multimodal(
        str(dest),
        model_type='qwen3_5',
        model_id='Qwen/Qwen3.5-2B',
        dims={
            'hidden_size': 128,
            'intermediate_size': 256,
            'num_attention_heads': 4,
            'num_key_value_heads': 2,
            'head_dim': 32,
            'linear_num_key_heads': 4,
            'linear_num_value_heads': 4,
            'linear_key_head_dim': 64,
            'linear_value_head_dim': 64,
        })
    # processor.save_pretrained writes processor_config.json only; the image/video processor files
    # are required by the serving processor and live beside the original tokenizer/config.
    snapshot = TinyModel.tokenizer_dir('Qwen/Qwen3.5-2B')
    for name in ('preprocessor_config.json', 'video_preprocessor_config.json'):
        src = os.path.join(snapshot, name)
        dst = os.path.join(model, name)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy(src, dst)
    return model


@pytest.fixture(scope='session')
def tiny_qwen3_5_sglang(tmp_path_factory):
    """4-layer Qwen3.5 (last full-attention layer) for SGLang; 2-layer all-linear fails SGLang's KV pool."""
    import os
    import shutil

    from tests.v5.tiny import TinyModel
    from tests.v5.tiny_loader import build_tiny_multimodal

    dest = tmp_path_factory.mktemp('tiny_qwen3_5_sglang') / 'model'
    model = build_tiny_multimodal(
        str(dest),
        model_type='qwen3_5',
        model_id='Qwen/Qwen3.5-2B',
        dims={
            'num_hidden_layers': 4,
            'hidden_size': 128,
            'intermediate_size': 256,
            'num_attention_heads': 4,
            'num_key_value_heads': 2,
            'head_dim': 32,
            'linear_num_key_heads': 4,
            'linear_num_value_heads': 4,
            'linear_key_head_dim': 64,
            'linear_value_head_dim': 64,
        })
    snapshot = TinyModel.tokenizer_dir('Qwen/Qwen3.5-2B')
    for name in ('preprocessor_config.json', 'video_preprocessor_config.json'):
        src = os.path.join(snapshot, name)
        dst = os.path.join(model, name)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy(src, dst)
    return model


@pytest.fixture(scope='session')
def tiny_vl(tmp_path_factory):
    """A tiny random-weight Qwen2.5-VL checkpoint (model + image processor) for the multimodal dimension."""
    from tests.v5.tiny_loader import build_tiny_multimodal
    dest = tmp_path_factory.mktemp('tiny_vl') / 'model'
    return build_tiny_multimodal(str(dest), model_type='qwen2_5_vl', model_id='Qwen/Qwen2.5-VL-3B-Instruct')


@pytest.fixture(scope='session')
def tiny_omni(tmp_path_factory):
    """A tiny random-weight Qwen2.5-Omni checkpoint (thinker + talker) for the audio RL dimension."""
    from tests.v5.tiny_loader import build_tiny_multimodal
    dest = tmp_path_factory.mktemp('tiny_omni') / 'model'
    return build_tiny_multimodal(str(dest), model_type='qwen2_5_omni', model_id='Qwen/Qwen2.5-Omni-3B')


@pytest.fixture
def write_jsonl():
    """Return a writer that dumps a list of row dicts to a ``.jsonl`` path."""

    def _write(path, rows):
        with open(path, 'w', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        return str(path)

    return _write


@pytest.fixture
def assert_rl_trained():
    """The RL post-condition checker: steps ran, loss finite and below ``max_loss``, and a
    self-describing checkpoint (``*.safetensors`` + ``args.json``) written and readable from disk.

    * ``require_keys`` -- history fields the dimension needs (PPO's ``reward``/``value_loss``, GRPO's
      ``entropy``); an offline run emits only ``loss``/``grad_norm``.
    * ``lora=True`` -- read ``lora_B`` back from the checkpoint and require it non-zero (real training);
      set False for a full-parameter run (no adapter).
    * ``expect_task_type`` / ``expect_tuner_type`` -- force_load keys ``args.json`` must carry so
      ``swift infer`` does not silently downgrade the checkpoint (rm -> seq_cls, LoRA -> lora).
    """

    def _assert(history,
                configs,
                rl_type,
                *,
                max_loss,
                require_keys=(),
                lora=True,
                expect_task_type=None,
                expect_tuner_type='lora'):
        assert history, f'{rl_type}: recipe produced no optimizer steps'
        losses = [r['loss'] for r in history]
        # loss == loss is the NaN test (NaN != itself); not a typo.
        assert all(loss == loss and abs(loss) != float('inf') for loss in losses), \
            f'{rl_type}: non-finite loss: {losses}'
        assert abs(losses[-1]) < max_loss, \
            f'{rl_type}: converged loss out of sane range (<{max_loss}) -- raw sum or diverged: {losses}'
        for key in require_keys:
            assert all(key in r for r in history), f'{rl_type}: {key!r} missing from history {history}'

        # Read output_dir back from the config: process_and_validate_configs mutates it in place to
        # the add_version subdir (v0-<ts>), which is the layout production writes.
        out_dir = configs['checkpoint_config'].output_dir
        ckpt = os.path.join(out_dir, 'checkpoint-final')
        assert os.path.isdir(ckpt), f'{rl_type}: no final checkpoint at {ckpt}'
        files = set(os.listdir(ckpt))
        assert any(f.endswith('.safetensors') for f in files), f'{rl_type}: no weights in {sorted(files)}'
        assert 'args.json' in files, f'{rl_type}: checkpoint not self-describing: {sorted(files)}'
        args = read_args_json(ckpt)
        if expect_task_type is not None:
            assert args.get('task_type') == expect_task_type, \
                f'{rl_type}: args.json task_type={args.get("task_type")!r}, expected {expect_task_type!r}'
        if expect_tuner_type is not None:
            assert args.get('tuner_type') == expect_tuner_type, \
                f'{rl_type}: args.json tuner_type={args.get("tuner_type")!r}, expected {expect_tuner_type!r}'
        if lora:
            assert lora_b_nonzero(ckpt), \
                f'{rl_type}: every lora_B is still zero on disk -- the optimizer never updated the adapter'
        return losses

    return _assert


# --- RL datasets: preference/prompt-only reuse tests.v5.tiny.TinyData; RL-specific shapes below ---
# Formats match examples/rl/data/*.jsonl and the registered loaders.

_PROMPTS = ('What is 2+2?', 'Name a colour.', 'Say hello.', 'Count to three.')


def kto_rows(n: int = 8) -> List[dict]:
    """KTO is UNPAIRED: one completion per row with a binary desirability ``label`` (no
    ``rejected_response``); alternating labels keep both branches of ``KTOLoss`` live."""
    rows = []
    for i in range(n):
        rows.append({
            'messages': [
                {
                    'role': 'user',
                    'content': _PROMPTS[i % len(_PROMPTS)]
                },
                {
                    'role': 'assistant',
                    # Completions must be pairwise distinct: the encoder builds its mismatched KL batch
                    # from different rows' completions and refuses an all-identical batch.
                    'content': f'a good answer {i}' if i % 2 == 0 else f'a bad answer {i}'
                }
            ],
            'label':
            i % 2 == 0,
        })
    return rows


def rft_math_rows(n: int = 4) -> List[dict]:
    """RFT best-of-n rows: a prompt plus a ``solution`` ground truth; ``--orm accuracy`` reads it
    against the completion's ``\\boxed{}`` answer."""
    rows = []
    for i in range(n):
        answer = 42 + i
        rows.append({
            'messages': [{
                'role': 'user',
                'content': f'Compute the answer and put it in \\boxed{{}}. Target value is {answer}.'
            }],
            'solution':
            f'The answer is \\boxed{{{answer}}}.',
        })
    return rows


def privileged_rows(n: int = 4) -> List[dict]:
    """Privileged GKD rows: a prompt plus a ``teacher_prompt`` (mirrors examples/rl/data/privileged.jsonl)."""
    rows = []
    for i in range(n):
        rows.append({
            'messages': [{
                'role': 'user',
                'content': _PROMPTS[i % len(_PROMPTS)]
            }],
            'teacher_prompt': f'Reference solution for {_PROMPTS[i % len(_PROMPTS)]}: answer concisely.',
        })
    return rows


def write_image(path, size: int = 56) -> str:
    """A tiny deterministic RGB PNG on disk, big enough for one Qwen2.5-VL vision patch grid."""
    import numpy as np
    from PIL import Image
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8)).save(str(path))
    return str(path)


def write_audio(path, seconds: float = 1.0, sampling_rate: int = 16000) -> str:
    """A tiny deterministic mono wav on disk, long enough for the audio tower to emit patches."""
    import numpy as np
    import soundfile as sf
    t = np.arange(int(round(seconds * sampling_rate))) / sampling_rate
    sf.write(str(path), (0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), sampling_rate)
    return str(path)


def multimodal_prompt_rows(image_paths: List[str]) -> List[dict]:
    """VL GRPO/RFT prompts: an ``<image>`` placeholder plus a parallel ``images`` column, the form
    ``to_trajectory`` threads onto the rollout Trajectory. The template validates the placeholder /
    image-count match, and ``images`` stays in ``prompt_extras`` so a reward can assert it survived
    to scoring."""
    return [{
        'messages': [{
            'role': 'user',
            'content': '<image>Describe this image in one short sentence.'
        }],
        'images': [image_paths[i % len(image_paths)]],
    } for i in range(len(image_paths))]


def audio_prompt_rows(audio_paths: List[str]) -> List[dict]:
    """Omni audio GRPO prompts: an ``<audio>`` placeholder plus a parallel ``audios`` column, the
    form ``to_trajectory`` threads onto the rollout Trajectory. ``audios`` stays in ``prompt_extras``
    so a reward can assert it survived to scoring."""
    return [{
        'messages': [{
            'role': 'user',
            'content': '<audio>Describe this audio in one short sentence.'
        }],
        'audios': [audio_paths[i % len(audio_paths)]],
    } for i in range(len(audio_paths))]


@pytest.fixture
def rl_data(tmp_path, write_jsonl):
    """No-arg writers for each RL dataset shape; each returns the written ``.jsonl`` path."""
    from tests.v5.tiny import TinyData

    class _RLData:

        def preference(self, n: int = 8):
            """dpo / cpo / orpo / simpo / rm: a chosen turn plus a ``rejected_response``."""
            return TinyData.preference(tmp_path / 'preference.jsonl', n=n)

        def prompt_only(self, n: int = 4):
            """grpo / ppo: prompts with no assistant turn to learn from."""
            return TinyData.prompt_only(tmp_path / 'prompts.jsonl', n=n)

        def kto(self, n: int = 8):
            return write_jsonl(tmp_path / 'kto.jsonl', kto_rows(n))

        def rft_math(self, n: int = 4):
            return write_jsonl(tmp_path / 'rft_math.jsonl', rft_math_rows(n))

        def privileged(self, n: int = 4):
            return write_jsonl(tmp_path / 'privileged.jsonl', privileged_rows(n))

        def multimodal(self, n_images: int = 2):
            images = [write_image(tmp_path / f'img_{i}.png') for i in range(n_images)]
            return write_jsonl(tmp_path / 'vl_prompts.jsonl', multimodal_prompt_rows(images))

        def audio(self, n_audios: int = 2):
            audios = [write_audio(tmp_path / f'aud_{i}.wav') for i in range(n_audios)]
            return write_jsonl(tmp_path / 'audio_prompts.jsonl', audio_prompt_rows(audios))

    return _RLData()
