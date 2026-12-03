# Copyright (c) ModelScope Contributors. All rights reserved.
"""Megatron fp8 must be WIRED and must TRAIN -- the existing suite only proves it is accepted.

``component/megatron/test_low_precision.py`` is entirely config/AST: it checks the fp8/fp4 knobs
validate, that the kwargs are forwarded under Megatron's names, and that the amax defaults match
legacy rather than Megatron. Not one test builds a model or runs a quantized GEMM. That is the
refactor's difficulty (3) -- "a field existing is not the field being wired" -- and difficulty (7):
the completeness guard proves classification completeness, not behaviour. ``attn_impl`` was already
found silently ignored on Megatron while every forwarding assertion stayed green.

The real gate is ``transformer_block.forward``'s ``if self.config.fp8:`` (mcore-bridge
``model/modules/transformer_block.py``), which selects ``get_fp8_context(config)`` for the delayed
recipe. So the load-bearing question is whether ``ModelConfig.fp8_format`` lands on the BUILT model's
``config.fp8`` -- a forwarded kwarg that never reaches the config leaves fp8 silently off.

PLAN (case | input | expected | failure it kills):
* fp8_reaches_the_built_model | build the real mcore model with fp8='hybrid'/delayed/amax 1024
  | decoder.config.fp8=='hybrid', fp8_recipe==delayed, amax_history_len==1024; and with fp8 unset
    config.fp8 is None
  | the kwarg being dropped between builder and model: fp8 declared, forwarded, never applied.
* fp8_gemm_executes | a real TE Linear fwd+bwd under DelayedScaling on this device
  | finite output AND finite non-zero weight grad
  | fp8 accepted by config but the quantized kernel failing / producing garbage on this hardware.

Both use the RUNTIME capability, never the device name: this box masks the name ('NVIDIA L20C')
while the CUDA runtime reports cc=10.0 / 148 SM (B200), so a name-based gate would mis-detect.
Unavailable hardware/TE is a SKIP with a stated reason, never a silent pass or an xfail.
"""
import pytest

pytestmark = [pytest.mark.slow, pytest.mark.accel(1)]


def _fp8_runtime_reason():
    """Why fp8 cannot run here, or None when it can (runtime capability, not the masked name)."""
    import torch
    if not torch.cuda.is_available():
        return 'no CUDA device'
    major, minor = torch.cuda.get_device_capability()
    if major < 9:
        return f'fp8 needs Hopper/Blackwell; runtime capability is {major}.{minor}'
    try:
        from transformer_engine.common import recipe
    except ImportError as e:
        return f'transformer_engine unavailable: {e}'
    if not hasattr(recipe, 'DelayedScaling'):
        return 'this transformer_engine build has no DelayedScaling recipe'
    return None


@pytest.fixture(scope='module')
def tiny_model_dir(tmp_path_factory):
    from tests.v5.tiny import TinyModel
    return TinyModel.build(tmp_path_factory.mktemp('fp8_wiring') / 'model')


@pytest.fixture(scope='module')
def single_rank_parallel_state():
    """get_mcore_model reads mpu for pre/post_process, so a real (world-1) group is required."""
    import os

    import torch.distributed as dist
    from megatron.core import parallel_state

    if not dist.is_initialized():
        os.environ.setdefault('MASTER_ADDR', '127.0.0.1')
        os.environ.setdefault('MASTER_PORT', '29597')
        dist.init_process_group('nccl', rank=0, world_size=1)
    if not parallel_state.model_parallel_is_initialized():
        parallel_state.initialize_model_parallel(1, 1)
    yield


def _build_decoder_config(model_dir, *, fp8_format):
    """Build the REAL model and return the config its transformer block will read at forward time.

    Mirrors twinkle's MegatronBridgeBackend.build_config: hf_to_mcore_config on the checkpoint, then
    the quantization kwargs the builder forwards under Megatron's names (builder/model.py
    _apply_fp8_kwargs: fp8_format->fp8, plus recipe/amax history/algo).
    """
    import torch
    from transformers import AutoConfig

    from mcore_bridge import ModelConfig, get_mcore_model, hf_to_mcore_config

    kwargs = hf_to_mcore_config(AutoConfig.from_pretrained(model_dir))
    kwargs.pop('use_cpu_initialization', None)
    if fp8_format is not None:
        kwargs.update(fp8=fp8_format, fp8_recipe='delayed', fp8_amax_history_len=1024,
                      fp8_amax_compute_algo='max')
    config = ModelConfig(use_cpu_initialization=True, params_dtype=torch.bfloat16, bf16=True, **kwargs)
    models = get_mcore_model(config)
    return models[0].decoder.config


def test_fp8_format_reaches_the_built_models_config(tiny_model_dir, single_rank_parallel_state):
    """The kwarg must land on the model that RUNS, which is what transformer_block's gate reads.

    Reverse-verify: drop ``fp8`` from the forwarded kwargs and the first assertion fails on
    ``config.fp8 is None`` -- i.e. exactly the silently-unquantized run the AST suite cannot see.
    """
    reason = _fp8_runtime_reason()
    if reason:
        pytest.skip(f'fp8 not executable here: {reason}')

    from megatron.core.enums import Fp8Recipe

    config = _build_decoder_config(str(tiny_model_dir), fp8_format='hybrid')
    assert config.fp8 == 'hybrid', (
        f'fp8_format was forwarded but the built model reads config.fp8={config.fp8!r}: '
        'transformer_block would skip get_fp8_context and train in plain bf16')
    assert config.fp8_recipe == Fp8Recipe.delayed, f'fp8_recipe={config.fp8_recipe!r}'
    assert config.fp8_amax_history_len == 1024, (
        f'amax history {config.fp8_amax_history_len} != the requested 1024; legacy defaults differ '
        "from Megatron's (1), so a dropped forward silently changes the scaling window")


def test_fp8_is_absent_when_not_requested(tiny_model_dir, single_rank_parallel_state):
    """The control: no fp8_format must leave the gate closed, so the case above is not vacuous."""
    config = _build_decoder_config(str(tiny_model_dir), fp8_format=None)
    assert config.fp8 is None, f'fp8 leaked into an unquantized run: {config.fp8!r}'


def test_a_real_fp8_gemm_trains_on_this_device(single_rank_parallel_state):
    """fp8 must execute, not merely be declarable: a real TE fwd+bwd under DelayedScaling.

    Finite output alone is insufficient (bf16 is finite too), so the weight gradient must also be
    finite AND non-zero -- a dead quantized path can return finite zeros.
    """
    reason = _fp8_runtime_reason()
    if reason:
        pytest.skip(f'fp8 not executable here: {reason}')

    import torch
    import transformer_engine.pytorch as te
    from transformer_engine.common import recipe

    linear = te.Linear(256, 256, bias=False, params_dtype=torch.bfloat16).cuda()
    x = torch.randn(64, 256, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    with te.fp8_autocast(enabled=True, fp8_recipe=recipe.DelayedScaling()):
        out = linear(x)
    out.float().pow(2).mean().backward()

    grad = linear.weight.grad
    assert bool(torch.isfinite(out).all()), 'fp8 forward produced non-finite activations'
    assert grad is not None and bool(torch.isfinite(grad).all()), 'fp8 backward produced non-finite grads'
    assert float(grad.abs().max()) > 0, 'fp8 backward produced an all-zero gradient: the path is dead'