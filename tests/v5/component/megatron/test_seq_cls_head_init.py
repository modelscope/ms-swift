# Copyright (c) ModelScope Contributors. All rights reserved.
"""The seq_cls / value head must be initialised when the checkpoint carries no ``score.weight``.

PPO's Megatron critic (and any ``task_type='seq_cls'`` run started from a causal_lm checkpoint) builds
a fresh ``num_labels``-wide output head.  Two independent mechanisms both decline to fill it:

* mcore-bridge sets ``ModelConfig.perform_initialization = False`` -- correct for the backbone, whose
  every tensor comes from the checkpoint.  megatron-core's ``TELinear`` wraps the init callable in
  ``condition_init_method(config, init_method)``, which returns ``lambda w: None`` when that flag is
  False, so construction leaves the freshly allocated memory untouched.
* ``GPTBridge._convert_post_process`` only loads ``output_layer.weight`` when the source key is
  present; a causal_lm checkpoint has no ``score.weight``, so the load is skipped.

Measured consequence: the (1, hidden) head held ~1e38 / non-finite garbage, the critic's per-token
values were NaN, and GAE's ``delta = r + gamma*V(s') - V(s)`` poisoned advantages, returns, value_loss
and the policy loss -- a whole PPO run trained on NaN with ``TRAIN_EXIT=0``.

This drives the REAL bridge (build + ``load_weights``) on a tiny checkpoint, so both mechanisms are
exercised together; a CPU/AST guard cannot see either.  ``@pytest.mark.slow`` + ``accel(1)``.
"""
import pytest

pytestmark = [pytest.mark.slow, pytest.mark.accel(1)]


@pytest.fixture(scope='module')
def tiny_model_dir(tmp_path_factory):
    from tests.v5.tiny import TinyModel
    return TinyModel.build(tmp_path_factory.mktemp('seq_cls_head') / 'model')


@pytest.fixture(scope='module')
def single_rank_parallel_state():
    """get_mcore_model reads mpu for pre/post_process, so a real (world-1) group is required."""
    import torch.distributed as dist
    from megatron.core import parallel_state

    created = False
    if not dist.is_initialized():
        import os
        import socket
        os.environ.setdefault('MASTER_ADDR', '127.0.0.1')
        # A fixed port collides with other megatron tests in the same pytest session (the
        # attn-backend wiring subprocess binds 29591 -> DistNetworkError EADDRINUSE). Bind a free
        # port instead, and tear the group down below so the next test/subprocess can bind its own.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(('127.0.0.1', 0))
            os.environ['MASTER_PORT'] = str(sock.getsockname()[1])
        dist.init_process_group('nccl', rank=0, world_size=1)
        created = True
    mp_created = False
    if not parallel_state.model_parallel_is_initialized():
        parallel_state.initialize_model_parallel(1, 1)
        mp_created = True
    yield
    if mp_created:
        parallel_state.destroy_model_parallel()
    if created and dist.is_initialized():
        dist.destroy_process_group()


def _load_seq_cls_head(model_dir, *, num_labels):
    """Build a megatron seq_cls model over a causal_lm checkpoint and return its head weight.

    Mirrors twinkle's ``MegatronBridgeBackend.build_config``: ``hf_to_mcore_config`` on the tiny
    checkpoint's config, then the seq_cls overrides.  ``untie_embeddings_and_output_weights=True`` is
    what keeps the head separate from the (vocabulary-sized) embedding -- the branch PPO's critic takes.
    """
    import torch
    from transformers import AutoConfig

    from mcore_bridge import ModelConfig, get_mcore_model, hf_to_mcore_config

    hf_config = AutoConfig.from_pretrained(model_dir)
    kwargs = hf_to_mcore_config(hf_config)
    kwargs.update(task_type='seq_cls', num_labels=num_labels, untie_embeddings_and_output_weights=True)
    kwargs.pop('use_cpu_initialization', None)
    config = ModelConfig(
        use_cpu_initialization=True, params_dtype=torch.bfloat16, bf16=True,
        calculate_per_token_loss=True, **kwargs)

    models = get_mcore_model(config)
    config.bridge.load_weights(models, model_dir)
    return models[0].output_layer.weight


def test_seq_cls_head_is_finite_when_the_checkpoint_has_no_score_weight(
        tiny_model_dir, single_rank_parallel_state):
    """The head is random-initialised, not left as allocated memory.

    Kills: the ``elif task_type == 'seq_cls'`` init branch in ``GPTBridge._convert_post_process``.
    Reverse: delete that branch -> the head keeps whatever ``perform_initialization=False`` left
    behind, and this fails on non-finite / absurd magnitude.
    """
    import torch

    weight = _load_seq_cls_head(tiny_model_dir, num_labels=1)
    assert weight.shape[0] == 1, f'value head must be num_labels wide, got {tuple(weight.shape)}'
    finite = torch.isfinite(weight)
    assert bool(finite.all()), (f'seq_cls head has {int((~finite).sum())}/{weight.numel()} non-finite '
                               'entries: the checkpoint has no score.weight and construction skipped '
                               'init (perform_initialization=False)')
    # A correctly initialised head draws from normal_(0, init_method_std=0.02). Uninitialised memory
    # measured ~1e38 even when every entry happened to be finite, so finiteness alone is not the bar.
    absmax = float(weight.detach().abs().max())
    assert absmax < 1.0, f'seq_cls head absmax={absmax:.6g} is not an init_method_std=0.02 draw'


def test_seq_cls_head_init_covers_every_label_row(tiny_model_dir, single_rank_parallel_state):
    """num_labels > 1 (reward model / multi-head critic) gets the same treatment on every row.

    A per-row bug (e.g. initialising only row 0) would leave a NaN lane that a single-label test
    cannot see. Kills: any init that does not cover the whole head tensor.
    """
    import torch

    weight = _load_seq_cls_head(tiny_model_dir, num_labels=4)
    assert weight.shape[0] == 4, f'expected 4 label rows, got {tuple(weight.shape)}'
    for row in range(weight.shape[0]):
        lane = weight[row]
        assert bool(torch.isfinite(lane).all()), f'label row {row} is non-finite'
        assert float(lane.detach().abs().max()) < 1.0, f'label row {row} was not initialised'