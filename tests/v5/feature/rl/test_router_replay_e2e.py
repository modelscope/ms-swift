# Copyright (c) ModelScope Contributors. All rights reserved.
"""MoE routing-replay e2e: R2 records the training model's own routing; R3 replays the sampler's
exported routing (needs ``enable_return_routed_experts``). Both feed the same replay path."""
import pytest
from twinkle.data_format import last_assistant_text

from tests.v5.feature.rl.conftest import rl_configs, run_rl


@pytest.mark.slow
@pytest.mark.accel(1)
def test_r2_record_transformers_moe_grpo(tiny_qwen3_moe, rl_data, tmp_path, assert_rl_trained):
    """R2 RECORDs the training model's own MoE routing and REPLAYs it, on the transformers backend.

    The RECORD forward must return ``routed_experts`` or the loop raises, so a green run proves the
    RECORD->REPLAY path executed; ``assert_rl_trained`` reads a non-zero ``lora_B`` back from disk.
    ``max_steps=4`` over ``num_generations=2`` spans two windows and two groups, so a single
    zero-variance group cannot leave ``lora_B`` untouched.
    """
    configs = rl_configs(
        rl_type='grpo',
        model=tiny_qwen3_moe,
        model_type='qwen3_moe',
        template='qwen3',
        dataset=rl_data.prompt_only(n=6),
        out_dir=str(tmp_path / 'out_r2_transformers'),
        nproc=1,
        max_steps=4,
        # Attention-only LoRA, not 'all-linear': stock peft mis-resolves the shorthand on MoE, and the
        # fork wraps the packed experts, breaking R2 RECORD's top_k read -- keep the router native.
        tuner_over={'target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj']},
        reward_over={'orm': [_varied_content_reward]},
        rlhf_over={
            'num_generations': 2,
            'router_replay_mode': 'R2'
        },
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        },
    )
    history = run_rl(configs)
    assert_rl_trained(history, configs, 'grpo[r2-transformers]', max_loss=20.0)


@pytest.mark.slow
@pytest.mark.accel(2)
def test_r2_record_megatron_moe_grpo(tiny_qwen3_moe, rl_data, tmp_path, assert_rl_trained):
    """The SAME R2 RECORD->REPLAY contract on the megatron backend (routing replay is backend-agnostic).

    RECORD rides ``forward_backward(forward_only=True)`` with mcore's ``moe_enable_routing_replay``;
    replay is driven per microbatch. Megatron needs ``world_size>=2`` (nproc=2,
    per_device_train_batch_size=2); fp32 keeps the multi-microbatch loss reporting comparable.
    """
    configs = rl_configs(
        rl_type='grpo',
        model=tiny_qwen3_moe,
        model_type='qwen3_moe',
        template='qwen3',
        dataset=rl_data.prompt_only(n=6),
        out_dir=str(tmp_path / 'out_r2_megatron'),
        backend='megatron',
        nproc=2,
        max_steps=4,
        model_over={'torch_dtype': 'float32'},
        # optim left UNNAMED: naming it (even at the default) is an explicit opt-in that the megatron
        # _HF_ONLY backend guard rejects.
        train_over={'per_device_train_batch_size': 2},
        # Request colocate explicitly: the fixture default 'disaggregated' needs a dedicated sampler
        # rank (3 GPUs), infeasible on the 2 cards this accel(2) test is gated for.
        rollout_over={'sampler_mode': 'colocate'},
        reward_over={'orm': [_varied_content_reward]},
        rlhf_over={
            'num_generations': 2,
            'router_replay_mode': 'R2'
        },
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        },
    )
    history = run_rl(configs)
    assert_rl_trained(history, configs, 'grpo[r2-megatron]', max_loss=20.0)


@pytest.mark.slow
@pytest.mark.accel(1)
def test_r3_requires_exporting_sampler(tiny_qwen3_moe, rl_data, tmp_path):
    """R3 with a sampler that exports no routing fails loudly instead of silently recomputing.

    ``enable_return_routed_experts`` is off by default, so samples carry no ``routed_experts`` and
    ``_prepare_routing_replay`` must raise (pointing at R2) after a real rollout produced samples.
    """
    configs = rl_configs(
        rl_type='grpo',
        model=tiny_qwen3_moe,
        model_type='qwen3_moe',
        template='qwen3',
        dataset=rl_data.prompt_only(n=4),
        out_dir=str(tmp_path / 'out_r3_no_export'),
        nproc=1,
        max_steps=2,
        # Attention-only LoRA: keeps the packed experts unwrapped so the run reaches the R3
        # 'did not export' guard instead of the expert-LoRA x router-replay top_k error.
        tuner_over={'target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj']},
        reward_over={'orm': [_varied_content_reward]},
        rlhf_over={
            'num_generations': 2,
            'router_replay_mode': 'R3'
        },
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        },
    )
    with pytest.raises(RuntimeError, match='did not export'):
        run_rl(configs)


@pytest.mark.slow
@pytest.mark.accel(1)
def test_r2_requires_moe_policy(tiny_qwen2_5, rl_data, tmp_path):
    """R2 on a DENSE policy fails loudly -- there is no expert routing to RECORD.

    The RECORD forward returns no ``routed_experts`` and ``_record_routing`` must raise; this is the
    runtime MoE-only guard validate deliberately defers to the loop (no model to inspect at validate).
    """
    configs = rl_configs(
        rl_type='grpo',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.prompt_only(n=4),
        out_dir=str(tmp_path / 'out_r2_dense'),
        nproc=1,
        max_steps=2,
        reward_over={'orm': [_varied_content_reward]},
        rlhf_over={
            'num_generations': 2,
            'router_replay_mode': 'R2'
        },
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        },
    )
    with pytest.raises(RuntimeError, match='RECORD|dense policy|expert routing'):
        run_rl(configs)


@pytest.mark.slow
@pytest.mark.accel(1)
def test_r3_replays_sampler_routing(tiny_qwen3_moe, rl_data, tmp_path, assert_rl_trained):
    """R3 REPLAYS the sampler's exported routing end to end -- the positive counterpart of the refusal test.

    Identical to the R2 transformers run except ``enable_return_routed_experts`` is on:
    ``build_engine_args`` spreads ``vllm_engine_kwargs`` into the engine args, vLLM captures each
    FusedMoE layer's routing, and ``rollout._seq_routed_experts`` lifts it into
    ``encoded['routed_experts']`` with ``replay_mask = completion_mask``. ``_prepare_routing_replay``
    raises if any sample lacks routing, so a run that trains ``lora_B`` proves the export survived
    the whole lift and was replayed by the training forward.
    """
    configs = rl_configs(
        rl_type='grpo',
        model=tiny_qwen3_moe,
        model_type='qwen3_moe',
        template='qwen3',
        dataset=rl_data.prompt_only(n=6),
        out_dir=str(tmp_path / 'out_r3_transformers'),
        nproc=1,
        max_steps=4,
        # Attention-only LoRA: keeps the packed experts unwrapped so the R3 replay drives the native
        # router with no expert-param-LoRA x router-replay top_k interaction.
        tuner_over={'target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj']},
        # The one knob separating this from the refusal test: ask vLLM to export each MoE layer's routing.
        rollout_over={'vllm_engine_kwargs': {
            'enable_return_routed_experts': True
        }},
        reward_over={'orm': [_varied_content_reward]},
        rlhf_over={
            'num_generations': 2,
            'router_replay_mode': 'R3'
        },
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        },
    )
    history = run_rl(configs)
    assert_rl_trained(history, configs, 'grpo[r3-transformers]', max_loss=20.0)


def _varied_content_reward(trajectories, **kwargs):
    """Deterministic content-keyed ORM reward (char-sum mod 11, scaled to [0,1)).

    A constant reward across a prompt's group gives advantage std=0 and ``lora_B`` never moves, so
    the reward must vary with content for the run to really train.
    """
    return [float(sum(ord(ch) for ch in last_assistant_text(completion)) % 11) / 11.0 for completion in trajectories]
