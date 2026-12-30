# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
from twinkle.data_format import last_assistant_text

from tests.v5.feature.rl.conftest import rl_configs, run_rl


def _image_bearing_paths(value):
    """Normalise a row's ``images`` entry to its path strings.

    Accept a bare string, an HF-datasets ``{'bytes': None, 'path': ...}`` dict, or a list of either.
    """
    if value is None:
        return []
    if isinstance(value, (str, dict)):
        value = [value]
    return [(im.get('path') if isinstance(im, dict) else im) for im in value]


def _vl_content_reward(trajectories, **kwargs):
    """Content-varied ORM reward that also asserts every scored sample carried its image.

    The reward must vary across a prompt's completions: a constant reward gives advantage std=0 and
    ``lora_B`` never moves. A rule reward is invoked ``scorer(rows)`` where each row IS a trajectory
    dict (``sample.extra`` spread into it), so ``images`` is read per-trajectory, not off a column.
    """
    for trajectory in trajectories:
        sample_images = trajectory.get('images')
        assert _image_bearing_paths(sample_images), (
            f'VL rollout dropped the image: a scored sample carried no media reference '
            f'(keys={sorted(trajectory)}, images={sample_images!r})')
    return [float(sum(ord(ch) for ch in last_assistant_text(t)) % 11) / 11.0 for t in trajectories]


def _audio_bearing_paths(value):
    """Normalise a row's ``audios`` entry to its path strings (same shapes as ``images``)."""
    if value is None:
        return []
    if isinstance(value, (str, dict)):
        value = [value]
    return [(audio.get('path') if isinstance(audio, dict) else audio) for audio in value]


def _audio_content_reward(trajectories, **kwargs):
    """Content-varied ORM reward that also asserts every scored sample carried its audio.

    The mirror of ``_vl_content_reward`` for the Omni audio dimension: a rollout that dropped the
    audio (e.g. left only the placeholder) fails here before any loss is taken.
    """
    for trajectory in trajectories:
        sample_audios = trajectory.get('audios')
        assert _audio_bearing_paths(sample_audios), (
            f'Omni audio rollout dropped the audio: a scored sample carried no media reference '
            f'(keys={sorted(trajectory)}, audios={sample_audios!r})')
    return [float(sum(ord(ch) for ch in last_assistant_text(t)) % 11) / 11.0 for t in trajectories]


def _varied_content_reward(trajectories, **kwargs):
    """The pure-text control's reward: content-varied, and asserts NO media column rode the text rollout.

    The contrast to the VL reward's image assertion: media is threaded exactly when the row has it.
    """
    for trajectory in trajectories:
        assert not trajectory.get('images'), (
            f'pure-text control unexpectedly carried a media column: images={trajectory.get("images")!r}')
    return [float(sum(ord(ch) for ch in last_assistant_text(t)) % 11) / 11.0 for t in trajectories]


@pytest.mark.slow
@pytest.mark.accel(1)
def test_vl_grpo_rollout_consumes_image(tiny_vl, rl_data, tmp_path, assert_rl_trained):
    """VL GRPO end to end: a real vLLM rollout conditioned on the image feeds a real policy-gradient step.

    The VL forward raises on a token/patch mismatch, so a run that trains ``lora_B`` proves the image
    reached the forward; ``_vl_content_reward`` independently proves it reached scoring. Requires the
    GRPO fingerprint (``train/approx_kl`` / ``train/clip_ratio``); colocate is strictly on-policy.
    """
    out_dir = str(tmp_path / 'out_vl_grpo')
    configs = rl_configs(
        rl_type='grpo',
        model=tiny_vl,
        model_type='qwen2_5_vl',
        template='qwen2_5_vl',
        dataset=rl_data.multimodal(n_images=2),
        out_dir=out_dir,
        max_steps=2,
        rlhf_over={'num_generations': 4},
        reward_over={'orm': [_vl_content_reward]},
        # temperature>0 so a prompt's group completions differ (greedy -> identical -> advantage std=0 -> no
        # gradient); a short completion budget keeps the VL rollout cheap on one card.
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        },
    )
    history = run_rl(configs)
    assert_rl_trained(history, configs, 'grpo', max_loss=20.0, require_keys=('train/approx_kl', 'train/clip_ratio'))


@pytest.mark.slow
@pytest.mark.accel(1)
def test_vl_rft_rollout_consumes_image(tiny_vl, rl_data, tmp_path, assert_rl_trained):
    """VL RFT end to end: roll out on the image, keep best-of-n, SFT the kept completions.

    RFT reuses GRPO's rollout + reward machinery with a plain SFT loss on the kept completions, so a
    green run proves the vision tensors are lifted on the RFT path too. ``best_of_n`` keeps exactly one
    completion per prompt, so the run always takes real steps even with all-zero accuracy scores.
    """
    out_dir = str(tmp_path / 'out_vl_rft')
    configs = rl_configs(
        rl_type='rft',
        model=tiny_vl,
        model_type='qwen2_5_vl',
        template='qwen2_5_vl',
        dataset=rl_data.multimodal(n_images=2),
        out_dir=out_dir,
        max_steps=2,
        rlhf_over={
            'rft_num_samples': 2,
            'rft_select': 'best_of_n',
            'rft_iterations': 1
        },
        reward_over={'orm': [_vl_content_reward]},
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        },
    )
    history = run_rl(configs)
    assert_rl_trained(history, configs, 'rft', max_loss=20.0)


@pytest.mark.slow
@pytest.mark.accel(1)
def test_omni_audio_grpo_rollout_consumes_audio(tiny_omni, rl_data, tmp_path, assert_rl_trained):
    """Omni audio GRPO end to end: a real vLLM rollout conditioned on the wav feeds a policy step.

    The Omni thinker forward raises on a token/feature mismatch, so a run that trains ``lora_B``
    proves ``input_features`` reached the audio tower; ``_audio_content_reward`` independently
    proves the ``audios`` column rode the rollout trajectory through to scoring.
    """
    out_dir = str(tmp_path / 'out_omni_audio_grpo')
    configs = rl_configs(
        rl_type='grpo',
        model=tiny_omni,
        model_type='qwen2_5_omni',
        template='qwen2_5_omni',
        dataset=rl_data.audio(n_audios=2),
        out_dir=out_dir,
        max_steps=2,
        rlhf_over={'num_generations': 4},
        reward_over={'orm': [_audio_content_reward]},
        # vLLM's default flashinfer backend fails engine warmup in the Omni thinker forward
        # (trtllm_batch_context_with_kv_cache rejects variable_window_token_starts); pin FLASH_ATTN.
        rollout_over={'vllm_engine_kwargs': {
            'attention_backend': 'FLASH_ATTN'
        }},
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        },
    )
    history = run_rl(configs)
    assert_rl_trained(history, configs, 'grpo', max_loss=20.0, require_keys=('train/approx_kl', 'train/clip_ratio'))


@pytest.mark.slow
@pytest.mark.accel(1)
def test_text_grpo_control_no_media(tiny_qwen2_5, rl_data, tmp_path, assert_rl_trained):
    """Pure-text control: the SAME GRPO recipe with no media column trains a text policy.

    ``_varied_content_reward`` asserts no ``images`` key rode the rollout -- the mirror of the VL
    reward's assertion -- proving media is threaded exactly when the row has it and the multimodal
    wiring is additive. Requires the GRPO policy-gradient fingerprint.
    """
    out_dir = str(tmp_path / 'out_text_control')
    configs = rl_configs(
        rl_type='grpo',
        model=tiny_qwen2_5,
        model_type='qwen2',
        template='qwen2_5',
        dataset=rl_data.prompt_only(n=4),
        out_dir=out_dir,
        max_steps=2,
        rlhf_over={'num_generations': 4},
        reward_over={'orm': [_varied_content_reward]},
        generation_over={
            'temperature': 1.0,
            'top_p': 1.0,
            'max_new_tokens': 16
        },
    )
    history = run_rl(configs)
    assert_rl_trained(history, configs, 'grpo', max_loss=20.0, require_keys=('train/approx_kl', 'train/clip_ratio'))
