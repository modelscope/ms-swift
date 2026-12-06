# Copyright (c) ModelScope Contributors. All rights reserved.
import json

import pytest
import torch

from tests.v5.tiny_loader import build_tiny_multimodal

pytestmark = [pytest.mark.slow, pytest.mark.accel(1)]

#: causal_lm CE over the ~151k Qwen vocab settles near ln(vocab) ~= 11.9 for a random-init tiny model;
#: 20.0 sits above a correctly mean-reduced run yet far below a sum-reduced or diverged one.
_CAUSAL_LM_MAX_LOSS = 20.0

VL_MODEL_TYPE = 'qwen2_5_vl'
VL_TEMPLATE = 'qwen2_5_vl'

#: Audio rides Qwen2.5-Omni: the only audio-capable Qwen family loadable in this env, whose thinker
#: keeps the .visual/.audio_tower/get_audio_features layout the shared template's _post_encode reads.
OMNI_MODEL_TYPE = 'qwen2_5_omni'
OMNI_TEMPLATE = 'qwen2_5_omni'
OMNI_SAMPLING_RATE = 16000

#: Qwen-audio collate contract: input_features [N, freq, time] + feature_attention_mask [N, time] must
#: survive the collate un-squeezed/un-reshaped (distinct from gemma4's channels-last input_features_mask).


@pytest.fixture(scope='module')
def vl_model(tmp_path_factory):
    """One tiny VL checkpoint for the whole module -- the snapshot download and random init are shared."""
    dest = tmp_path_factory.mktemp('vl') / 'model'
    return build_tiny_multimodal(str(dest), model_type=VL_MODEL_TYPE, model_id='Qwen/Qwen2.5-VL-3B-Instruct')


@pytest.fixture(scope='module')
def omni_model(tmp_path_factory):
    """One tiny Qwen2.5-Omni checkpoint for the whole module (thinker + talker, random weights)."""
    dest = tmp_path_factory.mktemp('omni') / 'model'
    return build_tiny_multimodal(str(dest), model_type=OMNI_MODEL_TYPE, model_id='Qwen/Qwen2.5-Omni-3B')


def _write_image(path, size=56):
    """A tiny random RGB image on disk, big enough for one vision patch grid."""
    import numpy as np
    from PIL import Image
    Image.fromarray((np.random.rand(size, size, 3) * 255).astype('uint8')).save(path)
    return str(path)


def _write_vl_sft_data(path, image_paths):
    """A jsonl SFT dataset: each row pairs an ``<image>`` user turn with an assistant response; the
    ``images`` list runs parallel to the ``<image>`` placeholders in the conversation."""
    rows = [{
        'messages': [
            {
                'role': 'user',
                'content': '<image>这张图里有什么？'
            },
            {
                'role': 'assistant',
                'content': '这是一张随机生成的彩色图片。'
            },
        ],
        'images': [img],
    } for img in image_paths]
    with open(path, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    return str(path)


def test_run_sft_vl_image_text_end_to_end(tmp_path, vl_model, assert_trained):
    """Image-text causal_lm SFT: the encoded ``pixel_values`` reach the forward and a checkpoint trains.

    A text-only path would raise on the image placeholder tokens, so a finite normalized loss is
    itself proof the vision tensors were consumed.
    """
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')
    from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, ModelConfig, TemplateConfig,
                                  TrainConfig)
    from swift.dev.recipe.sft.run_sft import run_sft

    imgs = [_write_image(tmp_path / f'img{i}.png') for i in range(4)]
    data = _write_vl_sft_data(tmp_path / 'vl_sft.jsonl', imgs)
    out_dir = str(tmp_path / 'out_vl_sft')

    history = run_sft(
        ModelConfig(model=vl_model, model_type=VL_MODEL_TYPE, task_type='causal_lm', torch_dtype='bfloat16'),
        TemplateConfig(template=VL_TEMPLATE, max_length=512),
        DatasetConfig(dataset=[data], dataset_shuffle=False),
        TrainConfig(learning_rate=1e-5, per_device_train_batch_size=2, gradient_accumulation_steps=1, max_steps=3),
        DistributedConfig(mode='local'),
        CheckpointConfig(),
        output_dir=out_dir,
    )
    assert_trained(history, out_dir, 'causal_lm', max_loss=_CAUSAL_LM_MAX_LOSS)


def _write_vl_embedding_data(path, anchor_images, negative_images):
    """A jsonl multimodal-embedding dataset: an ``<image>`` anchor plus ``<image>`` positive/negative.

    Each conversation has its own parallel media column (images / positive_images / negative_images);
    the candidate media columns are list-of-list (outer = conversations, inner = ``<image>`` tags).
    The positive reuses the anchor image (a genuine InfoNCE match); the negative is a different one.
    """
    rows = [{
        'messages': [{
            'role': 'user',
            'content': '<image>这张图的表示是什么？'
        }],
        'images': [anchor],
        'positive_messages': [[{
            'role': 'user',
            'content': '<image>同一张图。'
        }]],
        'positive_images': [[anchor]],
        'negative_messages': [[{
            'role': 'user',
            'content': '<image>另一张不同的图。'
        }]],
        'negative_images': [[negative]],
    } for anchor, negative in zip(anchor_images, negative_images)]
    with open(path, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    return str(path)


def test_run_embedding_multimodal_end_to_end(tmp_path, vl_model, assert_trained):
    """Image-text embedding (InfoNCE): the anchor / positive / negative ``pixel_values`` all reach the
    forward and a checkpoint trains.

    Guards two seams: the preprocessor must carry the positive/negative media columns through to the
    template, and the embedding collate must interleave their vision tensors alongside the input_ids.
    A text-only path would raise on un-filled ``<image>`` tokens, so a finite InfoNCE loss proves all
    three candidates' vision tensors were consumed.
    """
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')
    from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, ModelConfig, TemplateConfig,
                                  TrainConfig)
    from swift.dev.recipe.sft.run_sft import run_embedding

    # 4 anchors, each contrasted against a distinct negative image (the positive reuses the anchor image).
    anchors = [_write_image(tmp_path / f'emb_anchor{i}.png') for i in range(4)]
    negatives = [_write_image(tmp_path / f'emb_neg{i}.png') for i in range(4)]
    data = _write_vl_embedding_data(tmp_path / 'vl_embedding.jsonl', anchors, negatives)
    out_dir = str(tmp_path / 'out_vl_embedding')

    history = run_embedding(
        ModelConfig(model=vl_model, model_type=VL_MODEL_TYPE, task_type='embedding', torch_dtype='bfloat16'),
        TemplateConfig(template=VL_TEMPLATE, max_length=512),
        DatasetConfig(dataset=[data], dataset_shuffle=False),
        TrainConfig(
            learning_rate=1e-5,
            loss='infonce',
            per_device_train_batch_size=2,
            gradient_accumulation_steps=1,
            max_steps=3),
        DistributedConfig(mode='local'),
        CheckpointConfig(),
        output_dir=out_dir,
    )
    assert_trained(history, out_dir, 'embedding', max_loss=20.0)


def _write_audio(path, seconds=1.0, sampling_rate=OMNI_SAMPLING_RATE):
    """A tiny mono wav on disk: enough samples for the audio tower's feature extractor to emit patches."""
    import numpy as np
    import soundfile as sf
    samples = (np.random.rand(int(seconds * sampling_rate)) * 2 - 1).astype('float32') * 0.01
    sf.write(str(path), samples, sampling_rate)
    return str(path)


def _write_audio_sft_data(path, audio_paths):
    """A jsonl SFT dataset: each row pairs an ``<audio>`` user turn with an assistant transcript; the
    Omni template expands the tag and loads the parallel ``audios`` entry into ``input_features``."""
    rows = [{
        'messages': [
            {
                'role': 'user',
                'content': '<audio>这段音频说了什么？'
            },
            {
                'role': 'assistant',
                'content': '这是一段随机生成的音频。'
            },
        ],
        'audios': [aud],
    } for aud in audio_paths]
    with open(path, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    return str(path)


def test_run_sft_omni_audio_end_to_end(tmp_path, omni_model, assert_trained):
    """Audio causal_lm SFT: the encoded ``input_features`` reach the thinker's audio tower and train.

    Guards the Qwen-audio collate contract (see the module-level note): [N, freq, time] features must
    survive the collate un-squeezed/un-reshaped. batch_size=2 on purpose -- a size-1 batch skips
    twinkle's ``_collate_macro_batch`` entirely and would not exercise the concat path.
    """
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')
    from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, ModelConfig, TemplateConfig,
                                  TrainConfig)
    from swift.dev.recipe.sft.run_sft import run_sft

    auds = [_write_audio(tmp_path / f'aud{i}.wav') for i in range(4)]
    data = _write_audio_sft_data(tmp_path / 'audio_sft.jsonl', auds)
    out_dir = str(tmp_path / 'out_omni_audio')

    history = run_sft(
        ModelConfig(model=omni_model, model_type=OMNI_MODEL_TYPE, task_type='causal_lm', torch_dtype='bfloat16'),
        TemplateConfig(template=OMNI_TEMPLATE, max_length=512),
        DatasetConfig(dataset=[data], dataset_shuffle=False),
        TrainConfig(learning_rate=1e-5, per_device_train_batch_size=2, gradient_accumulation_steps=1, max_steps=3),
        DistributedConfig(mode='local'),
        CheckpointConfig(),
        output_dir=out_dir,
    )
    assert_trained(history, out_dir, 'causal_lm', max_loss=_CAUSAL_LM_MAX_LOSS)
