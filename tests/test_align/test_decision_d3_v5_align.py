# Copyright (c) ModelScope Contributors. All rights reserved.
"""D3 v5 CPU and release integration tests.

Set SWIFT_TEST_D3=1 and D3_MODEL_DIR to enable tests that use the release directory.
"""
import json
import os
import pytest
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from swift.dev.model.decision_head import D3_NUM_CODES


def _d3_config():
    return {
        'format_version': 1,
        'format_id': 'd3-code-readout-v1',
        'prompt': 'd3',
        'attention_mode': 'noncausal_full_attention',
        'pooling': 'last',
        'readout_dtype': 'float32',
        'codes': [f'C{i:03d}' for i in range(D3_NUM_CODES)],
        'token_ids': list(range(D3_NUM_CODES)),
        'temperature': 1.0,
        'max_length': None,
    }


def tiny_rows():
    return [
        {
            'messages': [{
                'role': 'user',
                'content': 'A short example.'
            }],
            'questions': ['Choose the best matching option.'],
            'kinds': ['choice'],
            'options': [['b', 'a: ']],
            'target_probs': [[.2, .8]]
        },
        {
            'messages': [{
                'role': 'user',
                'content': 'A short example.'
            }],
            'questions': ['Is this a substantially longer second question?'],
            'kinds': ['noul'],
            'options': [['No / false', 'Yes / true']],
            'target_probs': [[1., 0.]]
        },
        {
            'messages': [{
                'role': 'user',
                'content': 'A short example.'
            }],
            'questions': ['Choose the best matching option.'],
            'kinds': ['score'],
            'options': [['low', 'medium', 'high']],
            'target_probs': [[0., 0., 1.]]
        },
    ]


# ---- registry and the transformers version gate ------------------------------------------------


@pytest.mark.parametrize('installed,allowed', [
    ('5.13.0', False),
    ('5.13.1', True),
    ('5.14.0', True),
    ('5.17.0', True),
    ('5.18.0', True),
    ('6.0.0', True),
])
def test_transformers_version_guard(monkeypatch, installed, allowed):
    from packaging.requirements import Requirement
    from transformers.utils import versions

    from swift.dev.model.loader import MODEL_MAPPING, get_model_loader
    from swift.dev.model.loader.decision import D3Loader

    assert get_model_loader('d3') is D3Loader
    assert MODEL_MAPPING['d3'] is D3Loader
    requirement = Requirement(D3Loader.requires[0])
    assert requirement.name == 'transformers'
    assert (installed in requirement.specifier) == allowed
    assert D3Loader.models == [('vllm-sr/d3-flash', 'vllm-sr/d3-flash')]
    assert D3Loader.template == 'd3'

    original_version = versions.importlib.metadata.version

    def package_version(name):
        return installed if name == 'transformers' else original_version(name)

    monkeypatch.setattr(versions.importlib.metadata, 'version', package_version)
    loader = object.__new__(D3Loader)
    # Stop at task validation: exercise the actual dependency gate without opening a model directory.
    monkeypatch.setattr(
        loader,
        '_model_info',
        SimpleNamespace(task_type='causal_lm', quant_method=None, rope_scaling=None),
        raising=False)
    error = ValueError if allowed else ImportError
    match = 'task_type=decision' if allowed else 'transformers>=5.13.1'
    with pytest.raises(error, match=match):
        loader.build_config('unused')


# ---- the custom forward contract ---------------------------------------------------------------


def test_d3_forward_contract_rejections():
    from swift.dev.model.loader.decision import D3Loader

    stub = SimpleNamespace(model=SimpleNamespace(language_model=None))
    with pytest.raises(ValueError, match='decision_meta'):
        D3Loader._d3_forward(stub, head=None)
    with pytest.raises(ValueError, match='named text inputs'):
        D3Loader._d3_forward(stub, 'positional', head=None, decision_meta={})
    with pytest.raises(ValueError, match='text only'):
        D3Loader._d3_forward(stub, head=None, decision_meta={}, pixel_values='x')
    with pytest.raises(ValueError, match='KV cache'):
        D3Loader._d3_forward(stub, head=None, decision_meta={}, past_key_values='cache')
    with pytest.raises(ValueError, match='KV cache'):
        D3Loader._d3_forward(stub, head=None, decision_meta={}, use_cache=True)
    with pytest.raises(ValueError, match='return_dict=False'):
        D3Loader._d3_forward(stub, head=None, decision_meta={}, return_dict=False)


# ---- the readout head: FP32 projection, calibration math, checkpoint roundtrip -----------------


def test_head_autocast_and_calibration(tmp_path):
    import torch

    from swift.dev.model.decision_head import D3ReadoutHead

    head = D3ReadoutHead(8, _d3_config())
    head.head_temperature.fill_(1.5)
    head.temperatures.copy_(head.temperatures.new_tensor([.8, 1.2, 1.4]))
    hidden = torch.randn(2, 6, 8, requires_grad=True)
    meta = dict(left_padding=True, seq_lens=[4, 6], record_index=[0, 1], counts=[1, 1], n_options=[2, 3], kinds=[0, 2])
    expected = hidden[:, -1].float() @ head.readout.weight.T
    with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
        output = head(hidden, None, meta)
    assert output.logits.dtype == torch.float32
    torch.testing.assert_close(output.logits[0, :2], expected[0, :2] / 1.5 / .8, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(output.logits[1, :3], expected[1, :3] / 1.5 / 1.4, rtol=1e-5, atol=1e-6)
    output.logits[output.option_mask].sum().backward()
    assert hidden.grad[:, -1].abs().sum() > 0
    assert hidden.grad[:, :-1].count_nonzero() == 0
    assert head.readout.weight.grad.abs().sum() > 0
    head.save_pretrained(str(tmp_path))
    restored = D3ReadoutHead(8, _d3_config())
    assert restored.load_pretrained(str(tmp_path))
    assert head.extra_state_for_save() == restored.extra_state_for_save()
    torch.testing.assert_close(head.readout.weight, restored.readout.weight, rtol=0, atol=0)


def test_head_meta_contract_rejections():
    import torch

    from swift.dev.model.decision_head import D3ReadoutHead

    head = D3ReadoutHead(8, _d3_config())
    ok = dict(left_padding=True, seq_lens=[4], record_index=[0], counts=[1], n_options=[2], kinds=[0])
    head(torch.randn(1, 6, 8), None, ok)
    with pytest.raises(ValueError, match='left padding'):
        head(torch.randn(1, 6, 8), None, {**ok, 'left_padding': False})
    with pytest.raises(ValueError, match='one question per sequence'):
        head(torch.randn(2, 6, 8), None, ok)
    with pytest.raises(ValueError, match='invalid sequence length or option count'):
        head(torch.randn(1, 6, 8), None, {**ok, 'n_options': [300]})
    with pytest.raises(ValueError, match='invalid sequence length or option count'):
        head(torch.randn(1, 6, 8), None, {**ok, 'seq_lens': [0]})
    with pytest.raises(ValueError, match='remain FP32'):
        head.readout.to(torch.bfloat16)
        head(torch.randn(1, 6, 8), None, ok)
    head.readout.to(torch.float32)


@pytest.mark.parametrize('key,value', [
    ('format_version', 2),
    ('format_id', 'unknown'),
    ('attention_mode', 'causal'),
    ('pooling', 'mean'),
    ('temperature', 0),
    ('temperature', float('nan')),
    ('codes', ['A'] * D3_NUM_CODES),
    ('token_ids', [0] * D3_NUM_CODES),
    ('readout_dtype', 'bfloat16'),
])
def test_reject_d3_config(key, value):
    from swift.dev.model.decision_head import validate_d3_config

    config = _d3_config()
    config[key] = value
    with pytest.raises(ValueError):
        validate_d3_config(config)


# ---- the preprocessor: native D3 requests and the standard decision contract -------------------


def test_d3_preprocessor_native_and_standard_rows():
    from swift.dev.dataset.preprocessor import D3Preprocessor

    preprocessor = D3Preprocessor()
    choice, noul = preprocessor.preprocess({
        'state': {
            '备注': '好'
        },
        'questions': {
            'status': {
                'type': 'choice',
                'criteria': {
                    '1': None,
                    '0': ''
                }
            },
            'missing': None,  # Missing object field padded by Arrow.
            'accepted': {
                'type': 'noul',
                'criteria': {
                    'true': '是'
                }
            },
        },
        'answers': {
            'status': '0',
            'accepted': False
        },
    })
    assert choice['messages'] == [{'role': 'user', 'content': '{"备注": "好"}'}]
    assert choice['options'] == [['1', '0: ']] and choice['target_probs'] == [[0., 1.]]
    assert noul['options'] == [['No / false', '是']] and noul['target_probs'] == [[1., 0.]]
    standard = tiny_rows()[0]
    assert preprocessor.preprocess(standard) == [standard]


def test_d3_noul_options_require_canonical_order():
    from swift.dev.dataset.preprocessor import D3Preprocessor

    preprocessor = D3Preprocessor()
    canonical = preprocessor.preprocess({
        'state': 'A state.',
        'questions': [{
            'kind': 'noul',
            'options': ['false', 'true'],
            'gold': 'true',
        }],
    })[0]
    assert canonical['options'] == [['false', 'true']]
    assert canonical['target_probs'] == [[0., 1.]]

    default = preprocessor.preprocess({
        'state': 'A state.',
        'questions': [{
            'kind': 'noul',
            'gold': 'false',
        }],
    })[0]
    assert default['options'] == [['No / false', 'Yes / true']]
    assert default['target_probs'] == [[1., 0.]]

    for options in (['true', 'false'], ['Yes', 'No'], [{'key': 'false', 'text': 'No'}, {'key': 'true', 'text': 'Yes'}]):
        with pytest.raises(ValueError, match='exactly'):
            preprocessor.preprocess({
                'state': 'A state.',
                'questions': [{
                    'kind': 'noul',
                    'options': options,
                    'gold': 'false',
                }],
            })


def test_d3_score_criteria_must_be_ordered_levels():
    from swift.dev.dataset.preprocessor import D3Preprocessor

    preprocessor = D3Preprocessor()
    row = preprocessor.preprocess({
        'state': 'A state.',
        'questions': [{
            'type': 'score',
            'criteria': ['bad', 'meh', 'good'],
            'gold': '2',
        }],
    })[0]
    assert row['kinds'] == ['score'] and row['options'] == [['bad', 'meh', 'good']]
    assert row['target_probs'] == [[0., 0., 1.]]


def test_d3_preprocessor_fans_out_questions():
    from swift.dev.dataset.preprocessor import D3Preprocessor

    preprocessor = D3Preprocessor()
    rows = preprocessor.preprocess({
        'state': 's',
        'questions': {
            'a': {
                'type': 'noul',
                'answer': 'false'
            },
            'b': {
                'type': 'choice',
                'criteria': {
                    'x': None,
                    'y': 'desc'
                },
                'answer': 'y'
            }
        },
    })
    assert len(rows) == 2 and rows[0]['kinds'] == ['noul'] and rows[1]['kinds'] == ['choice']
    assert rows[0]['target_probs'] == [[1., 0.]] and rows[1]['target_probs'] == [[0., 1.]]


# ---- the template: registry, capability contract, prompt rendering -----------------------------


def test_d3_template_registry_and_capability():
    from swift.dev.model.loader.base import LoaderModelInfo
    from swift.dev.template.constant import MLLMTemplateType
    from swift.dev.template.families.decision import D3Template
    from swift.dev.template.register import get_template_meta

    assert MLLMTemplateType.d3 == 'd3'
    meta = get_template_meta(LoaderModelInfo(model_type='d3', model_dir='', template='d3'), None, 'd3')
    assert meta.template_cls is D3Template
    assert D3Template.support_padding_free is False
    assert 'decision' in D3Template.supported_task_types


def test_d3_messages_rendering():
    from swift.dev.template.families.decision import D3_SYSTEM, d3_messages

    messages = d3_messages('State:\nvalues', 'Choose.', ['alpha', 'beta: extra'], ['00', '01'])
    assert messages[0]['content'] == D3_SYSTEM
    assert messages[1]['content'] == ('State:\nState:\nvalues\n\nQuestion:\nChoose.\n\nOptions:\n'
                                      '00: alpha\n01: beta: extra\n\nReply with only the code of the best option.')
    for options, codes in ((['a', 'b', 'c'], ['x', 'y']), ([], ['x', 'y'])):
        with pytest.raises(ValueError, match=f'1 to {D3_NUM_CODES}'):
            d3_messages('s', 'q', options, codes)


# ---- release (SWIFT_TEST_D3=1 + D3_MODEL_DIR) --------------------------------------------------


@pytest.fixture(scope='module')
def release():
    if os.environ.get('SWIFT_TEST_D3') != '1':
        pytest.skip('Set SWIFT_TEST_D3=1 to run D3 release tests.')
    path = Path(os.environ['D3_MODEL_DIR'])
    assert path.is_dir(), 'D3_MODEL_DIR must be an existing local release; tests never download weights.'
    return path


@pytest.fixture(scope='module')
def device(release):
    # Depending on `release` keeps the device consumers skip-gated behind SWIFT_TEST_D3: the
    # generation-wrapper test carries no release argument of its own. linear_attention needs the
    # CUDA causal_conv1d kernel, so the forward-parity tests cannot run on CPU; default to the
    # first visible GPU and honor an explicit D3_TEST_DEVICE override.
    import torch

    default = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    return os.environ.get('D3_TEST_DEVICE', default)


@contextmanager
def reference_attention_masks(encoder, device_type):
    """Materialize the reference's broadcast key mask for Ascend SDPA only."""
    if device_type != 'npu':
        yield
        return

    def expand_mask(module, args, kwargs):
        # PromptEncoder calls each decoder layer directly, bypassing the text-model hook.
        # Repeat the same key mask for every query; keep its polarity and values intact.
        mask = kwargs['attention_mask']
        kwargs['attention_mask'] = mask.expand(-1, -1, args[0].shape[1], -1).contiguous()
        return args, kwargs

    handles = []
    try:
        for layer, full_attention in encoder.stack:
            if full_attention:
                handles.append(layer.register_forward_pre_hook(expand_mask, with_kwargs=True))
        yield
    finally:
        for handle in handles:
            handle.remove()


@pytest.fixture(scope='module')
def tiny_dir(release, tmp_path_factory):
    import torch
    from safetensors.torch import save_file
    from transformers import Qwen3_5Config, Qwen3_5Model

    out = tmp_path_factory.mktemp('tiny_d3')
    for name in (
            'tokenizer.json',
            'tokenizer_config.json',
            'special_tokens_map.json',
            'chat_template.jinja',
            'vocab.json',
            'merges.txt',
            'added_tokens.json',
            'decision_config.json',
            # The real release ships a multimodal processor config; keep the fixture on the
            # same build_processor path (AutoProcessor wrapper, not a bare tokenizer).
            'preprocessor_config.json'):
        if (release / name).is_file():
            shutil.copyfile(release / name, out / name)
    base = json.loads((release / 'config.json').read_text())
    base.pop('auto_map', None)
    text = dict(
        base['text_config'],
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        mtp_num_hidden_layers=0,
        layer_types=['linear_attention', 'full_attention', 'linear_attention', 'full_attention'])
    text['rope_parameters'] = dict(text['rope_parameters'], mrope_section=[3, 3, 2])
    vision = dict(base['vision_config'], depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64)
    torch.manual_seed(17)
    model = Qwen3_5Model(Qwen3_5Config(**dict(base, text_config=text, vision_config=vision)))
    model.save_pretrained(str(out))
    save_file({'weight': torch.randn(D3_NUM_CODES, 64, dtype=torch.float32) * .05}, str(out / 'readout.safetensors'))
    return str(out)


def load_tiny(path):
    """Load through the v5 loader chains exactly as dev training does: the actor rides
    TransformersModel (twinkle hooks), the encoding side rides load_model_processor, the same
    weightless chain ``prepare_template`` uses to attach model_info/model_meta before
    build_template."""
    from swift.dev.builder.model import _resolve_model_loader, load_model_processor
    from swift.dev.config import ModelConfig
    from swift.dev.model import TransformersModel

    config = ModelConfig(model=path, model_type='d3', task_type='decision')
    loader = _resolve_model_loader(config)
    model = TransformersModel(model_id=path, model_loader=loader, mixed_precision='no')
    _, processor = load_model_processor(config)
    return model, processor


def move_batch(batch, device):
    import torch
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}


def test_generation_wrapper_preserves_release_weights(tiny_dir):
    import torch
    from transformers import Qwen3_5ForConditionalGeneration

    from swift.dev.model import TransformersModel
    from swift.dev.model.decision_head import D3ReadoutHead

    model, processor = load_tiny(tiny_dir)
    assert isinstance(model, TransformersModel)
    inner = model.model
    assert isinstance(inner, Qwen3_5ForConditionalGeneration)
    assert inner.lm_head.weight is inner.get_input_embeddings().weight
    head = inner.scoring_head
    assert isinstance(head, D3ReadoutHead)
    assert head.readout.weight.dtype == torch.float32
    from swift.dev.template.processor import unwrap_tokenizer

    assert unwrap_tokenizer(processor).padding_side == 'left'


def test_tiny_matches_official_prompt_encoder(tiny_dir, release, device):
    import importlib
    import torch
    from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

    from swift.dev.builder import build_template
    from swift.dev.config import TemplateConfig

    model, processor = load_tiny(tiny_dir)
    if device != 'cpu':
        model.model = model.model.to(device)
    model.eval()
    template = build_template(
        TemplateConfig(template='d3', max_length=1024, padding_side='left'), processor, task_type='decision')
    # Explicit test opt-in authorizes loading the release reference code; production never imports it.
    sys.path.insert(0, str(release))
    try:
        reference = importlib.import_module('d3_runtime')
    finally:
        sys.path.pop(0)
    batch = move_batch(template.data_collator([template.encode(row) for row in tiny_rows()]), device)
    inner = model.model
    with torch.no_grad():
        output = inner(**batch)
        embeds = inner.model.language_model.embed_tokens(batch['input_ids'])
        encoder = reference.PromptEncoder(inner.model.language_model)
        with reference_attention_masks(encoder, embeds.device.type):
            hidden = encoder(embeds, batch['attention_mask'])
        reference_logits = hidden[:, -1].float() @ inner.scoring_head.readout.weight.T
        for i, n in enumerate(batch['decision_meta']['n_options']):
            torch.testing.assert_close(output.logits[i, :n], reference_logits[i, :n], rtol=1e-5, atol=1e-6)
        positions = torch.arange(embeds.shape[1], device=embeds.device)[None].expand(embeds.shape[0], -1)
        mask_kwargs = dict(
            config=inner.model.language_model.config,
            inputs_embeds=embeds,
            attention_mask=batch['attention_mask'],
            past_key_values=None,
            position_ids=positions)
        causal_batch = dict(
            batch,
            attention_mask={
                'full_attention': create_causal_mask(**mask_kwargs),
                'linear_attention': create_recurrent_attention_mask(**mask_kwargs),
            })
        causal = inner(**causal_batch)
    same = torch.allclose(output.logits[output.option_mask], causal.logits[causal.option_mask], rtol=1e-5, atol=1e-6)
    assert not same, 'Fixture must distinguish causal from D3 bidirectional full attention.'
