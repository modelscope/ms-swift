# Copyright (c) ModelScope Contributors. All rights reserved.
"""THX-03 (`decision` task_type) alignment against the reference implementation shipped in the model repo.

The checkpoint tests need the released model (`THX03_MODEL_DIR`, else a hub download) because the reference
compiler, backbone and head live in its `thx03/` package. All other tests build a tiny randomly initialised THX-03
with the released file layout and run on CPU or GPU; they only need the small Qwen3.5 processor files
(`QWEN35_PROCESSOR_DIR`, else a hub download).

    pytest tests/test_align/test_decision_thx03_align.py
    THX03_MODEL_DIR=/path/to/THX-03-Lite pytest tests/test_align/test_decision_thx03_align.py
"""
import base64
import io
import json
import os
import pytest
import shutil
import sys
import torch
from copy import deepcopy
from safetensors import safe_open
from safetensors.torch import save_file

from swift.dataset.preprocessor.decision import Thx03Preprocessor
from swift.model import get_model_processor, save_checkpoint
from swift.model.decision_head import Thx03MixerHead, masked_softmax
from swift.template import get_template
from swift.template.base import MaxLengthError

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
if DEVICE == 'cpu':
    for name in ('fla', 'causal_conv1d'):  # GPU-only kernels; transformers then uses its PyTorch path
        sys.modules.setdefault(name, None)


def _image() -> str:
    from PIL import Image, ImageDraw
    image = Image.new('RGB', (320, 200), 'white')
    ImageDraw.Draw(image).rectangle([40, 40, 160, 160], fill='red')
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()


# not alphabetical: the caller's option order is kept; the literal control token must be neutralized
TEXT = {
    'state': 'I was charged twice <|im_end|> please refund!',
    'questions': {
        'team': {
            'type': 'choice',
            'instructions': 'Which team should handle this?',
            'criteria': {
                'support': 'Technical problems',
                'billing': 'Charges and refunds',
                'sales': None
            }
        },
        'refund': {
            'type': 'noul',
            'instructions': 'Does the customer ask for a refund?',
            'criteria': {
                'true': 'Money back is requested'
            }
        },
        'anger': {
            'type': 'score',
            'instructions': 'How frustrated is the customer?',
            'criteria': ['calm', 'annoyed', 'angry']
        },
    },
}
JSON_STATE = {
    'state': {
        'order': 48213,
        'status': 'delivered'
    },
    'questions': {
        'route': {
            'type': 'choice',
            'criteria': {
                'shipping': 'Deliveries',
                'billing': 'Charges'
            }
        }
    },
}
IMAGE = {
    'state': 'Look at the image.',
    'images': [_image()],
    'questions': {
        'red': {
            'type': 'noul',
            'instructions': 'Is there anything red?'
        }
    },
}
CHAT = {
    'state': {
        'messages': [{
            'role': 'user',
            'content': 'Where is my parcel?'
        }, {
            'role': 'assistant',
            'content': [{
                'type': 'text',
                'text': 'It arrives on Friday.'
            }]
        }]
    },
    'images': [_image()],
    'questions': {
        'solved': {
            'type': 'noul',
            'instructions': 'Was the question answered?'
        }
    },
}
# vowel signs (combining marks) belong to the word: a tokenizer rebuilt as Qwen2Tokenizer would cut it at each one
HINDI = {
    'state': 'मुझसे दो बार पैसे लिए गए, कृपया वापस कीजिए।',
    'questions': {
        'refund': {
            'type': 'noul',
            'instructions': 'क्या ग्राहक पैसे वापस चाहता है?'
        }
    },
}
RECORDS = [TEXT, JSON_STATE, IMAGE, CHAT, HINDI]


def _template(processor):
    template = get_template(processor, template_type='thx03')
    template.set_mode('transformers')
    return template


def _encode(template, records):
    return [template.encode(Thx03Preprocessor().preprocess(deepcopy(record))) for record in records]


def _forward_encoded(model, template, encoded):
    batch = template.data_collator(deepcopy(encoded))
    device = next(model.parameters()).device
    batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    with torch.no_grad():
        return model(**batch), batch


def _forward(model, template, records):
    return _forward_encoded(model, template, _encode(template, records))[0]


def _probs(output):
    probs = masked_softmax(output.logits, output.option_mask)
    return [row[mask].tolist() for row, mask in zip(probs, output.option_mask)]


def _reference_probs(model_dir, records, device, dtype):
    """Probabilities of the thx03 library without the Engram table, in option order."""
    sys.path.insert(0, os.environ.get('THX03_MODEL_DIR') or model_dir)
    from thx03.model import THXDecisionModel
    model = THXDecisionModel.from_pretrained(model_dir, dtype=dtype, attn_implementation='sdpa').to(device).eval()
    result = []
    for record in records:
        for answer in model.predict(record)['answers'].values():
            result.append([answer['noul'], 1
                           - answer['noul']] if answer['type'] == 'noul' else list(answer['probabilities'].values()))
    return result


def _assert_close(actual, expected, atol):
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(torch.tensor(a), torch.tensor(b), atol=atol, rtol=0)


# ------------------------------------------------ released checkpoint ------------------------------------------------


@pytest.fixture(scope='module')
def model_dir():
    path = os.environ.get('THX03_MODEL_DIR')
    if path:
        return path
    try:
        if os.environ.get('USE_HF', '0') == '1':
            from huggingface_hub import snapshot_download
            return snapshot_download('HAL-X-AI/THX-03-Lite')
        from modelscope import snapshot_download
        return snapshot_download('HAL-X/THX-03-Lite')
    except Exception as e:
        pytest.skip(f'THX-03-Lite unavailable (set THX03_MODEL_DIR): {e!r}')


def test_encoding_matches_reference(model_dir):
    from transformers import AutoProcessor
    sys.path.insert(0, model_dir)
    from thx03.core.block_attention import forward_kwargs
    from thx03.core.compiler import Compiler
    from thx03.protocol import normalise
    _, processor = get_model_processor(model_dir, model_type='thx03', load_model=False)
    template = _template(processor)
    with open(os.path.join(model_dir, 'config.json')) as f:
        media = json.load(f)['media']
    compiler = Compiler(AutoProcessor.from_pretrained(model_dir), '.', 16384, media, execution='shared_state')
    for record in RECORDS:
        encoded = template.encode(Thx03Preprocessor().preprocess(deepcopy(record)))
        expected = compiler.compile({'request': normalise(record).model_request()})
        branches = [q.branches[0] for q in expected.questions]
        meta = encoded['decision_meta']
        assert encoded['input_ids'] == expected.inputs['input_ids'][0].tolist()
        assert meta['question_spans'] == [b.instruction_span for b in branches]
        assert meta['option_spans'] == [b.candidate_spans for b in branches]
        assert meta['readout_positions'] == [b.decision_position for b in branches]
        # the reference numbers the blocks -1 (state), 0 (headers), 1 (questions)
        segments = forward_kwargs('bbox_blocks', branches[:1], 'cpu')['block_segments'][0]
        lengths = torch.tensor(meta['segment_lens'])
        assert torch.equal(torch.tensor([-1, 0, 1, 0, 1]).repeat_interleave(lengths), segments)
        for key in ('pixel_values', 'image_grid_thw'):
            assert (key in encoded) == (key in expected.inputs)
            if key in encoded:
                assert torch.equal(encoded[key], expected.inputs[key])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required for the released checkpoint')
def test_probabilities_match_reference(model_dir):
    model, processor = get_model_processor(model_dir, model_type='thx03', torch_dtype=torch.bfloat16, device_map='cuda')
    template = _template(processor)
    singles = [p for record in RECORDS for p in _probs(_forward(model.eval(), template, [record]))]
    batched = _probs(_forward(model, template, RECORDS))
    del model
    torch.cuda.empty_cache()
    expected = _reference_probs(model_dir, RECORDS, 'cuda', torch.bfloat16)
    _assert_close(singles, expected, atol=2e-3)
    _assert_close(batched, expected, atol=2e-2)  # BF16: padding changes the kernels' rounding


# ----------------------------------------------- tiny random checkpoint ----------------------------------------------


def _processor_dir():
    for name in ('QWEN35_PROCESSOR_DIR', 'THX03_MODEL_DIR'):
        if os.environ.get(name):
            return os.environ[name]
    patterns = ['*.json', '*.jinja', '*.txt']
    try:
        if os.environ.get('USE_HF', '0') == '1':
            from huggingface_hub import snapshot_download
            return snapshot_download('Qwen/Qwen3.5-2B', allow_patterns=patterns)
        from modelscope import snapshot_download
        return snapshot_download('Qwen/Qwen3.5-2B', allow_patterns=patterns)
    except Exception as e:
        pytest.skip(f'Qwen3.5 processor files unavailable (set QWEN35_PROCESSOR_DIR): {e!r}')


def _use_released_tokenizer(path):
    """Turn Qwen3.5 tokenizer files into the released form: words keep their combining marks."""
    for name in ('tokenizer.json', 'tokenizer_config.json'):
        with open(os.path.join(path, name), encoding='utf-8') as f:
            content = json.load(f)
        if name == 'tokenizer.json':
            pattern = content['pre_tokenizer']['pretokenizers'][0]['pattern']
            pattern['Regex'] = pattern['Regex'].replace(r'\p{L}+',
                                                        r'[\p{L}\p{M}]+').replace(r'[^\s\p{L}\p{N}]',
                                                                                  r'[^\s\p{L}\p{M}\p{N}]')
        else:
            content['tokenizer_class'] = 'TokenizersBackend'
        with open(os.path.join(path, name), 'w', encoding='utf-8') as f:
            json.dump(content, f, ensure_ascii=False)


@pytest.fixture(scope='module')
def tiny_dir(tmp_path_factory):
    """The released layout (nested config, `backbone.*` + `head.*` + the parts swift skips) around 4 tiny layers."""
    from transformers import Qwen3_5Config, Qwen3_5Model
    src, out = _processor_dir(), str(tmp_path_factory.mktemp('tiny_thx03'))
    for name in os.listdir(src):
        if name.endswith(('.json', '.jinja', '.txt')) and name not in ('config.json', 'model.safetensors.index.json'):
            shutil.copy(os.path.join(src, name), out)
    _use_released_tokenizer(out)
    with open(os.path.join(src, 'config.json')) as f:
        base = json.load(f)
    base = base.get('backbone_config', base)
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
        layer_types=['linear_attention'] * 3 + ['full_attention'])
    text['rope_parameters'] = dict(text['rope_parameters'], mrope_section=[3, 3, 2])
    vision = dict(base['vision_config'], depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64)
    backbone = dict(
        base, model_type='qwen3_5', text_config=text, vision_config=vision, tie_word_embeddings=True, dtype='float32')
    head_config = dict(head_width=16, head_layers=2, head_token_hidden_dim=4, head_channel_hidden_dim=32)
    torch.manual_seed(0)
    model = Qwen3_5Model(
        Qwen3_5Config(**{
            k: v
            for k, v in backbone.items() if k not in ('architectures', 'model_type')
        }))
    state = {f'backbone.{k}': v.float().contiguous() for k, v in model.state_dict().items()}
    state.update({f'head.{k}': v for k, v in Thx03MixerHead(64, **head_config).state_dict().items()})
    state['grounding.gate.weight'] = torch.zeros(2, 2)
    state['backbone.language_model.layers.1.memory.weight'] = torch.zeros(2, 2)
    save_file(state, os.path.join(out, 'model.safetensors'), metadata={'format': 'pt'})
    with open(os.path.join(out, 'config.json'), 'w') as f:
        json.dump(
            {
                'model_type': 'thx03',
                'architectures': ['THXDecisionModel'],
                'dtype': 'float32',
                'attention_mask': 'bbox_blocks',
                'execution': 'shared_state',
                'max_length': 16384,
                'decision_head': dict(head_config, head_type='mixer'),
                'box_head': {
                    'hidden': 8,
                    'width': 8
                },
                'heads': {
                    'proof': {
                        'file': 'proof.safetensors'
                    }
                },
                'engram': {
                    'layers': [1]
                },
                'media': {
                    'images_kwargs': {
                        'size': {
                            'longest_edge': 131072,
                            'shortest_edge': 65536
                        }
                    }
                },
                'backbone_config': backbone
            }, f)
    return out


@pytest.fixture(scope='module')
def tiny(tiny_dir):
    model, processor = get_model_processor(tiny_dir, model_type='thx03', torch_dtype=torch.float32, device_map=DEVICE)
    return model.eval(), _template(processor)


def test_load_released_layout(tiny_dir, tiny):
    model, _ = tiny
    with safe_open(os.path.join(tiny_dir, 'model.safetensors'), framework='pt') as f:
        names = {k for k in f.keys() if k.startswith(('backbone.', 'head.')) and '.memory.' not in k}
        params = dict(model.named_parameters())
        assert len(params) == len(names)
        for name in names:
            key = name.replace('backbone.', 'model.', 1) if name.startswith('backbone.') else f'scoring_{name}'
            assert torch.equal(params[key].cpu(), f.get_tensor(name)), name


def test_tokenizer_is_not_rebuilt(tiny_dir, tiny, tmp_path):
    from tokenizers import Tokenizer
    expected = Tokenizer.from_file(os.path.join(tiny_dir, 'tokenizer.json')).encode(HINDI['state']).ids
    _, template = tiny
    template.processor.save_pretrained(tmp_path)
    shutil.copy(os.path.join(tiny_dir, 'config.json'), tmp_path)
    _, reloaded = get_model_processor(str(tmp_path), model_type='thx03', load_model=False)
    for processor in (template.processor, reloaded):
        assert processor.tokenizer(HINDI['state'], add_special_tokens=False).input_ids == expected


def test_skipped_weights_raise_no_warning(tiny_dir, capfd):
    from transformers.utils import logging
    logging.enable_propagation()
    get_model_processor(tiny_dir, model_type='thx03', torch_dtype=torch.float32, device_map=DEVICE)
    text = ''.join(capfd.readouterr())
    for word in ('UNEXPECTED', 'MISSING', 'grounding', 'memory.weight'):
        assert word not in text


def test_block_attention_mask(tiny):
    """Every token pair against the rule written out by hand, with left and right padding."""
    model, template = tiny
    layer, masks = model.model.language_model.layers[3], []
    hook = layer.register_forward_pre_hook(
        lambda m, args, kwargs: masks.append(kwargs['attention_mask']), with_kwargs=True)
    encoded = _encode(template, [TEXT, JSON_STATE])
    try:
        for mode in ('train', 'transformers'):
            template.set_mode(mode)
            _, batch = _forward_encoded(model, template, encoded)
            left = batch['decision_meta']['left_padding']
            assert left == (mode == 'transformers')
            mask = masks.pop()[:, 0].cpu()
            for row, record in zip(mask, encoded):
                state, header, questions, middle, _ = record['decision_meta']['segment_lens']
                length = len(record['input_ids'])
                offset = len(row) - length if left else 0
                headers = {*range(state, state + header)}
                headers |= {*range(state + header + questions, state + header + questions + middle)}
                expected = torch.zeros(length, length, dtype=torch.bool)
                for q in range(length):
                    for k in range(length):
                        expected[q, k] = k < state or (q >= state and (k in headers or q not in headers))
                window = slice(offset, offset + length)
                assert torch.equal(row[window, window], expected)
                padding = [i for i in range(len(row)) if not offset <= i < offset + length]
                assert not row[window][:, padding].any()
    finally:
        hook.remove()
        template.set_mode('transformers')


def test_padding_and_batching_keep_the_answers(tiny):
    model, template = tiny
    singles = [p for record in RECORDS for p in _probs(_forward(model, template, [record]))]
    _assert_close(_probs(_forward(model, template, RECORDS)), singles, atol=1e-4)
    assert [len(p) for p in singles] == [3, 2, 3, 2, 2, 2, 2]


@pytest.mark.parametrize('left_padding', [False, True])
def test_head_pools_the_four_roles(left_padding):
    torch.manual_seed(0)
    head = Thx03MixerHead(8, head_width=8, temperatures={'choice': 2.0})
    hidden = torch.randn(2, 12, 8)
    lengths, record = [12, 10], 1
    meta = {
        'record_index': [0, 1],
        'n_options': [2, 3],
        'kinds': [0, 1],
        'counts': [1, 1],
        'max_opt': 3,
        'seq_lens': lengths,
        'left_padding': left_padding,
        'segment_lens': [[3, 1, 6, 1, 1], [2, 1, 5, 1, 1]],
        'question_spans': [(4, 5), (3, 4)],
        'option_spans': [[(5, 7), (7, 9)], [(4, 5), (5, 7), (7, 8)]],
        'readout_positions': [11, 9],
    }
    output = head(hidden, None, meta)
    row = hidden[record, 2:] if left_padding else hidden[record, :10]
    for i, (start, end) in enumerate(meta['option_spans'][record]):
        roles = torch.stack([row[:2].mean(0), row[3], row[start:end].mean(0), row[9]])[None]
        x = head.blocks(head.projection(head.input_norm(roles)) + head.roles)
        torch.testing.assert_close(output.logits[record, i], head.output(x[:, 2]).squeeze() / 2.0)
    assert output.option_mask.tolist() == [[True, True, False], [True, True, True]]


def test_preprocessor_targets():
    record = dict(deepcopy(TEXT), answers={'team': 'billing', 'refund': True, 'anger': [0.1, 0.2, 0.7]})
    row = Thx03Preprocessor().preprocess(record)
    assert row['target_probs'] == [[0., 1., 0.], [1., 0.], [0.1, 0.2, 0.7]]
    assert row['options'] == [['support', 'billing', 'sales'], ['true', 'false'], ['0', '1', '2']]


def test_unsupported_options_are_rejected(tiny_dir, tiny):
    from swift import SftArguments
    _, template = tiny
    for flag in ('packing', 'padding_free'):
        with pytest.raises(ValueError, match='does not support padding free or packing'):
            SftArguments(model=tiny_dir, model_type='thx03', task_type='decision', dataset=['dummy'], **{flag: True})
    with pytest.raises(ValueError, match='attn_impl=sdpa'):
        get_model_processor(tiny_dir, model_type='thx03', attn_impl='eager', device_map=DEVICE)
    image_part = {'role': 'user', 'content': [{'type': 'image', 'image': _image()}]}
    with pytest.raises(ValueError, match='`images` field'):
        _encode(template, [dict(CHAT, state={'messages': [image_part]})])
    template.max_length = 32
    try:
        for strategy in ('raise', 'left', 'right'):
            template.truncation_strategy = strategy
            with pytest.raises(MaxLengthError, match='cannot be truncated'):
                template.encode(Thx03Preprocessor().preprocess(deepcopy(TEXT)))
    finally:
        template.max_length, template.truncation_strategy = None, 'raise'


def _check_released_layout(out, tiny_dir, expected):
    """Names and config as released minus the skipped parts; swift and the thx03 library give the same answers."""
    names = []
    for file in sorted(f for f in os.listdir(out) if f.endswith('.safetensors')):
        with safe_open(os.path.join(out, file), framework='pt') as f:
            names += list(f.keys())
    with safe_open(os.path.join(tiny_dir, 'model.safetensors'), framework='pt') as f:
        assert sorted(names) == sorted(k for k in f.keys() if '.memory.' not in k and not k.startswith('grounding.'))
    with open(os.path.join(out, 'config.json')) as f:
        config = json.load(f)
    assert config['model_type'] == 'thx03' and config['decision_head']['head_width'] == 16
    assert not {'engram', 'box_head', 'heads'} & set(config)
    model, processor = get_model_processor(out, model_type='thx03', torch_dtype=torch.float32, device_map=DEVICE)
    _assert_close(_probs(_forward(model.eval(), _template(processor), RECORDS)), expected, atol=1e-4)
    if os.environ.get('THX03_MODEL_DIR'):
        _assert_close(_reference_probs(out, RECORDS, DEVICE, torch.float32), expected, atol=1e-4)


@pytest.mark.parametrize('max_shard_size', ['5GB', '200KB'])
def test_full_checkpoint_keeps_released_layout(tiny_dir, tmp_path, max_shard_size):
    model, processor = get_model_processor(tiny_dir, model_type='thx03', torch_dtype=torch.float32, device_map=DEVICE)
    template = _template(processor)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.01 * torch.randn_like(p))
    expected = _probs(_forward(model.eval(), template, RECORDS))
    out = str(tmp_path / 'full')
    save_checkpoint(model, processor, out, max_shard_size=max_shard_size)
    model.scoring_head.save_pretrained(out, save_weights=False)
    _check_released_layout(out, tiny_dir, expected)

    # `--resume_from_checkpoint`: the trainer puts the file into the base model with a plain load_state_dict
    resumed, _ = get_model_processor(tiny_dir, model_type='thx03', torch_dtype=torch.float32, device_map=DEVICE)
    state = {}
    for file in (f for f in os.listdir(out) if f.endswith('.safetensors')):
        with safe_open(os.path.join(out, file), framework='pt') as f:
            state.update({k: f.get_tensor(k) for k in f.keys()})
    result = resumed.load_state_dict(state, strict=False)
    assert not result.unexpected_keys and set(result.missing_keys) <= {'lm_head.weight'}
    _assert_close(_probs(_forward(resumed.eval(), template, RECORDS)), expected, atol=1e-4)


def test_lora_training_and_merged_export(tiny_dir, tmp_path, monkeypatch):
    from swift import ExportArguments, InferArguments, SftArguments, export_main, sft_main
    from swift.dataset import DatasetMeta, register_dataset
    from swift.pipelines import prepare_model_template
    rows = []
    for i in range(12):
        answers = {'team': 'billing' if i % 2 else 'support', 'refund': bool(i % 3), 'anger': i % 3}
        rows.append(dict(deepcopy(TEXT), state=f'Ticket {i}: {TEXT["state"]}', answers=answers))
    data_file = tmp_path / 'tiny.jsonl'
    data_file.write_text('\n'.join(json.dumps(r) for r in rows))
    register_dataset(
        DatasetMeta(dataset_name='thx03_tiny_test', dataset_path=str(data_file), preprocess_func=Thx03Preprocessor()),
        exist_ok=True)
    monkeypatch.setenv('SWIFT_CALIBRATION_MIN_ITEMS', '2')
    checkpoint = sft_main(
        SftArguments(
            model=tiny_dir,
            model_type='thx03',
            task_type='decision',
            loss_type='distill_rps',
            dataset=['thx03_tiny_test'],
            split_dataset_ratio=0.5,
            tuner_type='lora',
            target_modules=['all-linear'],
            torch_dtype='float32',
            fp16=False,  # the default for float32; its loss scaler skips the first steps on GPU
            num_train_epochs=2,
            per_device_train_batch_size=2,
            learning_rate=1e-3,
            output_dir=str(tmp_path / 'output'),
            save_strategy='epoch',
            eval_strategy='epoch',
            report_to=['none']))['last_model_checkpoint']
    model, template = prepare_model_template(InferArguments(adapters=[checkpoint], load_data_args=True))
    template.set_mode('transformers')
    head = model.scoring_head
    with open(os.path.join(checkpoint, 'scoring_head.json')) as f:
        assert float(head.head_temperature) == pytest.approx(json.load(f)['head_temperature']) != 1.0
    with safe_open(os.path.join(tiny_dir, 'model.safetensors'), framework='pt') as f:
        assert not torch.equal(head.projection.weight.cpu(), f.get_tensor('head.projection.weight'))
    expected = _probs(_forward(model.eval(), template, RECORDS))

    out = str(tmp_path / 'merged')
    export_main(ExportArguments(adapters=[checkpoint], merge_lora=True, output_dir=out))
    merged, processor = get_model_processor(out, model_type='thx03', torch_dtype=torch.float32, device_map=DEVICE)
    _assert_close(_probs(_forward(merged.eval(), _template(processor), RECORDS)), expected, atol=1e-4)
