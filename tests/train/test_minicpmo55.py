# Copyright (c) ModelScope Contributors. All rights reserved.
import importlib.metadata
import json
import pytest
import torch

from swift.model import MODEL_MAPPING, get_matched_model_meta
from swift.template import TEMPLATE_MAPPING


def test_minicpmo55_registration():
    meta = get_matched_model_meta('openbmb/MiniCPM-o-5_5')
    assert meta.model_type == 'minicpmo5_5'
    assert meta.template == 'minicpmo5_5'
    assert meta.loader.__name__ == 'MiniCPMO55Loader'
    assert 'o55_toolkit==0.2.1' in meta.requires
    template = TEMPLATE_MAPPING[meta.template].template_cls
    assert not template.model_accepts_loss_kwargs
    assert not template.support_padding_free
    assert get_matched_model_meta('openbmb/MiniCPM-o-4_5').model_type == 'minicpmo'
    assert MODEL_MAPPING['minicpmo'].loader is not meta.loader


@pytest.mark.parametrize('installed', [None, '0.2.0'])
def test_minicpmo55_requires_sdk_before_loading_config(tmp_path, monkeypatch, installed):
    from swift.model.model_meta import ModelInfo
    original = importlib.metadata.version

    def version(name):
        if name != 'o55_toolkit':
            return original(name)
        if installed is None:
            raise importlib.metadata.PackageNotFoundError(name)
        return installed

    monkeypatch.setattr(importlib.metadata, 'version', version)
    meta = MODEL_MAPPING['minicpmo5_5']
    info = ModelInfo(meta.model_type, str(tmp_path), torch.float32, 8192, None, None)
    loader = meta.loader(info, meta, model_kwargs={})
    with pytest.raises(ImportError, match='o55_toolkit==0.2.1'):
        loader.get_config(str(tmp_path))


@pytest.mark.parametrize(('options', 'message'), [
    ({
        'per_device_train_batch_size': 2
    }, 'per_device_train_batch_size'),
    ({
        'split_dataset_ratio': 0.2,
        'per_device_eval_batch_size': 2
    }, 'per_device_eval_batch_size'),
    ({
        'predict_with_generate': True
    }, 'predict_with_generate'),
    ({
        'lazy_tokenize': False
    }, 'lazy_tokenize'),
    ({
        'group_by_length': True
    }, 'group samples'),
    ({
        'sequence_parallel_size': 2
    }, 'sequence parallelism'),
    ({
        'use_logits_to_keep': True
    }, 'use_logits_to_keep'),
    ({
        'enable_dft_loss': True
    }, 'default loss'),
    ({
        'enable_channel_loss': True
    }, 'default loss'),
    ({
        'loss_scale': 'last_round'
    }, 'default loss'),
    ({
        'label_smoothing_factor': 0.1
    }, 'default loss'),
    ({
        'template': 'minicpmo4_5'
    }, 'minicpmo5_5'),
    ({
        'model_type': 'llama'
    }, 'minicpmo5_5'),
    ({
        'tuner_backend': 'unsloth'
    }, 'peft'),
    ({
        'use_swift_lora': True
    }, 'use_swift_lora'),
    ({
        'enable_thinking': True
    }, 'enable_thinking'),
    ({
        'add_non_thinking_prefix': False
    }, 'add_non_thinking_prefix'),
    ({
        'eval_use_evalscope': True
    }, 'eval_use_evalscope'),
    ({
        'use_chat_template': False
    }, 'use_chat_template'),
    ({
        'max_pixels': 4096
    }, 'max_pixels'),
    ({
        'truncation_strategy': 'left'
    }, 'truncation_strategy'),
    ({
        'truncation_strategy': 'right'
    }, 'truncation_strategy'),
])
def test_minicpmo55_invalid_sft_options(tmp_path, options, message):
    from swift.arguments import SftArguments
    (tmp_path / 'config.json').write_text(json.dumps({'model_type': 'llama', 'max_position_embeddings': 2048}))
    args = dict(
        model=str(tmp_path),
        model_type='minicpmo5_5',
        template='minicpmo5_5',
        dataset=['o55_local'],
        use_hf=True,
        use_cpu=True,
        check_model=False,
        output_dir=str(tmp_path / 'out'),
        report_to=['none'],
        add_version=False)
    with pytest.raises(ValueError, match=message):
        SftArguments(**{**args, **options})


def test_minicpmo55_validation_media(tmp_path, monkeypatch):
    pytest.importorskip('o55_toolkit', minversion='0.2.1')
    from o55_toolkit.batch import ContractError
    from PIL import Image

    from swift.dataset import load_dataset
    from swift.template.template_inputs import StdTemplateInputs

    monkeypatch.chdir(tmp_path)
    Image.new('RGB', (12, 12), 'red').save('local.png')
    manifest = tmp_path / 'val' / 'data.jsonl'
    manifest.parent.mkdir()
    row = {
        'messages': [{
            'role': 'user',
            'content': '<image>What color?'
        }, {
            'role': 'assistant',
            'content': 'blue'
        }],
        'images': ['local.png']
    }
    manifest.write_text(json.dumps(row) + '\n')
    dataset, _ = load_dataset(str(manifest), use_hf=True, strict=True, remove_unused_columns=False)
    manifest.unlink()  # Lazy encoding must still use the original directory.
    inputs = StdTemplateInputs.from_dict(dataset[0])
    meta = TEMPLATE_MAPPING['minicpmo5_5']
    template = meta.template_cls(None, meta, max_length=8192)
    template.processor = None
    with pytest.raises(ContractError, match='media file does not exist') as exc:
        template._encode_truncated(inputs)
    assert str(manifest.parent / 'local.png') in str(exc.value)


def test_minicpmo55_duplex(tmp_path, monkeypatch):
    sdk = pytest.importorskip('o55_toolkit', minversion='0.2.1')
    from o55_toolkit.data import load_rows
    monkeypatch.delenv('O55_SPARSE_LOGITS', raising=False)
    sdk.export_cases(tmp_path / 'data', case_ids=['demo_audio'])
    entry = load_rows(tmp_path / 'data' / 'agent.jsonl')[0]
    record = torch.load(tmp_path / 'data' / 'demo_audio.pt', map_location='cpu', weights_only=True)
    meta = TEMPLATE_MAPPING['minicpmo5_5']
    template = meta.template_cls(None, meta, max_length=8192)
    template.processor = None  # duplex records are already encoded
    with pytest.raises(ValueError, match='SFT'):
        template.encode(entry)
    template.set_mode('train')
    with pytest.raises(ValueError, match='messages'):
        template.encode({'agent_item': 'item.pt', 'messages': []})
    with pytest.raises(ValueError, match='chat_template_kwargs'):
        template.encode({
            'agent_item': str(tmp_path / 'data' / 'demo_audio.pt'),
            'chat_template_kwargs': {
                'max_pixels': 1024
            }
        })
    row = template.encode(entry, return_length=True)
    assert row['lengths'] == [record['input_ids'].numel()]
    batch = template.data_collator([row])
    assert torch.equal(batch['data']['input_ids'][0], record['input_ids'])
    assert torch.equal(batch['labels'][0, 1:], record['target'][:-1])
    with pytest.raises(ValueError, match='microbatch'):
        template.data_collator([row, row])
    with pytest.raises(ValueError, match='padding'):
        template.data_collator([row], padding_to=8192)
    template.max_length = row['lengths'][0] - 1
    with pytest.raises(ValueError, match='expanded length'):
        template.encode(entry)
    template.template_meta.default_system = 'New instruction'
    with pytest.raises(ValueError, match='system'):
        template.encode(entry)
