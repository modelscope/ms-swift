# Copyright (c) ModelScope Contributors. All rights reserved.
import json
from pathlib import Path
from types import SimpleNamespace

from swift.dev.model.utils import save_checkpoint


def test_dev_save_checkpoint_copies_sidecar_dirs_idempotently(tmp_path):
    src_dir = tmp_path / 'base_model'
    out_dir = tmp_path / 'merged_model'
    (src_dir / 'tokenizer-compat').mkdir(parents=True)
    (src_dir / 'tokenizer-compat' / 'chat_template.jinja').write_text('{{ messages }}', encoding='utf-8')
    (src_dir / 'qwen4_detector.py').write_text('# detector\n', encoding='utf-8')
    out_dir.mkdir()

    processor = SimpleNamespace(save_pretrained=lambda d: None)
    for _ in range(2):
        save_checkpoint(
            model=None,
            processor=processor,
            output_dir=str(out_dir),
            model_dirs=[str(src_dir)],
            additional_saved_files=['qwen4_detector.py', 'tokenizer-compat'],
        )

    assert (out_dir / 'qwen4_detector.py').read_text(encoding='utf-8') == '# detector\n'
    assert (out_dir / 'tokenizer-compat' / 'chat_template.jinja').read_text(encoding='utf-8') == '{{ messages }}'


def test_dev_save_checkpoint_never_overwrites_existing_args_json(tmp_path):
    src_dir = tmp_path / 'base_model'
    out_dir = tmp_path / 'merged_model'
    src_dir.mkdir()
    out_dir.mkdir()
    (src_dir / 'args.json').write_text('{"from": "source"}', encoding='utf-8')
    (out_dir / 'args.json').write_text('{"from": "destination"}', encoding='utf-8')

    save_checkpoint(
        model=None,
        processor=SimpleNamespace(save_pretrained=lambda d: None),
        output_dir=str(out_dir),
        model_dirs=[str(src_dir)],
    )

    assert (out_dir / 'args.json').read_text(encoding='utf-8') == '{"from": "destination"}'


def test_dev_save_checkpoint_copies_generation_config_and_metadata_when_model_is_none(tmp_path):
    src_dir = tmp_path / 'base_model'
    out_dir = tmp_path / 'exported_model'
    src_dir.mkdir()
    out_dir.mkdir()
    gen_cfg = {'eos_token_id': [248046, 248044], 'do_sample': True, 'temperature': 1.0, 'top_k': 20, 'top_p': 0.95}
    (src_dir / 'generation_config.json').write_text(json.dumps(gen_cfg), encoding='utf-8')
    (src_dir / 'chat_template.jinja').write_text('{{ messages }}', encoding='utf-8')
    (src_dir / 'configuration.json').write_text(json.dumps({'framework': 'pytorch'}), encoding='utf-8')

    save_checkpoint(
        model=None,
        processor=SimpleNamespace(save_pretrained=lambda d: None),
        output_dir=str(out_dir),
        model_dirs=[None, str(src_dir)],
    )

    assert json.loads((out_dir / 'generation_config.json').read_text(encoding='utf-8')) == gen_cfg
    assert (out_dir / 'chat_template.jinja').read_text(encoding='utf-8') == '{{ messages }}'
    assert json.loads((out_dir / 'configuration.json').read_text(encoding='utf-8')) == {'framework': 'pytorch'}


def test_dev_save_checkpoint_preserves_existing_generation_config_when_model_is_none(tmp_path):
    src_dir = tmp_path / 'base_model'
    out_dir = tmp_path / 'exported_model'
    src_dir.mkdir()
    out_dir.mkdir()
    (src_dir / 'generation_config.json').write_text('{"source": "base"}', encoding='utf-8')
    (out_dir / 'generation_config.json').write_text('{"source": "custom"}', encoding='utf-8')

    save_checkpoint(
        model=None,
        processor=SimpleNamespace(save_pretrained=lambda d: None),
        output_dir=str(out_dir),
        model_dirs=[str(src_dir)],
    )

    assert json.loads((out_dir / 'generation_config.json').read_text(encoding='utf-8')) == {'source': 'custom'}


def test_dev_save_checkpoint_additional_saved_files_overwrites_existing_generation_config(tmp_path):
    src_dir = tmp_path / 'base_model'
    out_dir = tmp_path / 'exported_model'
    src_dir.mkdir()
    out_dir.mkdir()
    (src_dir / 'generation_config.json').write_text('{"source": "base"}', encoding='utf-8')
    (out_dir / 'generation_config.json').write_text('{"source": "existing"}', encoding='utf-8')

    save_checkpoint(
        model=None,
        processor=SimpleNamespace(save_pretrained=lambda d: None),
        output_dir=str(out_dir),
        model_dirs=[str(src_dir)],
        additional_saved_files=['generation_config.json'],
    )

    assert json.loads((out_dir / 'generation_config.json').read_text(encoding='utf-8')) == {'source': 'base'}


def test_dev_save_checkpoint_model_save_pretrained_preserves_written_and_backfills_missing(tmp_path):
    src_dir = tmp_path / 'base_model'
    out_dir = tmp_path / 'exported_model'
    src_dir.mkdir()
    out_dir.mkdir()
    (src_dir / 'generation_config.json').write_text('{"source": "base"}', encoding='utf-8')
    (src_dir / 'chat_template.jinja').write_text('{{ messages }}', encoding='utf-8')

    class _DummyModel:

        def __init__(self, model_dir: str):
            self.model_dir = model_dir

        def save_pretrained(self, output_dir: str, **kwargs) -> None:
            tgt = Path(output_dir) / 'generation_config.json'
            tgt.write_text('{"source": "model_save_pretrained"}', encoding='utf-8')

    save_checkpoint(
        model=_DummyModel(str(src_dir)),
        processor=SimpleNamespace(save_pretrained=lambda d: None),
        output_dir=str(out_dir),
        model_dirs=[str(src_dir)],
    )

    loaded = json.loads((out_dir / 'generation_config.json').read_text(encoding='utf-8'))
    assert loaded == {'source': 'model_save_pretrained'}
    assert (out_dir / 'chat_template.jinja').read_text(encoding='utf-8') == '{{ messages }}'
