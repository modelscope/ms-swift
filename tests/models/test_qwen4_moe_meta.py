# Copyright (c) ModelScope Contributors. All rights reserved.
from types import SimpleNamespace

from swift.model import MODEL_MAPPING, MLLMModelType, save_checkpoint


def test_qwen4_moe_model_meta_complete():
    meta = MODEL_MAPPING[MLLMModelType.qwen4_moe]
    model_ids = {m.ms_model_id for group in meta.model_groups for m in group.models}
    assert 'Qwen/Qwen4-35B-A3B' in model_ids
    assert 'Qwen/Qwen4-35B-A3B-FP8' in model_ids
    for pkg in ('tiktoken', 'xgrammar'):
        assert any(req.startswith(pkg) for req in meta.requires)
    for extra in ('qwen4_detector.py', 'tokenizer-compat', 'video_preprocessor_config.json'):
        assert extra in meta.additional_saved_files


def test_save_checkpoint_copies_additional_files_and_dirs_idempotently(tmp_path):
    src_dir = tmp_path / 'base_model'
    out_dir = tmp_path / 'merged_model'
    (src_dir / 'tokenizer-compat').mkdir(parents=True)
    (src_dir / 'tokenizer-compat' / 'chat_template.jinja').write_text('{{ messages }}', encoding='utf-8')
    (src_dir / 'qwen4_detector.py').write_text('# detector\n', encoding='utf-8')
    (src_dir / 'video_preprocessor_config.json').write_text('{"fps": 2}\n', encoding='utf-8')
    out_dir.mkdir()

    dummy_processor = SimpleNamespace(save_pretrained=lambda d: None)
    meta = MODEL_MAPPING[MLLMModelType.qwen4_moe]

    for _ in range(2):
        save_checkpoint(
            model=None,
            processor=dummy_processor,
            output_dir=str(out_dir),
            model_dirs=[str(src_dir)],
            additional_saved_files=meta.additional_saved_files,
        )

    assert (out_dir / 'qwen4_detector.py').read_text(encoding='utf-8') == '# detector\n'
    assert (out_dir / 'tokenizer-compat' / 'chat_template.jinja').read_text(encoding='utf-8') == '{{ messages }}'
    assert (out_dir / 'video_preprocessor_config.json').read_text(encoding='utf-8') == '{"fps": 2}\n'
