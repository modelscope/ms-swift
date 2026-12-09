# Copyright (c) ModelScope Contributors. All rights reserved.
from types import SimpleNamespace

from swift.dev.model.utils import save_checkpoint


def test_dev_save_checkpoint_copies_sidecar_dirs_idempotently(tmp_path):
    src_dir = tmp_path / "base_model"
    out_dir = tmp_path / "merged_model"
    (src_dir / "tokenizer-compat").mkdir(parents=True)
    (src_dir / "tokenizer-compat" / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    (src_dir / "qwen4_detector.py").write_text("# detector\n", encoding="utf-8")
    out_dir.mkdir()

    processor = SimpleNamespace(save_pretrained=lambda d: None)
    for _ in range(2):
        save_checkpoint(
            model=None,
            processor=processor,
            output_dir=str(out_dir),
            model_dirs=[str(src_dir)],
            additional_saved_files=["qwen4_detector.py", "tokenizer-compat"],
        )

    assert (out_dir / "qwen4_detector.py").read_text(encoding="utf-8") == "# detector\n"
    assert (out_dir / "tokenizer-compat" / "chat_template.jinja").read_text(encoding="utf-8") == "{{ messages }}"


def test_dev_save_checkpoint_never_overwrites_existing_args_json(tmp_path):
    src_dir = tmp_path / "base_model"
    out_dir = tmp_path / "merged_model"
    src_dir.mkdir()
    out_dir.mkdir()
    (src_dir / "args.json").write_text('{"from": "source"}', encoding="utf-8")
    (out_dir / "args.json").write_text('{"from": "destination"}', encoding="utf-8")

    save_checkpoint(
        model=None,
        processor=SimpleNamespace(save_pretrained=lambda d: None),
        output_dir=str(out_dir),
        model_dirs=[str(src_dir)],
    )

    assert (out_dir / "args.json").read_text(encoding="utf-8") == '{"from": "destination"}'
