# Copyright (c) ModelScope Contributors. All rights reserved.
"""DeepSpeed ZeRO-3's memory_efficient_linear backward cannot handle inputs flatter than 2-D,
so the per-record scoring path must unsqueeze the input (not the output) before nn.Linear."""
import torch
import torch.nn.functional as F

from swift.dev.model.decision_head import ClefJointSchemaHead


def _run_per_record_path():
    head = ClefJointSchemaHead(hidden_size=32, width=8, routing_layers=1, layers=1, heads=2, feedforward=16)
    head.eval()
    sequence_hidden = torch.randn(12, 32)
    input_ids_row = torch.randint(0, 64, (12, ))
    output_embedding_weight = torch.randn(64, 32)
    return head._score_record(
        sequence_hidden,
        input_ids_row,
        0,
        [0, 1],
        [(0, 2), (3, 5)],
        [[(5, 6), (6, 7)], [(7, 8)]],
        [0, 2],
        output_embedding_weight,
    )


def test_per_record_path_keeps_linear_inputs_at_least_two_dimensional(monkeypatch):
    seen_dims = []
    original_linear = F.linear

    def _spy(input, weight, bias=None):
        seen_dims.append(input.dim())
        return original_linear(input, weight, bias)

    monkeypatch.setattr(F, 'linear', _spy)
    logits = _run_per_record_path()

    assert len(logits) == 2
    assert seen_dims, 'the spy never fired: the per-record path made no F.linear calls at all'
    assert min(seen_dims) >= 2, (
        f'nn.Linear received a {min(seen_dims)}-D input; DeepSpeed ZeRO-3 backward cannot handle anything '
        f'flatter than 2-D (input dims seen: {seen_dims})')


# --- the remote-trained slot name + the loader-rebuild export fallback -----------------------


def _jev_head():
    from swift.dev.model.decision_head import JevVerbalizerHead
    return JevVerbalizerHead(
        bias=[0.0] * 24,
        verbalizer_ids=list(range(100, 124)),
        ranges={
            'noul': (0, 2),
            'choice': (8, 24),
            'score': (2, 8)
        },
        temperatures={
            'noul': 1.0,
            'choice': 1.0,
            'score': 1.0
        },
    )


def test_load_pretrained_reads_twinkle_task_head_slot(tmp_path):
    """A remote-trained adapter carries only the task_head.safetensors slot export; load_pretrained
    must recognize it, strip the prefix, and restore the bias and non-persistent buffers."""
    from safetensors.torch import load_file, save_file
    head = _jev_head()
    trained_bias = torch.linspace(-1.0, 1.0, 24)
    slot = {
        'task_head.bias': trained_bias.clone(),
        'task_head.verbalizer_ids': torch.arange(200, 224),
        'task_head.ranges': torch.tensor([[0, 2], [8, 24], [2, 8]]),
        'task_head.head_temperature': torch.tensor(2.0),
        'task_head.temperatures': torch.tensor([1.0, 0.5, 3.0]),
    }
    save_file(slot, str(tmp_path / 'task_head.safetensors'))
    assert head.load_pretrained(str(tmp_path)) is True
    assert torch.equal(head.bias.detach(), trained_bias)
    assert head.verbalizer_ids.tolist() == list(range(200, 224))
    assert float(head.head_temperature) == 2.0
    assert head.temperatures.tolist() == [1.0, 0.5, 3.0]


def test_task_head_slot_wins_over_scoring_head_sidecar(tmp_path):
    """When both files exist the adapter's ``task_head.safetensors`` slot export is authoritative
    over any sidecar ``scoring_head.safetensors`` (which may come from an untrained inner base head)."""
    from safetensors.torch import save_file
    head = _jev_head()
    trained = torch.full((24, ), 7.0)
    save_file({'bias': torch.zeros(24)}, str(tmp_path / 'scoring_head.safetensors'))
    save_file({'task_head.bias': trained}, str(tmp_path / 'task_head.safetensors'))
    assert head.load_pretrained(str(tmp_path)) is True
    assert torch.equal(head.bias.detach(), trained)


def test_export_fallback_rebuilds_via_loader_when_no_artifacts(tmp_path, monkeypatch):
    """With no meta/factory artifacts, export must fall back to the family loader's build_task_head
    and overlay the trained slot, writing a scoring_head sidecar with the TRAINED bias."""
    import torch.nn as nn
    from safetensors.torch import load_file, save_file

    from swift.dev.model import decision_head as dh

    # A minimal tokenizer stand-in: every verbalizer label resolves to one id (no network/model).
    class _Tok:
        unk_token_id = 0

        def encode(self, text, add_special_tokens=False):
            return [abs(hash(text)) % 1000 + 1]

    monkeypatch.setattr('transformers.AutoTokenizer.from_pretrained', lambda *a, **k: _Tok())

    adapter = tmp_path / 'adapter'
    adapter.mkdir()
    trained_bias = torch.linspace(-2.0, 2.0, 24)
    save_file(
        {
            'task_head.bias': trained_bias.clone(),
            'task_head.verbalizer_ids': torch.arange(100, 124),
            'task_head.ranges': torch.tensor([[0, 2], [8, 24], [2, 8]]),
            'task_head.head_temperature': torch.tensor(1.0),
            'task_head.temperatures': torch.tensor([1.0, 1.0, 1.0])
        }, str(adapter / 'task_head.safetensors'))

    class _Meta:
        model_type = 'generic_decision'
        task_type = 'decision'

    class _Model(nn.Module):

        def __init__(self):
            super().__init__()
            self.scoring_head = _jev_head()
            self.model_meta = _Meta()
            self.config = None

    model = _Model()
    out = tmp_path / 'merged'
    assert dh.export_merged_scoring_head(model, str(tmp_path / 'base'), [str(adapter)], str(out)) is True
    exported = load_file(str(out / dh.HEAD_EXPORT_SUBDIR / 'scoring_head.safetensors'))
    assert torch.equal(exported['bias'], trained_bias)


def test_load_pretrained_reads_unified_adapter_modules_to_save_keys(tmp_path):
    """Unified format: the decision head rides adapter_model.safetensors as
    base_model.model.scoring_head.<rel> modules_to_save keys (params + non-persistent buffers), with
    NO scoring_head.safetensors / task_head.safetensors weight sidecar. load_pretrained restores the
    trained bias and calibration buffers from the adapter keys."""
    from safetensors.torch import save_file
    head = _jev_head()
    trained_bias = torch.linspace(-1.0, 1.0, 24)
    adapter = {
        'base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight': torch.zeros(4, 16),
        'base_model.model.scoring_head.bias': trained_bias.clone(),
        'base_model.model.scoring_head.verbalizer_ids': torch.arange(200, 224),
        'base_model.model.scoring_head.ranges': torch.tensor([[0, 2], [8, 24], [2, 8]]),
        'base_model.model.scoring_head.head_temperature': torch.tensor(2.0),
        'base_model.model.scoring_head.temperatures': torch.tensor([1.0, 0.5, 3.0]),
    }
    save_file(adapter, str(tmp_path / 'adapter_model.safetensors'))
    assert head.load_pretrained(str(tmp_path)) is True
    assert torch.equal(head.bias.detach(), trained_bias)
    assert head.verbalizer_ids.tolist() == list(range(200, 224))
    assert float(head.head_temperature) == 2.0
    assert head.temperatures.tolist() == [1.0, 0.5, 3.0]


def test_canonical_sidecar_wins_over_unified_adapter_keys(tmp_path):
    """Transition priority: a canonical scoring_head.safetensors sidecar (local checkpoint) remains
    authoritative when present; the unified adapter keys are the no-sidecar source."""
    from safetensors.torch import save_file
    head = _jev_head()
    canonical = torch.full((24, ), 7.0)
    save_file({'bias': canonical}, str(tmp_path / 'scoring_head.safetensors'))
    save_file({'base_model.model.scoring_head.bias': torch.zeros(24)}, str(tmp_path / 'adapter_model.safetensors'))
    assert head.load_pretrained(str(tmp_path)) is True
    assert torch.equal(head.bias.detach(), canonical)
