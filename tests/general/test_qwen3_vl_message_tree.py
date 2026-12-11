# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import pytest
import torch
from importlib import import_module
from types import SimpleNamespace

from swift.template.message_tree import merge_message_branches, message_tree_attention_mask


@pytest.mark.parametrize('streaming', [False, True])
@pytest.mark.parametrize('grouped', [False, True])
def test_message_tree_jsonl_requires_template_opt_in(tmp_path, streaming, grouped):
    from swift.arguments import SftArguments

    first = [{'role': 'user', 'content': '<image> First question'}, {'role': 'assistant', 'content': 'First answer'}]
    second = [{'role': 'user', 'content': '<image> Second question'}, {'role': 'assistant', 'content': 'Second answer'}]
    row = {'images': ['fixture.jpg'], 'message_lists': [first, second]}
    if not grouped:
        row['messages'] = first
    path = tmp_path / 'data.jsonl'
    path.write_text(json.dumps(row) + '\n', encoding='utf-8')

    args = object.__new__(SftArguments)
    args.template = 'qwen3_vl_message_tree' if grouped else 'qwen3_vl'
    args.dataset = [str(path)]
    args.val_dataset = []
    args.streaming = streaming
    args.strict = True
    train, _ = args.load_dataset()

    rows = list(train)
    assert len(rows) == 1
    assert rows[0]['images'][0]['path'] == 'fixture.jpg'
    if grouped:
        assert rows[0]['message_lists'] == [first, second]
    else:
        assert rows[0]['messages'] == first
        assert 'message_lists' not in rows[0]


def _branch(tokens, labels, pixels=None):
    return {
        'input_ids': tokens,
        'labels': labels,
        'mm_token_type_ids': torch.tensor([0, 1, 0, 0, 0]),
        'image_grid_thw': torch.tensor([[1, 2, 2]]),
        'pixel_values': torch.zeros(4, 4) if pixels is None else pixels,
    }


def test_shared_prefix_keeps_predictor_and_eos():
    rows = [_branch([3, 4, 5, a, 9], [-100, -100, -100, a, 9]) for a in (7, 8)]
    merged = merge_message_branches(rows)
    assert merged['input_ids'] == [3, 4, 5, 7, 9, 5, 8, 9]
    assert merged['labels'] == [-100, -100, -100, 7, 9, -100, 8, 9]
    assert merged['message_tree_lengths'] == [2, 3, 3]
    assert merged['mm_token_type_ids'].tolist() == [0, 1, 0, 0, 0, 0, 0, 0]


def test_unequal_media_is_rejected():
    first = _branch([3, 4, 5, 7, 9], [-100, -100, -100, 7, 9])
    second = _branch([3, 4, 5, 8, 9], [-100, -100, -100, 8, 9], torch.ones(4, 4))
    with pytest.raises(ValueError, match='identical preprocessed images'):
        merge_message_branches([first, second])


def test_tree_mask_isolates_branches_and_padding():
    mask = message_tree_attention_mask(torch.tensor([[0, 0, 1, 1, 2, 2, -1]]))[0, 0]
    assert mask.nonzero().tolist() == [
        [0, 0],
        [1, 0],
        [1, 1],
        [2, 0],
        [2, 1],
        [2, 2],
        [3, 0],
        [3, 1],
        [3, 2],
        [3, 3],
        [4, 0],
        [4, 1],
        [4, 4],
        [5, 0],
        [5, 1],
        [5, 4],
        [5, 5],
        [6, 6],
    ]


def test_collator_restores_each_branch_positions(monkeypatch):
    from swift.template.base import Template
    from swift.template.templates.qwen import Qwen3VLMessageTreeTemplate

    rows = [_branch([3, 4, 5, a, 9], [-100, -100, -100, a, 9]) for a in (7, 8)]
    merged = merge_message_branches(rows)

    def collate(self, batch, padding_to=None):
        grid = batch[0].pop('image_grid_thw')
        return {'input_ids': torch.tensor([batch[0]['input_ids']]), 'image_grid_thw': grid}

    def rope(ids, types, image_grid_thw):
        assert types.tolist() == [[0, 1, 0, 0, 0]]
        assert image_grid_thw.tolist() == [[1, 2, 2]]
        return torch.arange(ids.shape[-1]).expand(3, 1, -1), None

    monkeypatch.setattr(Template, '_data_collator', collate)
    template = object.__new__(Qwen3VLMessageTreeTemplate)
    monkeypatch.setattr(template, '_get_get_rope_index', lambda: rope)
    result = template._data_collator([merged])
    assert result['position_ids'][:, 0].tolist() == [[0, 1, 2, 3, 4, 2, 3, 4]] * 3
    assert result['message_tree_branch_ids'].tolist() == [[0, 0, 1, 1, 1, 2, 2, 2]]


def _make_template(template_cls, model):
    template = object.__new__(template_cls)
    template.mode = 'train'
    template.padding_side = 'right'
    template.use_megatron = False
    template.sequence_parallel_size = 1
    template.packing = False
    template.padding_free = False
    template.processor = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0))
    template.model = model
    template.model_info = SimpleNamespace(config=model.config)
    template.task_type = 'causal_lm'
    template.truncation_strategy = 'raise'
    template.max_length = 128
    return template


def _tiny_qwen3_vl():
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    config = Qwen3VLConfig(
        image_token_id=61,
        video_token_id=62,
        vision_start_token_id=60,
        vision_end_token_id=59,
        vision_config=dict(
            depth=3,
            hidden_size=32,
            intermediate_size=64,
            num_heads=4,
            patch_size=2,
            temporal_patch_size=2,
            spatial_merge_size=2,
            out_hidden_size=32,
            num_position_embeddings=16,
            deepstack_visual_indexes=[0, 1, 2]),
        text_config=dict(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            attention_dropout=0.,
            rope_parameters=dict(rope_type='default', rope_theta=10000., mrope_section=[3, 3, 2])))
    config._attn_implementation = 'sdpa'
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7932)
        model = Qwen3VLForConditionalGeneration(config).train()
    model.model.visual.requires_grad_(False)
    model.model_info = SimpleNamespace(is_moe_model=False)
    return model


def _unequal_groups(weighted=False):
    generator = torch.Generator().manual_seed(3972)
    groups = []
    for width, prompt_lengths, answer_lengths in ((4, (1, 4), (2, 4)), (2, (7, 2, 3), (2, 5, 3))):
        grid = torch.tensor([[1, 4, width]])
        pixels = torch.randn(4 * width, 24, generator=generator)
        prefix = [10, 60, *([61] * width), 59, 11]
        group = []
        for index, (question_length, answer_length) in enumerate(zip(prompt_lengths, answer_lengths)):
            prompt = prefix + [12 + index] * question_length + [18, 19]
            answer = list(range(21 + index, 20 + index + answer_length)) + [58]
            labels = [-100] * len(prompt) + answer
            row = {
                'input_ids': prompt + answer,
                'labels': labels,
                'mm_token_type_ids': torch.tensor([int(x == 61) for x in prompt + answer]),
                'pixel_values': pixels,
                'image_grid_thw': grid,
            }
            if weighted:
                row['loss_scale'] = [0.] * len(prompt) + [0.25, *([1.5] * (answer_length - 1))]
            group.append(row)
        groups.append(group)
    return groups


def _trainer_loss(model, template, inputs, denominator, keep):
    from swift.trainers.mixin import SwiftMixin
    from swift.trainers.seq2seq_trainer import Seq2SeqTrainer

    stub = SimpleNamespace(
        template=template,
        model=model,
        label_smoother=None,
        model_accepts_loss_kwargs=True,
        accelerator=SimpleNamespace(unwrap_model=lambda m: m, num_processes=1),
        args=SimpleNamespace(
            enable_dft_loss=False,
            enable_channel_loss=False,
            use_liger_kernel=False,
            average_tokens_across_devices=False,
            tuner_backend='peft',
            router_aux_loss_coef=None),
        _compute_acc=lambda *args, **kwargs: None)
    if keep:
        SwiftMixin.prepare_logits_to_keep(stub, inputs)
    labels = inputs['labels'][:, 1:].clone()
    loss, outputs = Seq2SeqTrainer.compute_loss(stub, model, inputs, True, denominator)
    logits = outputs.logits[:, :-1][labels != -100].float()
    return loss, logits, labels[labels != -100]


@pytest.mark.parametrize('accumulate, weighted, keep', [
    (False, False, False),
    (True, False, True),
    (True, True, True),
])
def test_fp32_native_trainer_logits_loss_and_gradients(accumulate, weighted, keep):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers import Trainer

    from swift.template.base import Template
    from swift.template.templates.qwen import Qwen3VLMessageTreeTemplate, Qwen3VLTemplate

    model = _tiny_qwen3_vl()
    groups = _unequal_groups(weighted)
    counts = [sum(label != -100 for row in group for label in row['labels']) for group in groups]
    assert counts == [6, 10]
    expected_count = sum(counts)
    independent = _make_template(Qwen3VLTemplate, model)
    tree = _make_template(Qwen3VLMessageTreeTemplate, model)
    counter = SimpleNamespace(
        accelerator=SimpleNamespace(parallelism_config=None),
        model_accepts_loss_kwargs=True,
        compute_loss_func=None,
        _loss_shifts_labels=True,
        args=SimpleNamespace(average_tokens_across_devices=False, n_gpu=0),
        get_tp_size=lambda: 1,
        get_cp_size=lambda: 1,
        get_sp_size=lambda: 1)

    def run(template, grouped):
        model.zero_grad(set_to_none=True)
        batches = [[merge_message_branches(group) for group in groups]] if grouped else [sum(groups, [])]
        if grouped and accumulate:
            batches = [[row] for row in batches[0]]
        scores, targets, loss_value = [], [], 0.
        collated = []
        for rows in batches:
            if grouped:
                inputs = template._data_collator(rows)
                if not accumulate:
                    assert (inputs['message_tree_branch_ids'] < 0).any()
            else:
                inputs = Template._data_collator(template, [row.copy() for row in rows])
                inputs['position_ids'] = template._get_position_ids(inputs)['position_ids'][1:]
            collated.append(inputs)
        denominator = Trainer._get_num_items_in_batch(counter, collated, torch.device('cpu'))
        assert denominator == expected_count
        for inputs in collated:
            with sdpa_kernel(SDPBackend.MATH):
                loss, logits, labels = _trainer_loss(model, template, inputs, denominator, keep)
                loss.backward()
            scores.append(logits.detach())
            targets.append(labels.detach())
            loss_value += loss.detach()
        return loss_value, torch.cat(scores), torch.cat(targets), {
            name: p.grad.clone()
            for name, p in model.named_parameters() if p.grad is not None
        }

    baseline = run(independent, False)
    actual = run(tree, True)
    torch.testing.assert_close(actual[0], baseline[0], atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(actual[1], baseline[1], atol=2e-6, rtol=2e-5)
    assert torch.equal(actual[2], baseline[2])
    assert len(actual[2]) == expected_count and actual[3].keys() == baseline[3].keys()
    expected = torch.nn.functional.cross_entropy(baseline[1], baseline[2], reduction='none')
    if weighted:
        weights = [
            weight for group in groups for row in group for label, weight in zip(row['labels'], row['loss_scale'])
            if label != -100
        ]
        expected = expected * torch.tensor(weights)
    torch.testing.assert_close(actual[0], expected.sum() / expected_count, atol=2e-6, rtol=2e-5)
    assert actual[3] and not any(name.startswith('model.visual') for name in actual[3])
    for name, grad in actual[3].items():
        torch.testing.assert_close(grad, baseline[3][name], atol=2e-6, rtol=2e-5, msg=name)


def test_message_tree_loss_forwards_through_wrapped_model(monkeypatch):
    from accelerate.utils import extract_model_from_parallel

    from swift.template.templates.qwen import Qwen3VLMessageTreeTemplate

    model = _tiny_qwen3_vl()
    template = _make_template(Qwen3VLMessageTreeTemplate, model)
    inputs = template._data_collator([merge_message_branches(_unequal_groups()[0])])
    data_parallel = import_module('torch.nn.parallel.data_parallel')
    with monkeypatch.context() as patch:
        patch.setattr(data_parallel, '_get_available_device_type', lambda: None)
        wrapped = torch.nn.DataParallel(model)
    trainer = SimpleNamespace(accelerator=SimpleNamespace(unwrap_model=extract_model_from_parallel))
    forwards = []
    with wrapped.register_forward_hook(lambda module, args, output: forwards.append(module)):
        result = template.compute_sft_loss(wrapped, inputs, trainer=trainer)
    assert forwards == [wrapped]
    assert result.loss.isfinite()


def test_trainable_vision_or_deepstack_is_rejected():
    from swift.template.templates.qwen import Qwen3VLMessageTreeTemplate

    model = _tiny_qwen3_vl()
    template = _make_template(Qwen3VLMessageTreeTemplate, model)
    for module in (model.model.visual.patch_embed, model.model.visual.deepstack_merger_list):
        module.requires_grad_(True)
        with pytest.raises(ValueError, match='vision tower and its projectors'):
            template.compute_sft_loss(model, {'message_tree_branch_ids': torch.ones(1, 4)})
        module.requires_grad_(False)


def test_overlength_never_truncates_a_tree(monkeypatch):
    from swift.template.base import MaxLengthError, Template
    from swift.template.templates.qwen import Qwen3VLMessageTreeTemplate

    model = _tiny_qwen3_vl()
    template = _make_template(Qwen3VLMessageTreeTemplate, model)
    template._processor_inited = True
    template.remove_unused_columns = True
    monkeypatch.setattr(Template, '_preprocess_inputs', lambda *args: None)
    group = _unequal_groups()[0]
    monkeypatch.setattr(Template, '_encode_for_mode',
                        lambda self, inputs: group[int(inputs.messages[0]['content'])].copy())
    raw = {
        'images': ['fixture.jpg'],
        'message_lists': [[{
            'role': 'user',
            'content': str(i)
        }, {
            'role': 'assistant',
            'content': 'answer'
        }] for i in range(2)],
    }
    expected_length = len(merge_message_branches(group)['input_ids'])
    template.max_length = expected_length
    assert template.encode(raw, return_length=True)['lengths'] == [expected_length]
    template.max_length = expected_length - 1
    with pytest.raises(MaxLengthError, match='Message tree length'):
        template.encode(raw)
    template.max_length = min(len(row['input_ids']) for row in group) - 1
    with pytest.raises(MaxLengthError, match='Current length of row'):
        template.encode(raw)
    for strategy in ('left', 'right', 'split'):
        template.truncation_strategy = strategy
        with pytest.raises(ValueError, match='avoid truncating branches'):
            template.encode(raw)
