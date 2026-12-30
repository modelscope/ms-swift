# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import os
import pytest
import tempfile
import torch
import transformers
import unittest
from packaging.version import Version
from pathlib import Path
from transformers.utils import is_flash_attn_2_available

from swift.dev.model.decision_head import QUESTION_TYPES, StartLuxInstantHead, StartLuxLetterHead
from swift.dev.model.loader.decision import StartLuxInstantLoader, StartLuxLoader


class StartLuxInstantTests(unittest.TestCase):

    def test_prompt_attention_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / 'decision_config.json').write_text(json.dumps({'letter_token_ids': list(range(26))}))
            with self.assertRaisesRegex(ValueError, 'config.json'):
                StartLuxInstantHead.from_pretrained(folder)
            for attention, head in [('causal', StartLuxInstantHead), ('bidirectional', StartLuxLetterHead)]:
                (path / 'config.json').write_text(json.dumps({'jev_prompt_attention': attention}))
                with self.assertRaisesRegex(ValueError, 'bidirectional'):
                    head.from_pretrained(folder)

    def test_rejects_megatron(self):
        loader = StartLuxInstantLoader(None)
        with self.assertRaisesRegex(NotImplementedError, 'Megatron'):
            loader.task_head_loader()
        with self.assertRaisesRegex(NotImplementedError, 'Megatron'):
            loader.build_task_head('', None, None)

    def test_instant_reads_future_tokens(self):
        self._check_attention('sdpa', 'cpu', torch.float32)

    @pytest.mark.slow
    @pytest.mark.accel(1)
    def test_flash_instant_reads_future_tokens(self):
        from swift.dev.config import ModelConfig
        from swift.dev.config.validate import _check_attn_impl_availability

        if not torch.accelerator.is_available():
            self.skipTest('Requires an accelerator')
        device = torch.accelerator.current_accelerator()
        for impl in ('flash_attention_2', 'flash_attention_3', 'flash_attention_4'):
            try:
                _check_attn_impl_availability(ModelConfig(attn_impl=impl))
            except (ImportError, ValueError):
                continue
            self._check_attention(impl, device, torch.bfloat16)
            return
        self.skipTest('Requires FlashAttention')

    @torch.inference_mode()
    def _check_attention(self, attn_impl, device, dtype):
        if Version(transformers.__version__) < Version('5.13'):
            self.skipTest('Requires Qwen3.5 per-layer masks')
        from transformers import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

        config = Qwen3_5TextConfig(
            vocab_size=128,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=64,
            layer_types=['full_attention'],
            dtype=dtype)
        model = torch.nn.Module()
        model.config = transformers.Qwen3_5Config(text_config=config, use_cache=True, attn_implementation=attn_impl)
        model.model = torch.nn.Module()
        lm = model.model.language_model = Qwen3_5TextModel(config).to(device=device, dtype=dtype).eval()
        self.assertEqual(lm.config._attn_implementation, attn_impl)
        StartLuxInstantLoader(None).attach_scoring_head(model, torch.nn.Identity())
        self.assertFalse(model.config.use_cache)
        self.assertFalse(lm.config.use_cache)
        ids = torch.tensor([[1, 2, 3, 0], [1, 2, 4, 5]], device=device)
        batch = lm(input_ids=ids, attention_mask=ids.ne(0)).last_hidden_state
        self.assertFalse(torch.allclose(batch[0, 0], batch[1, 0]))
        for i, length in enumerate((3, 4)):
            single = lm(input_ids=ids[i:i + 1, :length]).last_hidden_state
            torch.testing.assert_close(batch[i, :length], single[0])


def _tiny_startlux(loader):
    text = transformers.Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=64,
        layer_types=['full_attention'])
    vision = transformers.Qwen3_5VisionConfig(
        depth=1, hidden_size=64, intermediate_size=96, num_heads=1, out_hidden_size=64)
    config = transformers.Qwen3_5Config(text_config=text, vision_config=vision, attn_implementation='sdpa')
    model = transformers.Qwen3_5ForConditionalGeneration(config).eval()
    head = loader.head_cls([0.] * 26, list(range(26)), StartLuxLetterHead.DEFAULT_RANGES,
                           StartLuxLetterHead.DEFAULT_TEMPERATURES)
    loader(None).attach_scoring_head(model, head)
    return model


def test_startlux_adapter_readout():
    from copy import deepcopy
    from peft import LoraConfig, get_peft_model
    from twinkle.model.tasks import get_task_spec_obj
    from twinkle.model.transformers.strategy.native_fsdp import NativeFSDPStrategy

    from swift.dev.model import TransformersModel

    base = _tiny_startlux(StartLuxLoader)
    model = get_peft_model(base, LoraConfig(r=2, target_modules=['q_proj']), adapter_name='first')
    model.add_adapter('second', LoraConfig(r=2, target_modules=['q_proj']))
    model.eval()
    heads = {name: deepcopy(base.scoring_head) for name in ('first', 'second')}
    get_task_spec_obj('decision').attach_transformers(model, heads['first'])
    model.task_heads = heads
    worker = object.__new__(TransformersModel)
    torch.nn.Module.__init__(worker)
    worker.model = model
    worker.strategy = object.__new__(NativeFSDPStrategy)
    ids = torch.tensor([[1, 2, 3]])
    meta = dict(record_index=[0], counts=[1], seq_lens=[3], n_options=[2], kinds=[0])
    with torch.no_grad():
        base.scoring_head.bias[0] = 10
        for i, name in enumerate(heads):
            heads[name].bias[1 - i] = 20
            model.set_adapter(name)
            dense = model(input_ids=ids, use_cache=False).logits[:, -1].log_softmax(-1)
            outputs = worker._forward_with_task_readout(model, 'decision', dict(input_ids=ids, decision_meta=meta),
                                                        name)
            torch.testing.assert_close(outputs.logits, dense[:, :2] + heads[name].bias[:2])


@pytest.mark.parametrize('left', [True, False])
@pytest.mark.parametrize('loader', [StartLuxLoader, StartLuxInstantLoader])
def test_startlux_sparse_padded_projection(left, loader):
    if loader is StartLuxInstantLoader:
        pytest.importorskip('transformers', minversion='5.13.0')
    model = _tiny_startlux(loader)
    ids = torch.tensor([[0, 1, 2] if left else [1, 2, 0], [3, 4, 5]])
    # Match the scoring forward. Older Qwen3.5 caches expect a linear-attention layer in the model.
    inputs = dict(input_ids=ids, attention_mask=ids.ne(0).long(), use_cache=False)
    meta = dict(record_index=[0, 1], counts=[1, 1], seq_lens=[2, 3], left_padding=left, n_options=[2, 3], kinds=[0, 1])
    dense = model(**inputs).logits[[0, 1], [2 if left else 1, 2]].log_softmax(-1)
    projected = []
    model.lm_head.register_forward_pre_hook(lambda _, args: projected.append(args[0].numel() // 64))
    output = model(**inputs, decision_meta=meta)
    assert projected == [2]
    torch.testing.assert_close(output.logits[output.option_mask], torch.cat([dense[0, :2], dense[1, :3]]))
    weight = model.lm_head.weight
    actual = torch.autograd.grad(output.logits[:, 0].sum(), weight)[0]
    expected = torch.autograd.grad(dense[:, 0].sum(), weight)[0]
    torch.testing.assert_close(actual, expected)


@pytest.fixture(scope='module')
def instant_9b():
    model_dir = os.environ.get('SWIFT_TEST_STARTLUX_INSTANT_9B')
    if not model_dir:
        pytest.skip('Set SWIFT_TEST_STARTLUX_INSTANT_9B to the local StartLux-Decision-v1.1-9B-Instant checkpoint')
    if Version(transformers.__version__) < Version('5.13') or not is_flash_attn_2_available():
        pytest.skip('Requires transformers>=5.13 and FlashAttention 2')
    loader = StartLuxInstantLoader.from_model_dir(model_dir)
    config, processor = loader.prepare(model_dir, torch_dtype=torch.bfloat16, attn_implementation='flash_attention_2')
    model = loader.build_model(model_dir, config, processor, dtype=torch.bfloat16, device_map={'': 'cuda'})
    assert model.model.language_model.config._attn_implementation == 'flash_attention_2'
    return model.eval(), processor.tokenizer


# StartLuxLabs/StartLux-Decision@f081ff14, transformers 5.8.1, BF16. For each startlux.jsonl question:
# from_systemone -> messages -> plain_prompt -> TransformersBackend(bidirectional=True).readout(A..C).
_TICKET = 'Evidence:\n{"ticket": "I was charged twice for order #4411 and the app still shows it as unpaid."}\n\n'


@pytest.mark.slow
@pytest.mark.accel(1)
@pytest.mark.parametrize('prompt,kind,temperature,reference', [
    pytest.param(
        _TICKET + 'Question: Should this ticket be answered today?\nOptions:\nA) yes\nB) no',
        'noul',
        1.3396, [8.239943, 6.952155],
        id='urgent'),
    pytest.param(
        _TICKET
        + 'Question: How severe is the impact?\nOptions:\nA) 0: cosmetic\nB) 1: annoying\nC) 2: blocks the customer',
        'score',
        1.1374, [4.843410, 7.327842, 8.411956],
        id='severity'),
    pytest.param(
        'Evidence:\nA cafe raised the price of a latte from $4.00 to $5.00. '
        'Daily sales fell from 300 cups to 200 cups.\n\n'
        'Question: What happened to the cafe\'s daily latte revenue?\nOptions:\n'
        'A) up: Revenue increased\nB) same: Revenue unchanged\nC) down: Revenue decreased',
        'choice',
        1.1014, [6.439849, 6.826272, 8.074750],
        id='revenue'),
])
@torch.inference_mode()
def test_instant_official_logits(instant_9b, prompt, kind, temperature, reference):
    model, tokenizer = instant_9b
    system = 'Apply the criterion to the evidence. Choose exactly one listed option. Answer with its letter only.'
    messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = tokenizer(text, add_special_tokens=False, return_tensors='pt').to(model.device)
    logits = model(**inputs, logits_to_keep=1).logits[:, -1].float()
    expected = logits.new_tensor(reference)
    letters = tokenizer.convert_tokens_to_ids(list('ABC'[:len(reference)]))
    meta = {'kinds': [QUESTION_TYPES[kind]], 'n_options': [len(reference)]}
    scores = model.scoring_head.forward_readout(logits, meta).logits[0]
    # BF16/FA2 vs official FP32 letter projection: max error <0.08, causal controls >0.26 on every prompt.
    torch.testing.assert_close(logits[0, letters], expected, atol=0.1, rtol=0)
    # Remove the common full-vocabulary log-softmax offset before comparing calibrated option logits.
    torch.testing.assert_close(scores - scores[0], (expected - expected[0]) / temperature, atol=0.1, rtol=0)


@pytest.mark.slow
@pytest.mark.accel(1)
@torch.no_grad()
def test_instant_packed_projection(instant_9b):
    from twinkle.patch.gdn_padding_free import GatedDeltaNetPaddingFreePatch

    from swift.dev.processor import InputProcessor

    model, tokenizer = instant_9b
    prompts = [_TICKET, 'Which team handles billing?', 'Choose a category for this ticket.']
    rows = [tokenizer.encode(text, add_special_tokens=False) for text in prompts]
    # Independent forwards cannot share attention or recurrent state between records.
    independent = torch.cat(
        [model(input_ids=torch.tensor([row], device=model.device), logits_to_keep=1).logits[:, -1] for row in rows])
    GatedDeltaNetPaddingFreePatch()(model)
    lengths = [len(row) for row in rows]
    inputs = dict(
        input_ids=torch.tensor([sum(rows, [])], device=model.device),
        position_ids=torch.cat([torch.arange(n, device=model.device) for n in lengths])[None])
    processor = InputProcessor(padding_free=True)
    processor.prepare_gdn_padding_free_args([inputs],
                                            hf_config=model.config,
                                            gdn_padding_free_enabled=model._twinkle_gdn_padding_free_patched)
    meta = dict(packed_lengths=lengths, record_index=[0, 1, 2], counts=[1] * 3, kinds=[1] * 3, n_options=[3] * 3)
    expected = model.scoring_head.forward_readout(independent, meta)
    projected = []
    handle = model.lm_head.register_forward_pre_hook(lambda _, args: projected.append(args[0].shape[:-1]))
    try:
        actual = model(**inputs, decision_meta=meta)
    finally:
        handle.remove()
    assert projected == [(1, 3)]
    torch.testing.assert_close(actual.logits, expected.logits, atol=0.1, rtol=0)
