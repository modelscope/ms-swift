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
from types import SimpleNamespace
from unittest.mock import patch

from swift.dev.model.decision_head import QUESTION_TYPES, StartLuxInstantHead, StartLuxLetterHead
from swift.dev.model.loader.decision import StartLuxInstantLoader


class StartLuxInstantTests(unittest.TestCase):

    def test_processor_chat_template(self):
        from swift.dev.model.loader.qwen import Qwen3_5Loader

        loader = StartLuxInstantLoader(None)
        for current, embedded, expected in [(None, 'inner', 'inner'), ('outer', 'inner', 'outer'), (None, None, None)]:
            processor = SimpleNamespace(chat_template=current, tokenizer=SimpleNamespace(chat_template=embedded))
            with patch.object(Qwen3_5Loader, 'process_tokenizer', return_value=processor):
                self.assertIs(loader.process_tokenizer(processor), processor)
            self.assertEqual(processor.chat_template, expected)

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
    @unittest.skipUnless(torch.cuda.is_available() and is_flash_attn_2_available(), 'Requires CUDA FlashAttention 2')
    def test_flash_instant_reads_future_tokens(self):
        self._check_attention('flash_attention_2', 'cuda', torch.bfloat16)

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
