# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import pytest
import tempfile
import torch
import transformers
import unittest
from packaging.version import Version
from pathlib import Path
from transformers.utils import is_flash_attn_2_available

from swift.dev.model.decision_head import StartLuxInstantHead, StartLuxLetterHead
from swift.dev.model.loader.decision import StartLuxInstantLoader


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
