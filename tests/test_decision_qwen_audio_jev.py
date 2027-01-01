# Copyright (c) ModelScope Contributors. All rights reserved.
import gc
import importlib.util
import json
import tempfile
import torch
import unittest
from types import SimpleNamespace

from swift.loss import loss_map
from swift.model import MODEL_MAPPING
from swift.template import TEMPLATE_MAPPING


class TestQwenAudioJev(unittest.TestCase):
    model_type = 'qwen_audio_jev'

    def setUp(self):
        self.meta = MODEL_MAPPING[self.model_type]
        template_cls = TEMPLATE_MAPPING[self.meta.template].template_cls
        self.template = template_cls.__new__(template_cls)

    def test_registration_and_input_errors(self):
        self.assertEqual(self.meta.task_type, 'decision')
        self.assertEqual(self.meta.template, self.model_type)
        self.assertIn('mel_filters.npz', self.meta.additional_saved_files)
        self.assertIsNot(self.meta.loader, MODEL_MAPPING['jev'].loader)
        chosen = SimpleNamespace(chat_template_kwargs={'jev_request': '{"streaming": true}'}, extra_kwargs={})
        with self.assertRaisesRegex(ValueError, 'streaming'):
            self.template._decision_encode(SimpleNamespace(chosen=chosen))
        for invalid in ([1.], [0.7, 0.4], [-0.5, 1.5], [float('nan'), 0.]):
            with self.assertRaisesRegex(ValueError, 'target_probs'):
                self.template.data_collator([{'task': 'noul', 'width': 2, 'target_probs': invalid}])

    @unittest.skipUnless(importlib.util.find_spec('qwen_audio_jev'), 'requires the optional Qwen-Audio-Jev SDK')
    def test_mixed_batch_matches_sdk(self):
        from qwen_audio_jev.hf import JevConfig, JevForAudioDecision
        from qwen_audio_jev.training import supervised_loss

        config = JevConfig(
            variant='tiny',
            text_config=dict(
                vocab_size=64,
                hidden_size=16,
                num_hidden_layers=4,
                intermediate_size=32,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
                linear_key_head_dim=4,
                linear_value_head_dim=4,
                linear_num_key_heads=2,
                linear_num_value_heads=2,
                rope_parameters=dict(rope_type='default', rope_theta=10000, partial_rotary_factor=0.5)),
            audio_config=dict(
                input_size=8,
                encoder_dim=16,
                attention_heads=2,
                num_blocks=1,
                kernel_size=3,
                adaptor_ffn_dim=16,
                adaptor_attention_heads=2,
                adaptor_num_layers=0,
                conv_dim=12,
                intermediate_size=32,
                kv_heads=1,
                head_dim=8))
        features = dict(
            input_ids=torch.tensor([[1, 0, 0, 0, 0, 2, 3, 4]]),
            speech=[torch.randn(32, 8)],
            feature_beg=[1],
            fake_token_len=[2],
            decision_position=7)
        model = JevForAudioDecision(config).eval()
        with torch.no_grad():
            reference = model(**features)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        # The bound forward can keep memory-mapped checkpoint tensors alive until cyclic GC.
        self.addCleanup(gc.collect)
        model.save_pretrained(tmp.name)
        loader = self.meta.loader.__new__(self.meta.loader)
        model = loader.get_model(tmp.name, loader.get_config(tmp.name), None, {})
        model.jev_decision_head.requires_grad_(True)
        self.template._audio_processor = lambda request: features
        examples = [
            ({
                'task': 'choice',
                'criteria': {
                    'z': None,
                    'a': None,
                    'b': None
                }
            }, [0, 1, 0], 'a'),
            ({
                'task': 'noul'
            }, [0.75, 0.25], 0.25),
            ({
                'task': 'score',
                'criteria': ['low', 'mid', 'high']
            }, [0., 0.5, 0.5], 1.5),
        ]
        rows, expected = [], []
        for request, probs, target in examples:
            chosen = SimpleNamespace(
                chat_template_kwargs={'jev_request': json.dumps(request)}, extra_kwargs={'target_probs': probs})
            rows.append(self.template._decision_encode(SimpleNamespace(chosen=chosen)))
            native = getattr(reference, request['task'] + '_logits')
            expected.append(supervised_loss(native, request, target))
        batch = self.template.data_collator(rows)
        outputs = model(records=batch['records'])
        self.assertEqual(outputs.option_mask.tolist(), [[True, True, True], [True, True, False], [True, True, True]])
        self.assertEqual(outputs.kinds.tolist(), [1, 0, 2])
        loss = loss_map['scoring'](None, None)(outputs, batch['labels'])
        torch.testing.assert_close(loss, torch.stack(expected).mean())
        loss.backward()
        for name, parameter in model.named_parameters():
            if name.startswith('jev_decision_head.'):
                self.assertTrue(torch.isfinite(parameter.grad).all())
            else:
                self.assertIsNone(parameter.grad)
