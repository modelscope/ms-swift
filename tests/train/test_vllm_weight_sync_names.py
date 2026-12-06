import importlib
import os
import shutil
import tempfile
import torch
import unittest

from swift.rlhf_trainers import utils as rlhf_utils

MODEL_SPECS = (('qwen3_5', 'qwen3_5', 'Qwen3_5Config', 'Qwen3_5ForConditionalGeneration'),
               ('qwen3_5_moe', 'qwen3_5_moe', 'Qwen3_5MoeConfig', 'Qwen3_5MoeForConditionalGeneration'),
               ('qwen3_5_text', 'qwen3_5', 'Qwen3_5TextConfig', 'Qwen3_5ForCausalLM'))

TINY_FIELDS = dict(
    num_hidden_layers=1,
    hidden_size=64,
    intermediate_size=128,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    vocab_size=128,
    num_experts=2,
    num_experts_per_tok=1,
    moe_intermediate_size=64,
    decoder_sparse_step=1,
    depth=1,
    out_hidden_size=64,
    spatial_merge_size=1)


def _shrink(config):
    for key, value in TINY_FIELDS.items():
        if hasattr(config, key):
            setattr(config, key, value)
    if hasattr(config, 'layer_types') and hasattr(config, 'num_hidden_layers'):
        config.layer_types = ['full_attention'] * config.num_hidden_layers
    for key in ('linear_key_head_dim', 'linear_value_head_dim', 'linear_num_key_heads', 'linear_num_value_heads',
                'linear_conv_kernel_dim'):
        if hasattr(config, key):
            setattr(config, key, 4 if 'head' in key else 2)
    for name in dir(config):
        if name.endswith('_config') and not name.startswith('_'):
            sub = getattr(config, name)
            if hasattr(sub, 'num_hidden_layers') or hasattr(sub, 'hidden_size'):
                _shrink(sub)


def _load_tiny(spec):
    _, module, config_name, class_name = spec
    try:
        config_mod = importlib.import_module(f'transformers.models.{module}.configuration_{module}')
        model_mod = importlib.import_module(f'transformers.models.{module}.modeling_{module}')
    except ImportError:
        return None, None
    config = getattr(config_mod, config_name)()
    _shrink(config)
    model_cls = getattr(model_mod, class_name)
    tmp_dir = tempfile.mkdtemp(prefix='swift_weight_sync_names_')
    model_cls(config).to(torch.float32).save_pretrained(tmp_dir, safe_serialization=True)
    return model_cls.from_pretrained(tmp_dir, dtype=torch.float32), tmp_dir


def _load_text_with_checkpoint_prefix():
    """Text-only model whose checkpoint really does need the qwen3_5_text PrefixChange."""
    try:
        config_mod = importlib.import_module('transformers.models.qwen3_5.configuration_qwen3_5')
        model_mod = importlib.import_module('transformers.models.qwen3_5.modeling_qwen3_5')
    except ImportError:
        return None, None, None
    from safetensors.torch import save_file
    config = config_mod.Qwen3_5TextConfig()
    _shrink(config)
    model_cls = model_mod.Qwen3_5ForCausalLM
    state = model_cls(config).to(torch.float32).state_dict()
    prefixed = {
        ('model.language_model.' + key[len('model.'):] if key.startswith('model.') else key): value
        for key, value in state.items()
    }
    tmp_dir = tempfile.mkdtemp(prefix='swift_weight_sync_prefix_')
    save_file({key: value.contiguous() for key, value in prefixed.items()}, os.path.join(tmp_dir, 'model.safetensors'))
    config.save_pretrained(tmp_dir)
    return model_cls.from_pretrained(tmp_dir, dtype=torch.float32), set(prefixed), tmp_dir


class TestWeightSyncNameRevert(unittest.TestCase):
    """Reverting runtime names to checkpoint names must not invent names for Qwen3.5 models."""

    @classmethod
    def setUpClass(cls):
        cls.models = {}
        for spec in MODEL_SPECS:
            model, tmp_dir = _load_tiny(spec)
            if model is not None:
                cls.models[spec[0]] = model
                cls.addClassCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)
        if not cls.models:
            raise unittest.SkipTest('transformers has no qwen3_5 module')
        if not all(hasattr(model, '_weight_conversions') for model in cls.models.values()):
            raise unittest.SkipTest('transformers does not attach _weight_conversions')
        cls.prefixed_model, cls.prefixed_keys, tmp_dir = _load_text_with_checkpoint_prefix()
        if tmp_dir is not None:
            cls.addClassCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)

    def setUp(self):
        self._reset_cache()

    def tearDown(self):
        self._reset_cache()

    def _reset_cache(self):
        rlhf_utils._cached_reverse_renamings = None

    def _revert(self, model, state_dict):
        self._reset_cache()
        return rlhf_utils.revert_runtime_names_to_checkpoint(model, state_dict)

    def test_revert_keeps_every_key(self):
        for name, model in self.models.items():
            with self.subTest(model=name):
                state_dict = model.state_dict()
                self.assertEqual(set(self._revert(model, state_dict)), set(state_dict))

    def test_vision_tower_keys_are_not_prefixed(self):
        covered = 0
        for name, model in self.models.items():
            state_dict = model.state_dict()
            visual = [key for key in state_dict if key.startswith('model.visual.')]
            if not visual:
                continue
            covered += 1
            with self.subTest(model=name):
                reverted = self._revert(model, state_dict)
                for key in visual:
                    self.assertIn(key, reverted)
                self.assertFalse([key for key in reverted if 'language_model.visual' in key])
        self.assertTrue(covered, 'no multimodal model was covered')

    def test_text_only_keys_are_not_prefixed(self):
        model = self.models.get('qwen3_5_text')
        if model is None:
            self.skipTest('transformers has no qwen3_5 text-only class')
        state_dict = model.state_dict()
        reverted = self._revert(model, state_dict)
        self.assertFalse([key for key in reverted if key.startswith('model.language_model.')])

    def test_attached_conversions_are_authoritative(self):
        for name, model in self.models.items():
            with self.subTest(model=name):
                self._reset_cache()
                self.assertIsNotNone(model._weight_conversions)
                self.assertIsNone(rlhf_utils._build_reverse_renamings(model))

    def test_fallback_still_applies_without_attached_conversions(self):
        for name, model in self.models.items():
            with self.subTest(model=name):
                self._reset_cache()
                attached = model._weight_conversions
                try:
                    model._weight_conversions = None
                    self.assertIsNotNone(rlhf_utils._build_reverse_renamings(model))
                finally:
                    model._weight_conversions = attached

    def test_genuine_prefix_change_is_still_reverted(self):
        if self.prefixed_model is None:
            self.skipTest('transformers has no qwen3_5 text-only class')
        model = self.prefixed_model
        self.assertTrue(model._weight_conversions)
        reverted = self._revert(model, model.state_dict())
        self.assertEqual(set(reverted), self.prefixed_keys)


if __name__ == '__main__':
    unittest.main()
