# Copyright (c) ModelScope Contributors. All rights reserved.
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch


class PrecisionAndShuffleTests(unittest.TestCase):
    def test_fp32_storage_preserves_configured_compute_precision(self):
        from swift.dev.builder import model as builder
        from swift.dev.config import DistributedConfig, ModelConfig
        from twinkle.model.transformers.strategy.native_fsdp import _build_mp_policy

        for dtype, mode, compute in (('bfloat16', 'bf16', torch.bfloat16),
                                     ('float16', 'fp16', torch.float16),
                                     ('float32', 'no', None)):
            for override in (None, 'float32'):
                with self.subTest(dtype=dtype, override=override), ExitStack() as stack:
                    config = ModelConfig(model='/unused', torch_dtype=dtype)
                    stack.enter_context(patch('swift.dev.utils.hub.safe_snapshot_download', side_effect=lambda x, **kw: x))
                    stack.enter_context(patch.object(builder, '_resolve_model_loader', return_value=None))
                    # build_model's no-loader fallback re-resolves model_type from the HF config, so
                    # the mock must supply it (the value is irrelevant; it only has to exist).
                    stack.enter_context(
                        patch.object(builder, '_build_hf_config', return_value=SimpleNamespace(model_type='qwen2')))
                    stack.enter_context(patch.object(builder, '_apply_ray_placement'))
                    stack.enter_context(patch('swift.dev.model.TransformersModel', side_effect=lambda **kw: kw))
                    result = builder.build_model(config, DistributedConfig(fsdp='fsdp2', mode='ray'),
                                                 torch_dtype=override)
                    self.assertEqual(result['dtype'], getattr(torch, override or dtype))
                    self.assertEqual(result['mixed_precision'], mode)
                    policy = _build_mp_policy(result['mixed_precision'])
                    self.assertEqual((policy.param_dtype, policy.reduce_dtype, policy.output_dtype),
                                     (compute, compute, compute))
                    self.assertEqual(config.torch_dtype, dtype)

    def test_prompt_order_and_tail_batch(self):
        from swift.dev.builder.dataset import build_prompt_dataloader
        from twinkle.data_format import user_data_get

        prompts = [{'messages': [{'role': 'user', 'content': str(i)}]} for i in range(17)]
        extras = [{'id': i} for i in range(17)]
        rows = [{**row, **extra} for row, extra in zip(prompts, extras)]

        def loader(shuffle):
            return build_prompt_dataloader(rows, seed=42, batch_size=4, shuffle=shuffle)

        def read(dl):
            batches = list(dl)
            self.assertEqual([len(batch) for batch in batches], [4, 4, 4, 4, 1])
            rows = [row for batch in batches for row in batch]
            # prompt_extras are packed into user_data (pack_user_data); the id rides user_data and
            # JSON-decodes back to the int.
            ids = [user_data_get(row['user_data'], 'id') for row in rows]
            self.assertTrue(all(row['messages'][0]['content'] == str(i) for row, i in zip(rows, ids)))
            return ids

        ordered = loader(False)
        self.assertEqual(read(ordered), list(range(17)))
        self.assertEqual(read(ordered), list(range(17)))
        shuffled, replay = loader(True), loader(True)
        first = read(shuffled)
        shuffled.set_epoch(1)
        second = read(shuffled)
        self.assertCountEqual(first, range(17))
        self.assertNotEqual(first, list(range(17)))
        self.assertNotEqual(first, second)
        self.assertEqual(first, read(replay))
        replay.set_epoch(1)
        self.assertEqual(second, read(replay))


    def test_prompt_shuffle_seed_controls_order(self):
        from swift.dev.builder.dataset import build_prompt_dataloader
        from twinkle.data_format import user_data_get

        prompts = [{'messages': [{'role': 'user', 'content': str(i)}]} for i in range(17)]
        extras = [{'id': i} for i in range(17)]
        rows = [{**row, **extra} for row, extra in zip(prompts, extras)]

        def order(seed):
            dl = build_prompt_dataloader(rows, seed=seed, batch_size=4, shuffle=True)
            # extras are packed into user_data; read the decoded id.
            return [user_data_get(row['user_data'], 'id') for batch in dl for row in batch]

        self.assertEqual(order(42), order(42))
        self.assertNotEqual(order(42), order(43))

    def test_recipe_prompt_dataloader_seed_source_is_data_seed(self):
        """The prompt shuffle must ride data_seed, not the run seed (a run seed leaking into data
        order confounds seed-vs-data reproducibility). AST guard on each recipe's
        build_prompt_dataloader call."""
        import ast
        from pathlib import Path

        recipes = {
            'policy': 'swift/dev/recipe/policy/run_policy.py',
            'rft': 'swift/dev/recipe/rft/run_rft.py',
            'distill': 'swift/dev/recipe/distill/run_distill.py',
        }
        # run_policy reads the dataset config off the single RecipeConfigs dataclass
        # (configs.dataset.data_seed); the other recipes name dataset_config directly.
        expected_seed = {
            'policy': 'configs.dataset.data_seed',
            'rft': 'dataset_config.data_seed',
            'distill': 'dataset_config.data_seed',
        }
        root = Path(__file__).resolve().parents[4]
        for name, rel in recipes.items():
            with self.subTest(recipe=name):
                tree = ast.parse((root / rel).read_text())
                calls = [node for node in ast.walk(tree)
                         if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                         and node.func.id == 'build_prompt_dataloader']
                self.assertEqual(len(calls), 1, f'{rel}: expected exactly one build_prompt_dataloader call')
                seed_kw = next((kw for kw in calls[0].keywords if kw.arg == 'seed'), None)
                self.assertIsNotNone(seed_kw, f'{rel}: build_prompt_dataloader call has no seed kwarg')
                self.assertEqual(ast.unparse(seed_kw.value), expected_seed[name],
                                 f'{rel}: prompt shuffle seed must be {expected_seed[name]}, '
                                 f'got {ast.unparse(seed_kw.value)}')


if __name__ == '__main__':
    unittest.main()
