# Copyright (c) ModelScope Contributors. All rights reserved.
import unittest

from swift.model import get_matched_model_meta
from swift.template import TEMPLATE_MAPPING


def _template_name(hf_model_id):
    meta = get_matched_model_meta(hf_model_id)
    return next(g.template or meta.template for g in meta.model_groups for m in g.models
                if m.hf_model_id == hf_model_id)


class TestQwen3_5ThinkingDefaults(unittest.TestCase):
    """Qwen3.5-0.8B/2B default to non-thinking, matching their own chat template.

    The larger Qwen3.5 models default to thinking. See issue #10877.
    """

    def test_small_models_default_non_thinking(self):
        for model_id in ('Qwen/Qwen3.5-0.8B', 'Qwen/Qwen3.5-0.8B-Base', 'Qwen/Qwen3.5-2B', 'Qwen/Qwen3.5-2B-Base'):
            with self.subTest(model=model_id):
                name = _template_name(model_id)
                self.assertIs(TEMPLATE_MAPPING[name].default_enable_thinking, False, name)

    def test_large_models_default_thinking(self):
        for model_id in ('Qwen/Qwen3.5-4B', 'Qwen/Qwen3.5-9B', 'Qwen/Qwen3.5-27B'):
            with self.subTest(model=model_id):
                name = _template_name(model_id)
                self.assertIs(TEMPLATE_MAPPING[name].default_enable_thinking, True, name)


if __name__ == '__main__':
    unittest.main()
