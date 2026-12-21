# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
from types import SimpleNamespace

from swift.dev.model.loader._mask_compat import compat_mask_imports


def test_local_mask_aliases_and_idempotence():

    def current(*, inputs_embeds, past_key_values):
        return inputs_embeds, past_key_values

    module = SimpleNamespace(create_causal_mask=current, create_sliding_window_causal_mask=current)
    compat_mask_imports(module)
    wrapped = module.create_causal_mask
    compat_mask_imports(module)
    assert module.create_causal_mask is wrapped
    for func in (wrapped, module.create_sliding_window_causal_mask):
        assert func(input_embeds=1, cache_position=2, past_key_values=3) == (1, 3)
        assert func(inputs_embeds=4, past_key_values=5) == (4, 5)
        with pytest.raises(TypeError, match='Ambiguous'):
            func(input_embeds=1, inputs_embeds=2, past_key_values=3)
    with pytest.raises(TypeError):
        current(input_embeds=1, past_key_values=2)


def test_preserve_cache_when_supported():

    def legacy(input_embeds, cache_position):
        return input_embeds + cache_position

    def intermediate(inputs_embeds, cache_position):
        return inputs_embeds + cache_position

    module = SimpleNamespace(create_causal_mask=legacy, create_sliding_window_causal_mask=intermediate)
    compat_mask_imports(module)
    assert module.create_causal_mask is legacy
    assert module.create_sliding_window_causal_mask(input_embeds=2, cache_position=3) == 5


def test_talker_cached_positions(monkeypatch):
    import torch
    from transformers.generation import GenerationMixin

    from swift.dev.model.loader.qwen import Qwen3TTSLoader

    def prepare(self, input_ids, inputs_embeds=None, **kwargs):
        return dict(
            input_ids=input_ids[:, -1:] if inputs_embeds is None else None, inputs_embeds=inputs_embeds, **kwargs)

    monkeypatch.setattr(GenerationMixin, 'prepare_inputs_for_generation', prepare)

    class Talker(GenerationMixin):

        def forward(self, cache_position=None):
            pass

    Qwen3TTSLoader.compat_talker_cache_position(Talker)
    wrapped = Talker.prepare_inputs_for_generation
    Qwen3TTSLoader.compat_talker_cache_position(Talker)
    assert Talker.prepare_inputs_for_generation is wrapped
    assert GenerationMixin.prepare_inputs_for_generation is prepare
    ids = torch.arange(17).view(1, 17)
    cache = SimpleNamespace(get_seq_length=lambda: 16)
    call = Talker().prepare_inputs_for_generation
    assert 'cache_position' not in call(ids, inputs_embeds=torch.zeros(1, 16, 8), past_key_values=cache)
    assert 'cache_position' not in call(ids)
    assert call(ids, past_key_values=cache)['cache_position'].tolist() == [16]
    position = torch.tensor([5])
    assert call(ids, past_key_values=cache, cache_position=position)['cache_position'] is position


def test_custom_generation_preparer_is_untouched():
    from swift.dev.model.loader.qwen import Qwen3TTSLoader

    class Talker:

        def prepare_inputs_for_generation(self, *args, **kwargs):
            return kwargs

        def forward(self, cache_position=None):
            pass

    original = Talker.prepare_inputs_for_generation
    Qwen3TTSLoader.compat_talker_cache_position(Talker)
    assert Talker.prepare_inputs_for_generation is original


def test_spark_local_mask_wrapper(monkeypatch):
    import sys
    from transformers import dynamic_module_utils

    from swift.dev.model.loader.spark import Spark2_5Loader

    class Spark:
        _tied_weights_keys = []

    Spark.__module__ = '_test_modeling_spark'
    module = SimpleNamespace(create_sliding_window_causal_mask=lambda inputs_embeds: inputs_embeds)
    monkeypatch.setitem(sys.modules, Spark.__module__, module)
    monkeypatch.setattr(dynamic_module_utils, 'get_class_from_dynamic_module', lambda *args: Spark)
    Spark2_5Loader._patch_remote_code('unused')
    assert module.create_sliding_window_causal_mask(input_embeds=1, cache_position=2) == 1
    assert Spark._tied_weights_keys == {'lm_head.weight': 'model.embedding.weight'}
