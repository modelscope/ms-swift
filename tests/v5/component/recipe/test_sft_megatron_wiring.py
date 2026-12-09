# Copyright (c) ModelScope Contributors. All rights reserved.
"""The task_forward SFT recipes must thread the Megatron/MoE configs (inside one RecipeConfigs)
through to assembly and the loop; CPU-only, the stages are captured, never executed."""
import pytest
from importlib import import_module
from types import SimpleNamespace

from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, MegatronConfig, ModelConfig,
                              MoEConfig, TemplateConfig, TrainConfig)

# The package __init__ re-exports the run_sft FUNCTION, shadowing the same-named submodule attr;
# import_module resolves the real module from sys.modules.
mod = import_module('swift.dev.recipe.sft.run_sft')


def _configs(task_type, **model_kw):
    return {
        'model_config': ModelConfig(model='m', task_type=task_type, **model_kw),
        'template_config': TemplateConfig(),
        'dataset_config': DatasetConfig(dataset=['d']),
        'train_config': TrainConfig(),
        'distributed_config': DistributedConfig(backend='megatron'),
        'checkpoint_config': CheckpointConfig(),
    }


@pytest.mark.parametrize('recipe,task_type,model_kw', [
    ('run_embedding', 'embedding', {}),
    ('run_reranker', 'reranker', {}),
    ('run_seq_cls', 'seq_cls', {
        'problem_type': 'single_label_classification',
        'num_labels': 3
    }),
])
def test_recipe_threads_megatron_configs(monkeypatch, recipe, task_type, model_kw):
    mc, mo = MegatronConfig(), MoEConfig()
    seen = {}

    def fake_build(configs, **kwargs):
        seen['build_configs'] = configs
        return SimpleNamespace(forward_task=task_type)

    def fake_loop(cluster, configs, **kwargs):
        seen['loop_configs'] = configs
        return []

    monkeypatch.setattr(mod, 'build_offline_objects', fake_build)
    monkeypatch.setattr(mod, 'run_supervised', fake_loop)
    getattr(mod, recipe)(**_configs(task_type, **model_kw), megatron_config=mc, moe_config=mo)
    assert seen['build_configs'].megatron is mc
    assert seen['build_configs'].moe is mo
    # The loop reads manual_gc and friends off the SAME RecipeConfigs it is handed.
    assert seen['loop_configs'] is seen['build_configs']
    assert seen['loop_configs'].megatron is mc


@pytest.mark.parametrize('recipe,task_type,model_kw', [
    ('run_embedding', 'embedding', {}),
    ('run_reranker', 'reranker', {}),
    ('run_seq_cls', 'seq_cls', {
        'problem_type': 'single_label_classification',
        'num_labels': 3
    }),
])
def test_recipe_defaults_keep_the_hf_path_none(monkeypatch, recipe, task_type, model_kw):
    seen = {}

    def fake_build(configs, **kwargs):
        seen['build_configs'] = configs
        return SimpleNamespace(forward_task=task_type)

    def fake_loop(cluster, configs, **kwargs):
        seen['loop_configs'] = configs
        return []

    monkeypatch.setattr(mod, 'build_offline_objects', fake_build)
    monkeypatch.setattr(mod, 'run_supervised', fake_loop)
    getattr(mod, recipe)(**_configs(task_type, **model_kw))
    assert seen['build_configs'].megatron is None
    assert seen['build_configs'].moe is None
    assert seen['loop_configs'] is seen['build_configs']
    assert seen['loop_configs'].megatron is None
