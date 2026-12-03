# Copyright (c) ModelScope Contributors. All rights reserved.
"""F14 (gap_20261129) — 15-F-5 (U5b:18), 20-D-2 / R-3 / R-16 (U5b:28), 15-D-3 (U5b:26), PR tier.

15-F-5  ``policy_group_requests``: one ``prm_<i>`` group per PRM MODEL and one ``reward_<i>`` per
        ORM model; rule/plugin channels get NO device group (``split_channel`` semantics).
20-D-2  ``_supervised_micro_kwargs(task)``: embedding/decision forwards carry NO micro_batch_size
        (the task registry declares them non-micro_batchable); causal_lm carries the given value.
R-3     ``_WHOLE_BATCH_EVAL_TASKS == {non-micro_batchable tasks} | {reranker, generative_reranker}``
        and ``_Evaluation(forward_task='embedding').micro_batch_size is None``.
R-16    ``SentenceTransformerModel._reject_micro_batching``: a non-default micro option raises
        'cannot micro-batch'; defaults pass (the recipe forwards them verbatim).
15-D-3  ``run_supervised``: a raising ``on_train_end`` callback does NOT fail a completed run
        (the error is logged, the run returns its history) — harness reused from
        test_recipe_micro_batch.py via ``wire_callbacks``.

Oracle: twinkle's task registry (``TASKS`` / ``TaskSpec.micro_batchable``), the split_channel
rule-vs-model semantics, and the处置表 contracts — asserted against the real product functions.
CPU-only, unmarked L1.
"""
from types import SimpleNamespace

import pytest

from swift.dev.config import (
    CheckpointConfig,
    DatasetConfig,
    DistributedConfig,
    ModelConfig,
    RLConfig,
    RewardConfig,
    TemplateConfig,
    TrainConfig,
    TunerConfig,
)
from swift.dev.recipe.configs import RecipeConfigs


def _configs(**over):
    base = dict(
        model=ModelConfig(model='unused'), template=TemplateConfig(), dataset=DatasetConfig(),
        train=TrainConfig(), distributed=DistributedConfig(), tuner=TunerConfig())
    base.update(over)
    return RecipeConfigs(**base)


def test_15f5_policy_group_requests_one_group_per_model_channel():
    from swift.dev.recipe.policy.assembly import policy_group_requests
    requests = policy_group_requests(_configs(
        rl=RLConfig(rl_type='grpo', num_generations=4), reward=RewardConfig(orm=['a'], prm=['p0', 'p1'])))
    names = [name for name, _ in requests]
    assert 'reward_0' in names and 'prm_0' in names and 'prm_1' in names
    assert 'prm_2' not in names and 'reward_1' not in names


def test_15f5_plugin_prm_gets_no_device_group():
    from swift.dev.recipe.policy.assembly import policy_group_requests
    from swift.dev.reward.rules import REWARD
    from swift.dev.utils.plugin import PluginRegistry
    # the report's 'plugin:x' slot = a RULE channel; use a real registered rule name
    rule = sorted(PluginRegistry.kind(REWARD).entries)[0]
    requests = policy_group_requests(_configs(
        rl=RLConfig(rl_type='grpo', num_generations=4), reward=RewardConfig(orm=['a'], prm=['p0', rule])))
    names = [name for name, _ in requests]
    assert names.count('prm_0') == 1 and 'prm_1' not in names


@pytest.mark.parametrize('task,expected', [('embedding', False), ('decision', False), ('causal_lm', True)])
def test_20d2_supervised_micro_kwargs_follows_the_task_registry(task, expected):
    from swift.dev.recipe.sft.run_sft import _supervised_micro_kwargs
    kwargs = _supervised_micro_kwargs(task)([], micro_batch_size=2)
    assert kwargs['task'] == task and kwargs['gradient_accumulation_steps'] == 1
    if expected:
        assert kwargs['micro_batch_size'] == 2
    else:
        assert 'micro_batch_size' not in kwargs


def test_r3_whole_batch_eval_tasks_is_the_registry_union():
    from twinkle.processor.tasks import TASKS
    from swift.dev.recipe.supervised import _WHOLE_BATCH_EVAL_TASKS
    non_micro = {task for task, spec in TASKS.items() if not spec.micro_batchable}
    assert _WHOLE_BATCH_EVAL_TASKS == non_micro | {'reranker', 'generative_reranker'}


def test_r3_embedding_evaluation_runs_whole_batch():
    from swift.dev.recipe.supervised import _Evaluation
    evaluation = _Evaluation(
        model=None, eval_dataloader=None, forward_task='embedding', state=None,
        train_config=TrainConfig(per_device_eval_batch_size=4), generative=None, micro_step_fn=None,
        output_dir='out', manual_gc=False, manual_gc_eval=False, greater_is_better=True)
    assert evaluation.micro_batch_size is None
    # contrast: a micro_batchable task keeps the configured eval batch size
    causal = _Evaluation(
        model=None, eval_dataloader=None, forward_task='causal_lm', state=None,
        train_config=TrainConfig(per_device_eval_batch_size=4), generative=None, micro_step_fn=None,
        output_dir='out', manual_gc=False, manual_gc_eval=False, greater_is_better=True)
    assert causal.micro_batch_size == 4


def test_r17_final_eval_follows_eval_strategy():
    """``--eval_strategy no`` means no evaluation at all: a val dataset only makes the run eval-CAPABLE,
    so the final pass that ``run_supervised`` always attempts must not run. Reverse: drop the
    ``eval_enabled`` half of ``eval_capable`` -> the 'no' row calls evaluate and goes red."""
    from swift.dev.recipe.supervised import _Evaluation

    def build(strategy):
        evaluation = _Evaluation(
            model=None, eval_dataloader=[1], forward_task='causal_lm', state=None,
            train_config=TrainConfig(eval_strategy=strategy), generative=None, micro_step_fn=None,
            output_dir='out', manual_gc=False, manual_gc_eval=False, greater_is_better=True)
        evaluation.state = SimpleNamespace(global_step=1)
        calls = []
        evaluation.evaluate = lambda: calls.append(1)
        return evaluation, calls

    silent, calls = build('no')
    silent.final_eval()
    assert calls == [] and not silent.eval_capable()
    for strategy in ('steps', None):
        active, calls = build(strategy)
        active.final_eval()
        assert calls == [1], strategy


def test_r18_unnamed_actor_param_dtype_stores_a_lora_base_in_the_compute_dtype():
    """The strategy upcasts only the parameters that require grad, so a frozen LoRA base gains nothing
    from float32 storage: an UNNAMED default hands over None (compute dtype). A full-parameter policy
    keeps float32, and a named --actor_param_dtype wins. Reverse: return ``parameter_dtype``
    unconditionally -> the first assert goes red."""
    from swift.dev.config import TunerConfig
    from swift.dev.recipe.preparation import actor_storage_dtype

    unnamed, named = RLConfig(), RLConfig(actor_param_dtype='float32')
    assert actor_storage_dtype('float32', TunerConfig(tuner='lora'), unnamed) is None
    assert actor_storage_dtype('float32', TunerConfig(tuner='lora'), named) == 'float32'
    assert actor_storage_dtype('float32', None, unnamed) == 'float32'
    assert actor_storage_dtype('float32', TunerConfig(tuner='full'), unnamed) == 'float32'
    assert actor_storage_dtype('bfloat16', TunerConfig(tuner='lora'), unnamed) == 'bfloat16'
    assert actor_storage_dtype('float32', TunerConfig(tuner='lora'), None) == 'float32'


def test_r16_sentence_transformer_rejects_non_default_micro_options():
    from swift.dev.model.sentence_transformer_model import SentenceTransformerModel
    with pytest.raises(ValueError, match='cannot micro-batch'):
        SentenceTransformerModel._reject_micro_batching({'micro_batch_size': 2})
    # defaults pass: the recipe forwards its options verbatim, defaults included
    SentenceTransformerModel._reject_micro_batching(
        {'micro_batch_size': None, 'dynamic_batching': False, 'micro_batch_order': 'none'})


def test_15d3_raising_on_train_end_does_not_fail_a_completed_run(tmp_path):
    from swift.dev.recipe.sft.run_sft import _supervised_micro_kwargs
    from swift.dev.recipe.supervised import run_supervised

    class Model:
        def __init__(self):
            self.device_mesh = SimpleNamespace(data_world_size=1)
            self.calls, self.steps, self.saved = [], 0, []

        def forward_backward(self, **kwargs):
            self.calls.append(kwargs)

        def clip_grad_and_step(self, **kwargs):
            self.steps += 1

        def calculate_metric(self, **kwargs):
            return {'loss': 0.0}

        def save(self, name, **kwargs):
            self.saved.append(name)

    model = Model()
    rows = [{'input_ids': [i], 'labels': [i]} for i in range(4)]
    cluster = SimpleNamespace(
        model=model, dataloader=[rows[:2], rows[2:]], total_opt_steps=2, eval_dataloader=None,
        template=None, processor=None, forward_task=None)
    fired = []

    def wire(handler):
        def raising():
            fired.append(True)
            raise RuntimeError('temperature fit diverged')
        handler.on_train_end = raising

    history = run_supervised(
        cluster,
        _configs(train=TrainConfig(per_device_train_batch_size=2, gradient_accumulation_steps=1, max_steps=2),
                 checkpoint=CheckpointConfig(save_steps=1000)),
        micro_step_fn=_supervised_micro_kwargs('causal_lm'),
        output_dir=str(tmp_path), _save_final=False, wire_callbacks=wire)
    assert fired == [True]  # the callback really ran and really raised
    assert model.steps == len(history) == 2  # the run still counts as completed


def test_15f5_ppo_critic_plans_its_own_device_group():
    """The critic is a second trainable model: it never shares the policy's DeviceGroup.

    Kills: a PPO run whose critic is built in the policy's 'model' group (no 'critic' request ->
    the row goes red). Reverse: an algorithm without a critic must not plan the group.
    """
    from swift.dev.recipe.policy.assembly import policy_group_requests

    ppo = policy_group_requests(_configs(rl=RLConfig(rl_type='ppo', num_generations=4), reward=RewardConfig(orm=['a'])))
    assert ('critic', None) in ppo
    grpo = policy_group_requests(_configs(rl=RLConfig(rl_type='grpo', num_generations=4), reward=RewardConfig(orm=['a'])))
    assert 'critic' not in [name for name, _ in grpo]
