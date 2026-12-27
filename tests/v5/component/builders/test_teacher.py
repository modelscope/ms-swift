# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
from types import SimpleNamespace

from swift.dev.builder.teacher import (_ColocatedTeacherSampler, _TeacherBuilder, teacher_group_requests,
                                       teacher_sampler_layout)
from swift.dev.config import (DistributedConfig, GenerationConfig, ModelConfig, RLConfig, RolloutConfig, TemplateConfig,
                              TrainConfig, TunerConfig)
from swift.dev.config.process import _derive_rl_teacher
from swift.dev.config.validate import _check_distill_only_knobs, _check_grpo_controls, _check_teacher_config


@pytest.mark.parametrize('engine', ['vllm', 'sglang'])
def test_teacher_sampler_layout_forces_pp1_and_removes_student_only_topology(engine):
    common = {
        'rollout_sampler': engine,
        'vllm_tensor_parallel_size': 1,
        'vllm_data_parallel_size': 8,
        'vllm_pipeline_parallel_size': 2,
        'vllm_enable_expert_parallel': True,
        'vllm_speculative_config': {
            'model': 'draft'
        },
        'vllm_engine_kwargs': {
            'max_logprobs': 20
        },
    }
    if engine == 'sglang':
        common.update(
            sglang_tp_size=1,
            sglang_dp_size=8,
            sglang_pp_size=2,
            sglang_ep_size=4,
            sglang_enable_ep_moe=True,
            sglang_enable_dp_attention=True,
            sglang_speculative_algorithm='EAGLE',
            sglang_speculative_num_steps=3,
        )
    teacher, tp, dp = teacher_sampler_layout(RolloutConfig(**common), 'tp4dp2')
    assert (tp, dp) == (4, 2)
    if engine == 'vllm':
        assert teacher.vllm_tensor_parallel_size == 4
        assert teacher.vllm_data_parallel_size == teacher.vllm_pipeline_parallel_size == 1
        assert teacher.vllm_enable_expert_parallel is False
        assert teacher.vllm_speculative_config is None
    else:
        assert teacher.sglang_tp_size == 4
        assert teacher.sglang_dp_size == teacher.sglang_pp_size == teacher.sglang_ep_size == 1
        assert teacher.sglang_enable_ep_moe is teacher.sglang_enable_dp_attention is False
        assert teacher.sglang_speculative_algorithm is None
        assert teacher.sglang_speculative_num_steps is None


def test_teacher_sampler_layout_refuses_pipeline_axis():
    with pytest.raises(ValueError, match='only supports tp/dp'):
        teacher_sampler_layout(RolloutConfig(), 'tp2pp2')


def test_teacher_group_width_is_per_teacher_tp_not_global_student_width():
    configs = SimpleNamespace(
        rl=RLConfig(
            rl_type='gkd',
            teacher_model=['a', 'b'],
            teacher_backend='sampler',
            teacher_sampler_parallel_spec='tp4dp2',
            gkd_logits_topk=4),
        distributed=DistributedConfig(mode='ray'),
        rollout=RolloutConfig(vllm_tensor_parallel_size=1),
    )
    assert teacher_group_requests(configs) == [('sampler_teacher_0', 'tp4dp2', 4), ('sampler_teacher_1', 'tp4dp2', 4)]


def test_teacher_group_uses_explicit_model_parallel_spec():
    configs = SimpleNamespace(
        rl=RLConfig(
            rl_type='gkd', teacher_model=['t'], teacher_backend='model', teacher_model_parallel_spec='dp1tp2cp1'),
        distributed=DistributedConfig(parallel_spec='tp2'),
    )
    assert teacher_group_requests(configs) == [('teacher_0', 'dp1tp2cp1', 1)]


class _Recorder:

    def __init__(self, events, fail=False):
        self.events = events
        self.fail = fail

    def offload_to_cpu(self):
        self.events.append('offload')

    def reload_to_gpu(self):
        self.events.append('reload')

    def wake_up(self):
        self.events.append('wake')

    def sleep(self, *, level):
        assert level == 2
        self.events.append('sleep')

    def sample(self, **kwargs):
        self.events.append('sample')
        if self.fail:
            raise RuntimeError('score failed')
        return 'scores'


def test_colocated_self_sampler_offloads_before_wake_and_restores_after_score():
    events = []
    wrapper = _ColocatedTeacherSampler(_Recorder(events), _Recorder(events), 2)
    assert wrapper.sample(token_only=True) == 'scores'
    assert events == ['offload', 'wake', 'sample', 'sleep', 'reload']


def test_colocated_self_sampler_restores_policy_even_when_scoring_raises():
    events = []
    wrapper = _ColocatedTeacherSampler(_Recorder(events, fail=True), _Recorder(events), 2)
    with pytest.raises(RuntimeError, match='score failed'):
        wrapper.sample(token_only=True)
    assert events == ['offload', 'wake', 'sample', 'sleep', 'reload']


def _check(rl, distributed=None, rollout=None):
    _check_teacher_config(rl, distributed or DistributedConfig(), rollout or RolloutConfig())


@pytest.mark.parametrize('tuner, dynamic, disable_adapter, keeps_teacher', [
    ('lora', True, True, False),
    ('full', False, False, True),
    (None, False, False, True),
])
def test_explicit_same_model_teacher_only_folds_for_adapters(tuner, dynamic, disable_adapter, keeps_teacher):
    model = ModelConfig(model='policy')
    rl = RLConfig(rl_type='gkd', teacher_model=['policy'], teacher_backend='model')
    tuner_config = None if tuner is None else TunerConfig(tuner=tuner)
    _derive_rl_teacher(model, tuner_config, rl)
    assert rl._teacher_dynamic_self is dynamic
    assert rl._teacher_use_disable_adapter is disable_adapter
    assert rl.teacher_model == (['policy'] if keeps_teacher else None)


def test_unspecified_teacher_keeps_dynamic_self_distillation():
    rl = RLConfig(rl_type='grpo')
    _derive_rl_teacher(ModelConfig(model='policy'), TunerConfig(tuner='full'), rl)
    assert rl.teacher_model is None
    assert rl._teacher_dynamic_self is False
    assert rl._teacher_use_disable_adapter is False


def test_full_self_teacher_builds_an_independent_frozen_model(monkeypatch):
    from swift.dev.builder import teacher as teacher_module

    frozen_teacher = object()
    calls = []

    def build_ref_model(**kwargs):
        calls.append(kwargs)
        return frozen_teacher

    monkeypatch.setattr(teacher_module, 'build_ref_model', build_ref_model)
    configs = SimpleNamespace(
        rl=RLConfig(rl_type='gkd', teacher_model=['policy'], teacher_backend='model'),
        model=ModelConfig(model='policy'),
        template=TemplateConfig(),
        train=TrainConfig(per_device_train_batch_size=2),
        distributed=DistributedConfig(mode='ray'),
        megatron=None,
        moe=None,
    )
    template = SimpleNamespace(config=SimpleNamespace(vocab_size=64), tokenizer=None)
    builder = _TeacherBuilder(
        configs, template=template, model=object(), sampler=None, dynamic_self=False, colocate=False)
    scorer = builder._model('policy', 0, mesh=object())
    assert scorer.model is frozen_teacher and scorer.owns_model is True
    assert scorer.disable_lora is False
    assert calls[0]['model_id'] == 'policy'


def test_gkd_model_teachers_forward_fsdp(monkeypatch):
    from swift.dev.builder import teacher as teacher_module

    calls = []

    def build_ref_model(**kwargs):
        calls.append(kwargs)
        return object()

    monkeypatch.setattr(teacher_module, 'build_ref_model', build_ref_model)
    monkeypatch.setattr(teacher_module, '_validate_teacher_tokenizer', lambda *_args: None)
    configs = SimpleNamespace(
        rl=RLConfig(
            rl_type='gkd',
            teacher_model=['a', 'b'],
            teacher_tags=[['math'], ['code']],
            teacher_backend='model',
            teacher_fsdp='fsdp2',
        ),
        model=ModelConfig(model='policy'),
        template=TemplateConfig(),
        train=TrainConfig(per_device_train_batch_size=2),
        distributed=DistributedConfig(mode='ray'),
        generation=GenerationConfig(),
        megatron=None,
        moe=None,
    )
    template = SimpleNamespace(config=SimpleNamespace(vocab_size=64), tokenizer=None)

    teacher_module.build_teacher_cluster(
        configs,
        template=template,
        model=None,
        sampler=None,
        auxiliary_meshes={
            'teacher_0': object(),
            'teacher_1': object()
        },
    )

    assert [(call['model_id'], call.get('fsdp'), call.get('fsdp_config'))
            for call in calls] == [('a', 'fsdp2', None), ('b', 'fsdp2', None)]


def test_gkd_model_teachers_inherit_trainer_fsdp_and_allow_disable(monkeypatch):
    from swift.dev.builder import teacher as teacher_module

    calls = []

    def build_ref_model(**kwargs):
        calls.append(kwargs)
        return object()

    monkeypatch.setattr(teacher_module, 'build_ref_model', build_ref_model)
    monkeypatch.setattr(teacher_module, '_validate_teacher_tokenizer', lambda *_args: None)
    template = SimpleNamespace(config=SimpleNamespace(vocab_size=64), tokenizer=None)

    def _configs(teacher_fsdp):
        return SimpleNamespace(
            rl=RLConfig(
                rl_type='gkd', teacher_model=['a'], teacher_backend='model', teacher_fsdp=teacher_fsdp),
            model=ModelConfig(model='policy'),
            template=TemplateConfig(),
            train=TrainConfig(per_device_train_batch_size=2),
            distributed=DistributedConfig(mode='ray', fsdp='fsdp2', fsdp_config={'repeat': 1}),
            generation=GenerationConfig(),
            megatron=None,
            moe=None,
        )

    teacher_module.build_teacher_cluster(
        _configs(None), template=template, model=None, sampler=None, auxiliary_meshes={})
    assert calls[-1]['fsdp'] == 'fsdp2' and calls[-1]['fsdp_config'] == {'repeat': 1}

    teacher_module.build_teacher_cluster(
        _configs('none'), template=template, model=None, sampler=None, auxiliary_meshes={})
    assert calls[-1]['fsdp'] is None and calls[-1]['fsdp_config'] is None


def test_teacher_config_refuses_sampler_full_vocab_and_cross_backend_specs():
    with pytest.raises(ValueError, match='cannot provide full-vocab'):
        _check(RLConfig(rl_type='gkd', teacher_model=['t'], teacher_backend='sampler'))
    with pytest.raises(ValueError, match='only valid with teacher_backend=.model'):
        _check(RLConfig(rl_type='gkd', teacher_model=['t'], teacher_model_parallel_spec='tp2', gkd_logits_topk=4))
    with pytest.raises(ValueError, match='only valid with teacher_backend=.sampler'):
        _check(
            RLConfig(rl_type='gkd', teacher_model=['t'], teacher_backend='model', teacher_sampler_parallel_spec='tp2'))


def test_teacher_config_model_layout_ignores_size_one_axes_but_refuses_real_difference():
    _check(
        RLConfig(rl_type='gkd', teacher_model=['t'], teacher_backend='model', teacher_model_parallel_spec='dp1tp2cp1'),
        DistributedConfig(parallel_spec='tp2'))
    with pytest.raises(ValueError, match='different student/teacher Megatron parallel layouts'):
        _check(
            RLConfig(rl_type='gkd', teacher_model=['t'], teacher_backend='model', teacher_model_parallel_spec='tp4'),
            DistributedConfig(parallel_spec='tp2'))


def test_teacher_config_multi_teacher_tags_and_dynamic_self_contracts():
    _check(RLConfig(rl_type='grpo', teacher_model=['a', 'b'], teacher_tags=[['x'], ['y']]))
    with pytest.raises(ValueError, match='require teacher_tags'):
        _check(RLConfig(rl_type='grpo', teacher_model=['a', 'b']))
    with pytest.raises(ValueError, match='assigned to more than one teacher'):
        _check(RLConfig(rl_type='grpo', teacher_model=['a', 'b'], teacher_tags=[['x'], ['x']]))
    with pytest.raises(ValueError, match='dynamic self-teacher reuses the policy topology'):
        _check(RLConfig(rl_type='grpo', teacher_sampler_parallel_spec='tp2', _teacher_dynamic_self=True))
    with pytest.raises(ValueError, match='dynamic self-teacher reuses the policy model'):
        _check(RLConfig(rl_type='grpo', teacher_model_revision='main', _teacher_dynamic_self=True))


def test_teacher_config_remote_ownership_and_privileged_only_self():
    remote = DistributedConfig(mode='remote', server_base_url='http://127.0.0.1:8000')
    _check(RLConfig(rl_type='grpo', _teacher_dynamic_self=True), remote)
    with pytest.raises(ValueError, match='remote sampler dynamic self-teacher cannot disable'):
        _check(RLConfig(rl_type='grpo', _teacher_dynamic_self=True, _teacher_use_disable_adapter=True), remote)
    with pytest.raises(ValueError, match='server-owned'):
        _check(
            RLConfig(rl_type='grpo', teacher_model=['t'], teacher_backend='model', teacher_deepspeed='zero2'), remote)
    with pytest.raises(ValueError, match='server-owned'):
        _check(RLConfig(rl_type='grpo', teacher_model=['t'], teacher_model_revision='main'), remote)
    with pytest.raises(ValueError, match='server-owned'):
        _check(RLConfig(rl_type='grpo', teacher_model=['t'], teacher_model_type='qwen2'), remote)


def test_remote_sampler_teacher_does_not_apply_client_engine_limits(monkeypatch):
    from swift.dev.builder import teacher as teacher_module

    remote_sampler = object()
    monkeypatch.setattr(teacher_module, '_build_remote_sampler', lambda *_args: remote_sampler)

    def unexpected_engine_args(*_args):
        raise AssertionError('remote teacher must not construct client engine args')

    monkeypatch.setattr(teacher_module, 'build_engine_args', unexpected_engine_args)
    configs = SimpleNamespace(
        rl=RLConfig(rl_type='gkd', teacher_model=['remote-teacher'], teacher_backend='sampler', gkd_logits_topk=32),
        distributed=DistributedConfig(mode='remote', server_base_url='http://127.0.0.1:8000'),
        model=SimpleNamespace(model='student'),
        template=SimpleNamespace(),
        rollout=RolloutConfig(vllm_engine_kwargs={'max_logprobs': 20}),
    )
    template = SimpleNamespace(config=SimpleNamespace(vocab_size=64), tokenizer=None)
    builder = _TeacherBuilder(configs, template=template, model=None, sampler=None, dynamic_self=False, colocate=False)
    scorer = builder._sampler('remote-teacher', 0)
    assert scorer.sampler is remote_sampler
    assert scorer.max_model_len is None


def test_sglang_teacher_does_not_reintroduce_retired_engine_args(monkeypatch):
    from swift.dev.builder import teacher as teacher_module

    captured = {}

    def build_sampler(*_args, **kwargs):
        captured.update(kwargs['engine_args'])
        return object()

    monkeypatch.setattr(teacher_module, 'build_engine_args', lambda *_args: {
        'tensor_parallel_size': 1,
        'data_parallel_size': 1,
        'pp_size': 1,
    })
    monkeypatch.setattr(teacher_module, 'build_sampler', build_sampler)
    configs = SimpleNamespace(
        rl=RLConfig(rl_type='gkd', teacher_model=['teacher'], teacher_backend='sampler', gkd_logits_topk=8),
        distributed=DistributedConfig(mode='ray'),
        model=SimpleNamespace(model='student'),
        template=SimpleNamespace(),
        rollout=RolloutConfig(rollout_sampler='sglang', sglang_context_length=512),
    )
    template = SimpleNamespace(config=SimpleNamespace(vocab_size=64), tokenizer=None)
    builder = _TeacherBuilder(configs, template=template, model=None, sampler=None, dynamic_self=False, colocate=False)
    builder._sampler('teacher', 0)
    assert captured['tensor_parallel_size'] == captured['data_parallel_size'] == captured['pp_size'] == 1
    assert not {'pipeline_parallel_size', 'enable_ep_moe', 'enable_dp_attention'}.intersection(captured)


def test_policy_teacher_knobs_without_any_teacher_lane_fail_fast():
    rl = RLConfig(rl_type='grpo', advantage_reweight='rlsd')
    rl._explicit_fields = {'advantage_reweight'}
    with pytest.raises(ValueError, match='require a teacher_model or dynamic self-teacher'):
        _check(rl)


def test_dynamic_self_exempts_single_generation_grpo_baseline_guard():
    _check_grpo_controls(RLConfig(rl_type='grpo', num_generations=1, _teacher_dynamic_self=True))


def test_dynamic_self_sampler_refuses_stale_weight_combinations():
    with pytest.raises(ValueError, match='requires lmbda=1'):
        _check(RLConfig(rl_type='gkd', teacher_backend='sampler', lmbda=0.5, _teacher_dynamic_self=True))
    with pytest.raises(ValueError, match='async_mode=none'):
        _check(
            RLConfig(rl_type='grpo', teacher_backend='sampler', _teacher_dynamic_self=True),
            rollout=RolloutConfig(async_mode='fully_async'))
    _check(RLConfig(rl_type='gkd', teacher_backend='sampler', gkd_logits_topk=8, lmbda=1.0, _teacher_dynamic_self=True))


def test_run_rl_infers_dataset_self_teacher_before_validation(monkeypatch):
    from swift.dev.cli.rl import parse_rl_configs, run_rl_configs

    class Rows(list):
        column_names = ('messages', 'teacher_prompt')

    rows = Rows([{'messages': [], 'teacher_prompt': 'privileged'}])
    configs = parse_rl_configs([
        '--rlhf_type',
        'grpo',
        '--model',
        'm',
        '--load_args',
        'false',
        '--tuner',
        'lora',
        '--advantage_reweight',
        'rlsd',
        '--num_generations',
        '1',
    ])
    monkeypatch.setattr('swift.dev.recipe.utils.load_prompt_rows', lambda _config: rows)
    seen = {}

    def validate(configs, *, before_validate):
        before_validate()
        seen['dynamic'] = configs['rl_config']._teacher_dynamic_self
        seen['disable_adapter'] = configs['rl_config']._teacher_use_disable_adapter

    def run_policy(_configs, **kwargs):
        seen['called'] = True
        return []

    monkeypatch.setattr('swift.dev.config.process_and_validate_configs', validate)
    monkeypatch.setattr('swift.dev.recipe.policy.run_policy', run_policy)
    assert run_rl_configs(configs) == []
    assert seen == {'dynamic': True, 'disable_adapter': False, 'called': True}


def test_remote_teacher_still_runs_exact_tokenizer_validation(monkeypatch):
    from swift.dev.builder import teacher as teacher_module

    configs = SimpleNamespace(
        rl=RLConfig(rl_type='grpo', teacher_model=['remote-teacher']),
        distributed=DistributedConfig(mode='remote', server_base_url='http://127.0.0.1:8000'),
        model=SimpleNamespace(model='student'),
        template=SimpleNamespace(),
        generation=None,
    )

    def refuse(*_args):
        raise RuntimeError('tokenizer validation reached')

    monkeypatch.setattr(teacher_module, '_validate_teacher_tokenizer', refuse)
    with pytest.raises(RuntimeError, match='tokenizer validation reached'):
        teacher_module.build_teacher_cluster(
            configs, template=configs.template, model=None, sampler=None, auxiliary_meshes=None)


def test_distill_objective_knobs_are_refused_outside_gkd():
    cfg = RLConfig(rl_type='grpo', gkd_logits_topk=4)
    cfg._explicit_fields = {'gkd_logits_topk'}
    with pytest.raises(ValueError, match='only by the distillation family'):
        _check_distill_only_knobs(cfg)
    _check_distill_only_knobs(RLConfig(rl_type='gkd', lmbda=0.5))


def test_gkd_uses_the_single_generation_temperature():
    from swift.dev.builder.teacher import _teacher_logps_temperature
    from swift.dev.cli.rl import parse_rl_configs
    from swift.dev.recipe.distill.assembly import distill_sampling_params

    configs = parse_rl_configs([
        '--model',
        'm',
        '--load_args',
        'false',
        '--rlhf_type',
        'gkd',
        '--temperature',
        '0.7',
    ])
    generation = configs['generation_config']
    assert generation.temperature == 0.7
    assert not hasattr(configs['rl_config'], 'distill_temperature')
    assert not hasattr(configs['rl_config'], 'sampling_temperature')
    assert distill_sampling_params(configs['rl_config'], generation)['temperature'] == 0.7
    assert _teacher_logps_temperature(SimpleNamespace(generation=generation)) == 0.7


def test_grpo_temperature_stays_on_generation_config():
    from swift.dev.cli.rl import parse_rl_configs

    configs = parse_rl_configs([
        '--model',
        'm',
        '--load_args',
        'false',
        '--rlhf_type',
        'grpo',
        '--temperature',
        '0.7',
    ])
    assert configs['generation_config'].temperature == 0.7
    assert not hasattr(configs['rl_config'], 'distill_temperature')
    assert not hasattr(configs['rl_config'], 'sampling_temperature')


def test_gkd_defaults_to_unit_temperature():
    from swift.dev.builder.teacher import _teacher_logps_temperature
    from swift.dev.recipe.distill.assembly import distill_sampling_params

    rl = RLConfig(rl_type='gkd')
    configs = SimpleNamespace(rl=rl, generation=GenerationConfig())
    assert distill_sampling_params(rl, configs.generation)['temperature'] == 1.0
    assert _teacher_logps_temperature(configs) == 1.0
    configs.generation = None
    assert _teacher_logps_temperature(configs) == 1.0


@pytest.mark.parametrize('flag', ['--distill_temperature', '--sampling_temperature'])
def test_gkd_rejects_split_temperature_flags(flag):
    from swift.dev.cli.rl import parse_rl_configs

    with pytest.raises(ValueError, match='Unrecognized arguments'):
        parse_rl_configs(['--model', 'm', '--load_args', 'false', '--rlhf_type', 'gkd', flag, '0.7'])


def test_teacher_tags_nested_list_parses_from_cli_json():
    from swift.dev.cli.rl import parse_rl_configs

    configs = parse_rl_configs([
        '--rlhf_type',
        'gkd',
        '--model',
        'm',
        '--load_args',
        'false',
        '--teacher_model',
        'a',
        'b',
        '--teacher_tags',
        '[["math"],["code"]]',
    ])
    assert configs['rl_config'].teacher_tags == [['math'], ['code']]
    with pytest.raises(TypeError, match='Invalid --teacher_tags'):
        parse_rl_configs([
            '--rlhf_type',
            'gkd',
            '--model',
            'm',
            '--load_args',
            'false',
            '--teacher_model',
            'a',
            'b',
            '--teacher_tags',
            'math',
        ])
