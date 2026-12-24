# Copyright (c) ModelScope Contributors. All rights reserved.

import pytest
from importlib import import_module
from twinkle import DeviceMesh
from twinkle.infra.dispatch import _dispatch_args
from twinkle.processor import is_precollated_batch, make_precollated_batch, precollated_sample_counts
from types import SimpleNamespace

from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, ModelConfig, RLConfig, RolloutConfig,
                              TemplateConfig, TrainConfig)
from swift.dev.config.process import policy_replay_count
from swift.dev.recipe.configs import RecipeConfigs
from swift.dev.recipe.offline import _collate_in_worker
from swift.dev.recipe.rlhf.encoder import PreferenceBatchEncoder, preference_row_transform
from swift.dev.recipe.sft.run_sft import _supervised_micro_kwargs
from swift.dev.recipe.supervised import fit_supervised, run_supervised
from swift.dev.recipe.utils import plan_supervised_steps, resume_training, rollout_step_budget, training_progress


class Model:

    def __init__(self, dp=1):
        self.device_mesh = SimpleNamespace(data_world_size=dp)
        self.calls, self.steps = [], 0
        self.saved = []
        self.metric_calls = 0
        self.forward_only_calls = []

    def forward_backward(self, **kwargs):
        assert kwargs['gradient_accumulation_steps'] == 1
        self.calls.append(kwargs)

    def forward_only(self, **kwargs):
        self.forward_only_calls.append(kwargs)
        return {'logps': [[0.0]]}

    def clip_grad_and_step(self, **kwargs):
        assert kwargs['gradient_accumulation_steps'] == 1
        self.steps += 1

    def calculate_metric(self, **kwargs):
        self.metric_calls += 1
        return {'loss': 0.0}

    def save(self, name, **kwargs):
        self.saved.append({'cur_step': self.steps, **kwargs})


def state(model=None, max_steps=100):
    result = SimpleNamespace(
        model=model or Model(2),
        ga=4,
        global_step=0,
        micro_step=0,
        max_steps=max_steps,
        max_grad_norm=1.0,
        history=[],
        save_on_epoch_end=False)
    result.reached_max = lambda: result.max_steps > 0 and result.global_step >= result.max_steps
    result.should_stop = lambda: False
    result.publish_state = lambda: None
    result.handler = SimpleNamespace(
        on_epoch_begin=lambda: None,
        on_epoch_end=lambda: None,
        control=SimpleNamespace(should_save=False),
        # The stub must carry the three per-step hooks the real CallbackHandler always has.
        on_step_begin=lambda: None,
        on_pre_optimizer_step=lambda: None,
        on_optimizer_step=lambda: None,
    )
    result.tracker = SimpleNamespace(log=lambda *args, **kwargs: None)

    def record(metrics=None, extra_metrics=None):
        result.global_step += 1

    result.record = record
    result.step_tail = lambda **kwargs: None
    return result


@pytest.mark.parametrize('preference', [False, True])
@pytest.mark.parametrize('mode, dp', [('local', 1), ('ray', 2)])
def test_offline_entry_submits_full_and_short_updates(tmp_path, preference, mode, dp):
    model = Model(dp)
    train_batch_size = 2 * dp
    update_batch_size = train_batch_size * 4
    rows = [{'input_ids': [index], 'labels': [index]} for index in range(update_batch_size + train_batch_size)]
    batches = [rows[index:index + train_batch_size] for index in range(0, len(rows), train_batch_size)]
    cluster = SimpleNamespace(
        model=model,
        dataloader=batches,
        total_opt_steps=2,
        eval_dataloader=None,
        template=None,
        processor=None,
        # supervised's evaluation reads this (whole-batch eval task gate); None = a plain task.
        forward_task=None)
    if preference:
        template = SimpleNamespace(
            encode=lambda row: {
                'chosen_input_ids': row['input_ids'],
                'chosen_labels': row['labels'],
                'rejected_input_ids': [-row['input_ids'][0]],
                'rejected_labels': row['labels'],
            })
        forward = PreferenceBatchEncoder(model, template, rl_type='dpo')
    else:
        forward = _supervised_micro_kwargs('causal_lm')
    history = run_supervised(
        cluster,
        # run_supervised takes the cluster plus ONE RecipeConfigs dataclass.
        RecipeConfigs(
            model=ModelConfig(model='unused'),
            template=TemplateConfig(),
            dataset=DatasetConfig(),
            train=TrainConfig(per_device_train_batch_size=2, gradient_accumulation_steps=4, max_steps=2),
            distributed=DistributedConfig(mode=mode),
            checkpoint=CheckpointConfig(save_steps=1),
        ),
        micro_step_fn=forward,
        output_dir=str(tmp_path),
        _save_final=False,
    )
    factor = 2 if preference else 1
    assert [len(call['inputs']) for call in model.calls] == [update_batch_size * factor, train_batch_size * factor]
    assert [call['micro_batch_size'] for call in model.calls] == [2 * factor] * 2
    assert model.steps == len(history) == 2
    assert model.metric_calls == model.steps
    assert [training_progress(checkpoint) for checkpoint in model.saved] == [(1, 4), (2, 5)]
    if preference:
        assert [row['input_ids'][0] for row in model.calls[0]['inputs']
                ] == [value for index in range(update_batch_size) for value in (index, -index)]


def test_epoch_tail_counts_actual_micro_steps_across_epochs():
    progress = state(max_steps=0)
    updates = []

    def update(group):
        updates.append((list(group), progress.micro_step))
        progress.record()

    batches = [[i * 2, i * 2 + 1] for i in range(5)]
    fit_supervised(progress, batches, TrainConfig(num_train_epochs=2), start_epoch=0, update_step=update)
    assert updates == [(list(range(8)), 4), ([8, 9], 5), (list(range(8)), 9), ([8, 9], 10)]
    assert progress.micro_step == 10 and progress.global_step == 4


@pytest.mark.parametrize('batch_sizes', [(2, 2, 2, 1), (1, 2, 1, 2), (1, 1, 1)])
def test_supervised_counts_dataloader_batches_independently_of_sample_counts(batch_sizes):
    progress = state(max_steps=1)
    updates = []
    batches, start = [], 0
    for size in batch_sizes:
        batches.append(list(range(start, start + size)))
        start += size

    def update(group):
        updates.append(group)
        progress.record()

    fit_supervised(
        progress,
        batches,
        TrainConfig(),
        start_epoch=0,
        update_step=update,
    )
    assert updates == [list(range(sum(batch_sizes)))]
    assert progress.micro_step == len(batch_sizes) and progress.global_step == 1


def test_resume_at_the_epoch_boundary_continues_with_full_updates():

    class Loader:

        def set_epoch(self, epoch):
            self.epoch = epoch

        def __iter__(self):
            if self.epoch == 0:
                return iter([])
            return iter([[0, 1], [2, 3], [4, 5], [6, 7]])

    progress = state(max_steps=2)
    progress.global_step, progress.micro_step = 1, 4
    submitted = []

    def update(group):
        submitted.append(group)
        progress.record()

    fit_supervised(progress, Loader(), TrainConfig(), start_epoch=0, update_step=update)
    assert submitted == [list(range(8))]
    assert (progress.global_step, progress.micro_step, progress.epoch) == (2, 8, 1)


def test_supervised_budget_includes_short_updates_and_honors_explicit_max_steps():
    config = TrainConfig(gradient_accumulation_steps=4, num_train_epochs=2)
    assert plan_supervised_steps('sft', config, [None] * 8) == 4
    assert plan_supervised_steps('sft', config, [None] * 5) == 4
    assert plan_supervised_steps('sft', config, [None] * 1) == 2
    config.max_steps = 10
    assert plan_supervised_steps('sft', config, [None] * 5) == 10
    assert training_progress({'cur_step': 2, 'component_states': {'training': {'micro_step': 5}}}) == (2, 5)


@pytest.mark.parametrize('ignore_data_skip', [False, True])
def test_public_resume_restores_update_micro_and_data_positions(tmp_path, ignore_data_skip):
    (tmp_path / 'trainer_state.json').write_text('{}')
    data_position = {'epoch': 2, 'offset': 8, 'consumed_train_samples': 28}
    checkpoint = {'cur_step': 7, 'component_states': {'training': {'micro_step': 28}, 'dataloader': data_position}}
    loaded = []
    loader = SimpleNamespace(load_state=loaded.append, get_state=lambda: loaded[-1] if loaded else {})
    model = SimpleNamespace(resume_from_checkpoint=lambda *args, **kwargs: checkpoint)
    result = resume_training(
        model,
        checkpoint_config=CheckpointConfig(resume_from_checkpoint=str(tmp_path)),
        distributed_config=DistributedConfig(),
        megatron_config=None,
        tuner_config=None,
        dataloader=loader,
        ignore_data_skip=ignore_data_skip,
    )
    assert result == (7, 28, 0 if ignore_data_skip else 2, checkpoint['component_states'])
    assert loaded == ([] if ignore_data_skip else [data_position])


def test_preference_dispatch_rejects_a_tail_that_would_split_pairs():
    encoder = PreferenceBatchEncoder(Model(2), None, rl_type='dpo', input_data_world_size=2)
    with pytest.raises(ValueError, match='whole chosen/rejected pairs'):
        encoder([{}, {}, {}], micro_batch_size=2)


def test_preference_encoder_accepts_ray_downgraded_precollated_batch():
    model = Model()
    encoder = PreferenceBatchEncoder(model, None, rl_type='dpo', reference=model)
    batch = dict(make_precollated_batch({'input_ids': [1], 'labels': [-100]}, 1))

    kwargs = encoder([batch], micro_batch_size=1)

    assert 'compute_reference' not in kwargs
    assert model.forward_only_calls[0]['disable_lora'] is True
    assert kwargs['ref_logps'] is not None
    assert kwargs['micro_batch_size'] is None
    assert is_precollated_batch(kwargs['inputs'][0])
    assert precollated_sample_counts(kwargs['inputs']) == [1]


@pytest.mark.parametrize('shared_reference', [False, True])
@pytest.mark.parametrize('nested_reference', [False, True])
@pytest.mark.parametrize('local_batch_count', [1, 2])
def test_preference_encoder_preserves_reference_micro_batch_boundaries(local_batch_count, shared_reference,
                                                                       nested_reference):
    counts = [2, 1] * local_batch_count
    ref_logps = list(range(sum(counts)))
    nested = []
    offset = 0
    for count in counts:
        nested.append(ref_logps[offset:offset + count])
        offset += count
    returned_logps = [nested] if nested_reference else ref_logps
    calls = []

    class Policy(Model):

        def forward_only(self, **kwargs):
            calls.append((kwargs['inputs'], kwargs['micro_batch_size'], kwargs.get('disable_lora')))
            return {'logps': returned_logps}

    class Reference:

        def forward_only(self, *, inputs, micro_batch_size, **kwargs):
            calls.append((inputs, micro_batch_size, kwargs.get('disable_lora')))
            return {'logps': returned_logps}

    mesh = DeviceMesh.from_spec('dp2')
    policy = Policy(2)
    policy.device_mesh = mesh
    reference = policy if shared_reference else Reference()
    encoder = PreferenceBatchEncoder(policy, None, rl_type='dpo', reference=reference)
    batches = [make_precollated_batch({'input_ids': [index]}, count) for index, count in enumerate(counts)]

    kwargs = encoder(batches, micro_batch_size=1)
    dispatched = _dispatch_args(['p0', 'p1'], 'slice_dp', 'all', mesh, (), kwargs)

    assert calls == [(batches, None, True if shared_reference else None)]
    assert [item[2]['inputs'] for item in dispatched
            ] == [batches[rank * local_batch_count:(rank + 1) * local_batch_count] for rank in range(2)]
    expected = []
    offset = 0
    for count in counts:
        expected.append(ref_logps[offset:offset + count])
        offset += count
    assert [item[2]['ref_logps'] for item in dispatched
            ] == [expected[rank * local_batch_count:(rank + 1) * local_batch_count] for rank in range(2)]
    assert 'compute_reference' not in kwargs


def test_preference_encoder_consumes_encoded_rows_without_worker():

    class NoEncodeTemplate:

        def encode(self, row):
            raise AssertionError('encoded preference rows must not be encoded again')

    encoder = PreferenceBatchEncoder(None, NoEncodeTemplate(), rl_type='dpo')
    rows = [{
        'chosen_input_ids': [1],
        'chosen_labels': [1],
        'rejected_input_ids': [2],
        'rejected_labels': [2],
    }]

    kwargs = encoder(rows, micro_batch_size=1)

    assert [row['input_ids'] for row in kwargs['inputs']] == [[1], [2]]
    assert kwargs['micro_batch_size'] == 2


def test_worker_preference_collate_rejects_a_tail_that_would_split_pairs():

    class Processor:

        def __call__(self, rows, *, stop_after=None, **kwargs):
            assert stop_after == 'collate_fn'
            return make_precollated_batch({'features': rows}, len(rows))

    rows = [{'chosen_input_ids': [index], 'rejected_input_ids': [-index]} for index in range(3)]
    with pytest.raises(ValueError, match='whole chosen/rejected pairs'):
        _collate_in_worker(Processor(), rows, data_world_size=2, row_transform=preference_row_transform)


@pytest.mark.parametrize('data_world_size', [1, 2])
def test_worker_preference_collate_preserves_packed_pairs(data_world_size):

    class Processor:

        def __call__(self, rows, *, stop_after=None, **kwargs):
            assert stop_after == 'collate_fn'
            return make_precollated_batch({'features': rows}, len(rows))

    rows = [{'chosen_input_ids': [index], 'rejected_input_ids': [-index]} for index in range(3)]
    batches = _collate_in_worker(
        Processor(), [rows[:2], rows[2:]], data_world_size=data_world_size, row_transform=preference_row_transform)

    if data_world_size == 1:
        assert [[feature['input_ids'][0] for feature in batch['features']]
                for batch in batches] == [[0, 0, 1, -1, 2, -2]]
        assert precollated_sample_counts(batches) == [6]
    else:
        assert [[feature['input_ids'][0] for feature in batch['features']] for batch in batches] == [[0, 0, 1, -1],
                                                                                                     [2, -2]]
        assert precollated_sample_counts(batches) == [4, 2]


def test_worker_preference_collate_encodes_raw_rows_before_pair_transform():
    encoded = []

    def batch_encode(rows):
        encoded.extend(rows)
        return [{
            'chosen_input_ids': [row['id']],
            'rejected_input_ids': [-row['id']],
        } for row in rows]

    class Processor:
        template = SimpleNamespace(batch_encode=batch_encode)

        def __call__(self, rows, *, stop_after=None, **kwargs):
            assert stop_after == 'collate_fn'
            return make_precollated_batch({'features': rows}, len(rows))

    rows = [{'id': 1}, {'id': 2}]
    batches = _collate_in_worker(Processor(), rows, row_transform=preference_row_transform)

    assert encoded == rows
    assert [feature['input_ids'][0] for feature in batches[0]['features']] == [1, -1, 2, -2]


def test_worker_preference_collate_rejects_a_packed_tail_that_breaks_dp():

    class Processor:

        def __call__(self, rows, *, stop_after=None, **kwargs):
            assert stop_after == 'collate_fn'
            return make_precollated_batch({'features': rows}, len(rows))

    rows = [{'chosen_input_ids': [1], 'rejected_input_ids': [-1]}]
    with pytest.raises(ValueError, match='pack group count divisible by DP=2'):
        _collate_in_worker(Processor(), [rows], data_world_size=2, row_transform=preference_row_transform)


@pytest.mark.parametrize('rl_type', ['dpo', 'cpo', 'orpo', 'simpo', 'rm'])
@pytest.mark.parametrize(('streaming', 'packing', 'lazy_tokenize', 'expected_encode'), [
    (False, True, None, True),
    (False, False, None, True),
    (False, False, False, True),
    (True, False, None, False),
])
def test_paired_preference_data_mode_respects_streaming_and_packing(monkeypatch, rl_type, streaming, packing,
                                                                    lazy_tokenize, expected_encode):
    assembly = import_module('swift.dev.recipe.rlhf.assembly')
    offline = import_module('swift.dev.recipe.offline')
    builders = import_module('swift.dev.builder')
    captured = {}

    def build_offline_objects(*args, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(template=None, model=None)

    monkeypatch.setattr(builders, 'build_ref_model', lambda *args, **kwargs: None)
    monkeypatch.setattr(offline, 'build_offline_objects', build_offline_objects)
    configs = SimpleNamespace(
        model=None,
        template=None,
        distributed=DistributedConfig(),
        rl=RLConfig(rl_type=rl_type, ref_model='m'),
        tuner=None,
        dataset=DatasetConfig(packing=packing, streaming=streaming, lazy_tokenize=lazy_tokenize),
        rollout=None,
        megatron=None,
        moe=None,
        train=None,
    )

    assembly.build_preference_objects(configs, recipe='run_dpo')

    assert captured['encode'] is expected_encode
    assert captured['row_transform'] is (preference_row_transform if expected_encode else None)
    assert configs.dataset.lazy_tokenize is lazy_tokenize


def test_offline_sft_installs_worker_collate_without_preference_transform(monkeypatch):
    offline = import_module('swift.dev.recipe.offline')
    captured = {}
    collate_args = []

    def build_worker_collate(*args):
        collate_args.extend(args)
        return 'worker_collate'

    monkeypatch.setattr(offline, '_build_worker_collate', build_worker_collate)
    monkeypatch.setattr(offline, 'build_dataloaders', lambda *args, **kwargs: captured.update(kwargs))
    configs = SimpleNamespace(
        model=None,
        template=None,
        train=None,
        distributed=SimpleNamespace(mode='local'),
        dataset=SimpleNamespace(streaming=False),
    )

    offline._build_offline_dataloader(configs, None, None, encode=True, validate_raw=False, row_transform=None)

    assert captured['collate_fn'] == 'worker_collate'
    assert collate_args[-1] is None

    captured.clear()
    offline._build_offline_dataloader(
        configs, SimpleNamespace(task_type='reranker'), None, encode=True, validate_raw=False, row_transform=None)
    assert captured['collate_fn'] is None


def test_offline_ray_worker_collate_uses_model_dp_width(monkeypatch):
    offline = import_module('swift.dev.recipe.offline')
    captured = {}

    def build_worker_collate(*args):
        captured['collate_args'] = args
        return 'worker_collate'

    monkeypatch.setattr(offline, '_build_worker_collate', build_worker_collate)
    monkeypatch.setattr(offline, 'resolve_rl_dp_size', lambda *args: 3)
    monkeypatch.setattr(offline, 'build_dataloaders', lambda *args, **kwargs: captured.update(kwargs))
    configs = SimpleNamespace(
        model=SimpleNamespace(task_type='causal_lm'),
        template=SimpleNamespace(sequence_parallel_size=1),
        train=None,
        distributed=SimpleNamespace(mode='ray'),
        dataset=SimpleNamespace(streaming=False),
    )

    offline._build_offline_dataloader(
        configs, SimpleNamespace(task_type='causal_lm'), None, encode=True, validate_raw=False, row_transform=None)

    assert captured['collate_args'][5] == 3
    assert captured['collate_fn'] == 'worker_collate'


@pytest.mark.parametrize(('mode', 'expected_dp'), [('local', 1), ('ray', 2)])
def test_preference_encoder_uses_cluster_input_layout(monkeypatch, mode, expected_dp):
    run_dpo_module = import_module('swift.dev.recipe.rlhf.run_dpo')
    assembly = import_module('swift.dev.recipe.rlhf.assembly')
    captured = {}
    model = SimpleNamespace(device_mesh=SimpleNamespace(data_world_size=2))
    cluster = SimpleNamespace(model=model, template=None, input_data_world_size=expected_dp)

    def run_supervised(*args, **kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(assembly, 'build_preference_objects', lambda *args, **kwargs: (cluster, None))
    monkeypatch.setattr(run_dpo_module, 'run_supervised', run_supervised)
    run_dpo_module.run_dpo(
        ModelConfig(model='unused'),
        TemplateConfig(),
        DatasetConfig(),
        TrainConfig(),
        DistributedConfig(mode=mode),
        CheckpointConfig(),
        RLConfig(rl_type='dpo'),
    )

    assert captured['micro_step_fn'].input_data_world_size == expected_dp


@pytest.mark.accel(1)
@pytest.mark.parametrize('rl_type', ['dpo', 'kto'])
@pytest.mark.parametrize('shared_reference', [False, True])
def test_preference_auxiliary_forwards_use_per_call_micro_batch_size(rl_type, shared_reference):
    import torch

    from swift.dev.processor import InputProcessor

    processor = InputProcessor(framework='megatron', padding_free=False)
    calls = []

    class Scorer:

        def __init__(self, reference=False):
            self.reference = reference

        def forward_only(self, *, inputs, micro_batch_size, **kwargs):
            # Exercise Megatron's actual collator, including its minimum input-size assertion.
            processor.collate_fn(
                processor.prepare_inputs(inputs), micro_batch_size=micro_batch_size, variable_seq_lengths=True)
            disabled = kwargs.get('disable_lora', False)
            calls.append((len(inputs), micro_batch_size, disabled))
            value = 0.0 if self.reference or disabled else 1.0
            return {'logps': torch.full((len(inputs), 2), value)}

    model = Scorer()
    reference = model if shared_reference else Scorer(reference=True)
    template = SimpleNamespace(
        encode=lambda row: {
            'chosen_input_ids': [int(row['messages'][-1]['content']), 99],
            'chosen_labels': [int(row['messages'][-1]['content']), -100],
            'rejected_input_ids': [int(row.get('rejected_response', '0')), 99],
            'rejected_labels': [int(row.get('rejected_response', '0')), -100],
            'label': True,
        })
    encoder = PreferenceBatchEncoder(model, template, rl_type=rl_type, reference=reference)
    # KTO needs batch >= 2 for its mismatched KL point and fails loudly on a one-row batch; dpo pairs
    # chosen/rejected within a row, so it exercises the true single-row evaluation step.
    eval_batch_size = 2 if rl_type == 'kto' else 1
    for batch_size in (4, eval_batch_size, 4):  # Training -> evaluation -> training on the same encoder.
        calls.clear()
        rows = [{'messages': [{'role': 'assistant', 'content': str(i + 1)}]} for i in range(batch_size)]
        kwargs = encoder(rows, micro_batch_size=batch_size)
        sequence_batch_size = batch_size * (1 if rl_type == 'kto' else 2)
        assert kwargs['micro_batch_size'] == sequence_batch_size
        expected = [(sequence_batch_size, sequence_batch_size, shared_reference)]
        if rl_type == 'kto':
            expected += [(batch_size, batch_size, False), (batch_size, batch_size, shared_reference)]
            assert kwargs['z_kl'] == pytest.approx(1.0)
        assert calls == expected


def test_ppo_updates_policy_and_critic_with_aligned_auxiliary_data():
    recipe = import_module('swift.dev.recipe.policy.run_policy')
    policy, critic = Model(2), Model(2)
    progress = state(policy)
    # The GAE anchors ride each trajectory as response-framed fields (the advantage estimator writes
    # them there before the batch is handed in), so the call takes the trajectories plus one length each.
    samples = [
        SimpleNamespace(
            encoded={'input_ids': [i]},
            advantages=[float(i)],
            returns=[float(i)],
            old_logps=[float(i)],
            old_values=[float(i)],
        ) for i in range(44)
    ]
    config = RLConfig(rl_type='ppo', num_ppo_epochs=1)
    assert (recipe.train_mini_batches(
        progress,
        config,
        samples,
        [1] * 44,
        train_batch_size=4,
        temperature=0.7,
        repeats=policy_replay_count(config),
        critic=critic,
        ema_manager=None,
        save=None,
    ) == 2)
    assert [len(call['inputs']) for call in policy.calls] == [16, 16]
    assert [call['micro_batch_size'] for call in policy.calls + critic.calls] == [2] * 4
    # The critic trains the batch in its original order; the policy's is the balanced permutation.
    assert [traj.returns for traj in critic.calls[1]['inputs']] == [[float(i)] for i in range(16, 32)]
    assert [traj.old_logps for traj in policy.calls[1]['inputs']] == [[float(i)] for i in range(16, 32)]
    assert policy.steps == critic.steps == progress.global_step == 2
    assert progress.micro_step == 8


@pytest.mark.parametrize('count,replays', [(0, 2), (12, 2), (28, 2), (44, 3)])
def test_ppo_continuous_replay_keeps_all_signals_aligned(count, replays):
    recipe = import_module('swift.dev.recipe.policy.run_policy')
    policy, critic = Model(2), Model(2)
    progress = state(policy)
    offsets = {'advantages': 100.0, 'returns': 200.0, 'old_values': 300.0, 'old_logps': 400.0}
    samples = [
        SimpleNamespace(encoded={'input_ids': [i]}, **{
            field: [offset + i]
            for field, offset in offsets.items()
        }) for i in range(count)
    ]
    config = RLConfig(rl_type='ppo', num_ppo_epochs=replays)
    steps = recipe.train_mini_batches(
        progress,
        config,
        samples,
        [1] * count,
        train_batch_size=4,
        temperature=0.7,
        repeats=policy_replay_count(config),
        critic=critic,
        ema_manager=None,
        save=None,
    )
    expected = (list(range(count)) * replays)[:count * replays // 16 * 16]
    assert steps == policy.steps == critic.steps == len(expected) // 16
    assert progress.micro_step == steps * 4
    assert [traj.encoded['input_ids'][0] for call in policy.calls for traj in call['inputs']] == expected
    for policy_call, critic_call in zip(policy.calls, critic.calls):
        indices = [traj.encoded['input_ids'][0] for traj in policy_call['inputs']]
        assert [traj.encoded for traj in critic_call['inputs']] == [traj.encoded for traj in policy_call['inputs']]
        assert [traj.advantages for traj in policy_call['inputs']] == [[offsets['advantages'] + i] for i in indices]
        assert [traj.old_logps for traj in policy_call['inputs']] == [[offsets['old_logps'] + i] for i in indices]
        assert [traj.returns for traj in critic_call['inputs']] == [[offsets['returns'] + i] for i in indices]
        assert [traj.old_values for traj in critic_call['inputs']] == [[offsets['old_values'] + i] for i in indices]
    if count:
        assert (rollout_step_budget(
            num_prompts=count,
            num_generations=1,
            train_batch_size=4,
            gradient_accumulation_steps=4,
            num_train_epochs=1,
            generation_batch_size=count,
            num_iterations=replays,
        ) == steps)


@pytest.mark.parametrize('topk', [None, 4])
def test_distillation_submits_one_teacher_signal_batch_per_update(topk):
    recipe = import_module('swift.dev.recipe.distill.run_distill')
    model = Model(2)
    progress = state(model)
    signal = {
        'teacher_logits': ('teacher', )
    } if topk is None else {
        'teacher_topk_indices': ('indices', ),
        'teacher_topk_logprobs': ('logprobs', ),
    }
    score_calls = []

    class Teacher:

        def score_gkd(self, rows, *, topk):
            score_calls.append((rows, topk))
            return SimpleNamespace(
                gkd_kwargs=lambda **kwargs: {
                    **signal, 'topk': kwargs['topk'],
                    'apply_sft_loss': kwargs['apply_sft_loss']
                },
                metrics={})

    assert (recipe.train_distill_rows(
        SimpleNamespace(model=model, teacher=Teacher()),
        progress,
        list(range(16)),
        None,
        True,
        train_batch_size=4,
        topk=topk,
        sft_alpha=0.0,
        save=None) == 1)
    assert score_calls == [(list(range(16)), topk)]
    assert model.calls[0]['teacher_logits' if topk is None else 'teacher_topk_indices'] == (
        signal['teacher_logits' if topk is None else 'teacher_topk_indices'])
    assert model.calls[0]['topk'] == topk
    assert model.calls[0]['apply_sft_loss'] is False


@pytest.mark.parametrize('sampler_mode,lmbda,expected', [('colocate', 1.0, 6), ('standalone', 0.5, 6),
                                                         ('standalone', 1.0, 6)])
def test_distill_entry_budgets_updates_across_prompt_loader_batches(monkeypatch, sampler_mode, lmbda, expected):
    """The budget is the driver's whole-batch delivery (lcm quantum), branching on neither placement
    nor lmbda: 30 samples deliver 24 rows, and floor(24 / 4) = 6 optimizer updates."""
    recipe = import_module('swift.dev.recipe.distill.run_distill')

    # The fake mirrors prompt_rows_from_dataset's (dataset_config, system=None) signature.
    class Rows(list):
        column_names = ()

    monkeypatch.setattr(recipe, 'load_prompt_rows', lambda config: Rows([{}] * 5))
    # initialize_rl_devices takes the RecipeConfigs positional first, then keywords.
    monkeypatch.setattr(recipe, 'initialize_rl_devices', lambda *args, **kwargs: (None, None, None))
    monkeypatch.setattr(recipe, 'distill_off_policy_rows', lambda rows: rows)
    monkeypatch.setattr(
        recipe, 'distill_encode_row', lambda template, tag_key='dataset': (lambda row, return_length=True: row))
    # The DP size resolves through resolve_rl_dp_size; one rank keeps the hand-computed budget unchanged.
    monkeypatch.setattr('swift.dev.builder.resolve_rl_dp_size', lambda *args: 1)

    class BudgetCaptured(Exception):
        pass

    def initialize(*args, **kwargs):
        # initialize_distill_cluster takes RecipeConfigs first; the budget contract is max_steps.
        assert kwargs['max_steps'] == expected
        raise BudgetCaptured

    monkeypatch.setattr(recipe, 'initialize_distill_cluster', initialize)
    with pytest.raises(BudgetCaptured):
        recipe.run_gkd(
            ModelConfig(model='unused'),
            TemplateConfig(),
            DatasetConfig(),
            TrainConfig(per_device_train_batch_size=2, gradient_accumulation_steps=2, num_train_epochs=2, max_steps=-1),
            DistributedConfig(),
            CheckpointConfig(),
            RolloutConfig(sampler_mode=sampler_mode, generation_batch_size=2),
            RLConfig(rl_type='gkd', num_generations=3, lmbda=lmbda),
        )


def test_rft_keeps_round_saves_deferred_when_dropping_the_tail():
    recipe = import_module('swift.dev.recipe.rft.run_rft')
    progress = state()
    samples = [SimpleNamespace(encoded={'input_ids': [i]}) for i in range(47)]
    due = recipe.train_selected_samples(SimpleNamespace(model=progress.model), progress, samples, [1] * 47, 4, 2)
    assert due is True
    assert [len(call['inputs']) for call in progress.model.calls] == [16, 16]
    assert [call['micro_batch_size'] for call in progress.model.calls] == [2, 2]
    assert progress.global_step == 2 and progress.micro_step == 8


@pytest.mark.parametrize('recipe_name', ['ppo', 'distill', 'rft'])
@pytest.mark.parametrize('count', [0, 3, 4, 15, 16, 20, 32, 35])
def test_online_updates_drop_all_samples_outside_full_ga_windows(recipe_name, count, monkeypatch):
    progress = state()
    rows = [SimpleNamespace(encoded={'input_ids': [i]}) for i in range(count)]
    cluster = SimpleNamespace(model=progress.model, value_model=Model(2))
    if recipe_name == 'ppo':
        recipe = import_module('swift.dev.recipe.policy.run_policy')
        config = RLConfig(rl_type='ppo', num_ppo_epochs=1)
        recipe.train_mini_batches(
            progress,
            config,
            rows,
            [1] * count,
            train_batch_size=4,
            temperature=1.0,
            repeats=policy_replay_count(config),
            critic=cluster.value_model,
            ema_manager=None,
            save=None,
        )
    elif recipe_name == 'distill':
        recipe = import_module('swift.dev.recipe.distill.run_distill')

        class Teacher:

            def score_gkd(self, rows, *, topk):
                return SimpleNamespace(gkd_kwargs=lambda **kwargs: {'teacher_logits': tuple(rows)}, metrics={})

        distill_cluster = SimpleNamespace(model=progress.model, teacher=Teacher())
        recipe.train_distill_rows(
            distill_cluster, progress, rows, [1] * count, True, train_batch_size=4, topk=None, sft_alpha=0.0, save=None)
    else:
        recipe = import_module('swift.dev.recipe.rft.run_rft')
        recipe.train_selected_samples(cluster, progress, rows, [1] * count, 4, 0)
    expected_sizes = [16] * (count // 16)
    assert [len(call['inputs']) for call in progress.model.calls] == expected_sizes
    assert progress.model.steps == progress.global_step == len(expected_sizes)
    assert progress.micro_step == len(expected_sizes) * 4
    if recipe_name == 'ppo':
        assert [len(call['inputs']) for call in cluster.value_model.calls] == expected_sizes


def test_unsized_dataloader_submits_its_short_ga_tail():
    from swift.dev.recipe.batching import grouped_training_batches

    batches = iter([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]])
    assert list(grouped_training_batches(batches, ga=4)) == [(list(range(8)), 4), ([8, 9], 1)]


def test_online_recipe_positional_prefix_is_identical():
    # The CLI dispatches these recipes positionally with the same eight-config prefix; a reordered
    # or swallowed parameter stays import-green, so only a signature cross-check catches it.
    import inspect

    from swift.dev.recipe.distill.run_distill import run_gkd
    from swift.dev.recipe.rft.run_rft import run_rft

    expected = [
        'model_config',
        'template_config',
        'dataset_config',
        'train_config',
        'distributed_config',
        'checkpoint_config',
        'rollout_config',
        'rl_config',
    ]
    for fn in (run_rft, run_gkd):
        params = list(inspect.signature(fn).parameters.values())
        positional = [
            p.name for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        assert positional[:len(expected)] == expected, (
            f'{fn.__name__} positional prefix drifted: {positional[:len(expected)]} != {expected}')


def test_policy_recipe_positional_contract_is_one_configs_dataclass():
    # run_policy takes ONE RecipeConfigs positional, then a keyword-only output_dir/_save_final tail;
    # a drift back toward positional configs breaks the CLI's policy branch.
    import inspect

    from swift.dev.recipe.configs import RecipeConfigs
    from swift.dev.recipe.policy.run_policy import run_policy

    params = list(inspect.signature(run_policy, eval_str=True).parameters.values())
    positional = [
        p for p in params if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    assert [p.name for p in positional] == ['configs']
    assert positional[0].annotation is RecipeConfigs
    tail = params[len(positional):]
    assert [p.name for p in tail] == ['output_dir', '_save_final']
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in tail)
