# Copyright (c) ModelScope Contributors. All rights reserved.
import math
import pytest


def test_sigmoid_is_numerically_stable_both_branches():
    from swift.dev.recipe.infer.inferencer import _sigmoid
    assert abs(_sigmoid(0.0) - 0.5) < 1e-12
    # large positive / negative must not overflow (the two-branch form exists for exactly this)
    assert abs(_sigmoid(50.0) - 1.0) < 1e-9
    assert abs(_sigmoid(-50.0) - 0.0) < 1e-9
    # matches the naive formula in the safe middle range
    for x in (-3.0, -0.5, 0.5, 3.0):
        assert abs(_sigmoid(x) - 1.0 / (1.0 + math.exp(-x))) < 1e-12


def test_normalize_minmax_degenerate_and_nan_immune():
    from swift.dev.recipe.infer.inferencer import _min_max

    # spread group -> [0, ~1]. The denominator carries a +1e-5 epsilon, so the top lands just under
    # 1.0 (2/2.00001); assert to 1e-4, not exactly.
    out = _min_max([1.0, 2.0, 3.0])
    assert abs(out[0]) < 1e-9 and abs(out[-1] - 1.0) < 1e-4
    # degenerate positive group collapses to min(1.0, value)
    assert _min_max([0.3, 0.3]) == [0.3, 0.3]
    assert _min_max([5.0, 5.0]) == [1.0, 1.0]
    # degenerate non-positive group collapses to 0.0
    assert _min_max([-2.0, -2.0]) == [0.0, 0.0]
    # a single nan must not poison the group's min/max; it passes through untouched
    out = _min_max([1.0, float('nan'), 3.0])
    assert abs(out[0]) < 1e-9 and abs(out[2] - 1.0) < 1e-4
    assert out[1] != out[1]  # still nan
    # empty / all-nan are returned as-is
    assert _min_max([]) == []
    all_nan = _min_max([float('nan'), float('nan')])
    assert all(v != v for v in all_nan)


def test_is_too_easy_threshold_and_disable():
    from swift.dev.recipe.infer.inferencer import _is_too_easy
    assert _is_too_easy(3, 4, None) is False  # None disables
    assert _is_too_easy(3, 4, 0.75) is True  # 0.75 >= 0.75
    assert _is_too_easy(2, 4, 0.75) is False


def test_plan_rows_keeps_partial_tail_and_respects_max():
    from dataclasses import replace

    from swift.dev.config import InferConfig
    from swift.dev.recipe.infer.inferencer import _plan_rows

    rows = [{'i': i} for i in range(7)]
    cfg = InferConfig(batch_size=3)
    # 7 rows at batch 3 -> the trailing partial batch is KEPT
    assert _plan_rows(rows, cfg) == rows
    # max_batches truncates to whole batches
    assert _plan_rows(rows, replace(cfg, max_batches=2)) == rows[:6]
    # batch_size < 1 is fatal, not silently coerced
    with pytest.raises(ValueError, match='batch_size must be >= 1'):
        _plan_rows(rows, replace(cfg, batch_size=0))


def test_prompt_key_is_stable_and_order_insensitive_to_dict_keys():
    from swift.dev.recipe.infer.inferencer import _prompt_key
    a = [{'role': 'user', 'content': 'hi'}]
    b = [{'role': 'user', 'content': 'hi'}]
    assert _prompt_key(a) == _prompt_key(b)
    # a different prompt hashes differently
    assert _prompt_key([{'role': 'user', 'content': 'bye'}]) != _prompt_key(a)
    # dict key order does not matter (sort_keys=True)
    c = [{'content': 'hi', 'role': 'user'}]
    assert _prompt_key(c) == _prompt_key(a)


def test_compute_metric_acc_is_exact_string_match():
    """``--metric acc`` is exact string equality, NOT token-level accuracy."""
    from swift.dev.recipe.infer.inferencer import compute_metric
    results = [
        {
            'response': '4',
            'labels': '4'
        },
        {
            'response': 'blue',
            'labels': 'red'
        },
        {
            'response': 'hello',
            'labels': 'hello'
        },
    ]
    out = compute_metric(results, 'acc')
    # ExactMatch.calculate() -> {'acc': fraction}; 2 of 3 are exact string matches
    assert 'acc' in out and abs(out['acc'] - 2 / 3) < 1e-6, f'unexpected acc payload: {out}'


def test_compute_metric_skips_rows_without_reference():
    from swift.dev.recipe.infer.inferencer import compute_metric

    # no row has both a response and a labels -> empty dict (and a warning), not a zero score
    assert compute_metric([{'response': 'x'}], 'acc') == {}


def test_reward_device_groups_sizes_each_channel_from_its_own_spec(monkeypatch):
    """(name, world_size, gpus_per_worker) per GPU-resident channel: only a scalar RM or an independent
    generative judge earns a group. Width comes from the model's own parallel_spec, else the trainer's
    card count with one GPU per rank."""
    from swift.dev.config import DistributedConfig
    from swift.dev.recipe.infer.inferencer import _reward_device_groups
    from swift.dev.reward.scorer import ChannelPlan, RewardSpec

    def plan(*specs):
        return ChannelPlan(entries=list(specs))

    scalar = RewardSpec('scalar', model_id='rm')
    reuse = RewardSpec('generative_reuse', model_id='base')
    independent = RewardSpec('generative_independent', model_id='judge')
    api = RewardSpec('api', model_id='http://x')

    dist = DistributedConfig(mode='ray', parallel_spec='dp2')
    groups = _reward_device_groups(plan(scalar), plan(independent), dist)
    assert groups == [('orm', 2, 1), ('prm', 2, 1)]  # no spec: sampler width, 1 gpu per rank
    # sampler-reusing judge / API judge keep no local weights -> no group
    assert _reward_device_groups(plan(reuse), plan(api), dist) == []
    assert _reward_device_groups(plan(), plan(), None) == []
    # a channel with its own spec takes the spec's world_size and tp dim
    tp = RewardSpec('scalar', model_id='rm', parallel_spec='tp2dp2')
    assert _reward_device_groups(plan(tp), plan(), None) == [('orm', 4, 2)]
    # no dist config -> width 1
    assert _reward_device_groups(plan(scalar), plan(), None) == [('orm', 1, 1)]


def test_initialize_for_sampling_lays_out_disjoint_rank_blocks(monkeypatch):
    """Under ray the sampler takes ranks [0, n), each reward channel the next disjoint block sized
    by its own width -- never a uniform ranks * (1 + R)."""
    import sys
    import types

    from swift.dev.config import DistributedConfig
    from swift.dev.recipe.infer.inferencer import SAMPLER_GROUP, _initialize_for_sampling

    captured = {}

    def fake_initialize(mode=None, nproc_per_node=None, groups=None):
        captured.update(
            mode=mode, nproc_per_node=nproc_per_node, groups=[(g.name, g.ranks, g.gpus_per_worker) for g in groups])

    # _initialize_for_sampling imports DeviceGroup/Platform at call time; patch the real module
    import twinkle
    monkeypatch.setattr(twinkle, 'initialize', fake_initialize, raising=False)

    class _DG:

        def __init__(self, name, ranks, device_type, gpus_per_worker):
            self.name, self.ranks, self.gpus_per_worker = name, ranks, gpus_per_worker
            self.device_type = device_type

    monkeypatch.setattr(twinkle, 'DeviceGroup', _DG, raising=False)

    dist = DistributedConfig(mode='ray', parallel_spec='dp2')
    # the return value is the sampler mesh's rank count: one per worker, a worker per card here
    assert _initialize_for_sampling(dist, [('orm', 2, 1), ('prm', 2, 1)]) == 2
    assert captured['mode'] == 'ray'
    # the disjoint groups ARE the layout; initialize receives no uniform nproc_per_node
    assert captured['nproc_per_node'] is None
    assert captured['groups'] == [
        (SAMPLER_GROUP, [0, 1], 1),
        ('orm', [2, 3], 1),
        ('prm', [4, 5], 1),
    ]

    # a worker spanning two cards halves the rank count and leaves the config untouched
    assert _initialize_for_sampling(dist, [], sampler_gpus_per_worker=2) == 1
    assert captured['groups'] == [(SAMPLER_GROUP, [0, 1], 2)]
    assert dist.parallel_spec == 'dp2'

    # a channel wider than the sampler takes a wider block with its own gpus_per_worker
    _initialize_for_sampling(DistributedConfig(mode='ray', parallel_spec='dp1'), [('prm', 4, 2)])
    assert captured['groups'] == [(SAMPLER_GROUP, [0], 1), ('prm', [1, 2, 3, 4], 2)]

    # no reward groups -> just the sampler
    _initialize_for_sampling(DistributedConfig(mode='ray', parallel_spec='dp1'), [])
    assert captured['groups'] == [(SAMPLER_GROUP, [0], 1)] and captured['nproc_per_node'] is None

    # ray without a layout sizes the sampler group by the visible devices (the rule
    # process_configs applies to a ray run), never narrower than one rank.
    import swift.dev.builder.model as builder_model

    monkeypatch.setattr(builder_model, '_visible_device_count', lambda: 3)
    for name in ('NPROC_PER_NODE', 'WORLD_SIZE'):
        monkeypatch.delenv(name, raising=False)
    _initialize_for_sampling(DistributedConfig(mode='ray'), [])
    assert captured['groups'] == [(SAMPLER_GROUP, [0, 1, 2], 1)] and captured['nproc_per_node'] is None
    monkeypatch.setattr(builder_model, '_visible_device_count', lambda: 0)
    _initialize_for_sampling(DistributedConfig(mode='ray'), [])
    assert captured['groups'] == [(SAMPLER_GROUP, [0], 1)]


def test_initialize_for_sampling_honours_a_written_replica_count(monkeypatch):
    """``sampler_replicas`` (the layout's dp axis) sizes the group to exactly that many workers; a
    count whose workers do not fit on the run's cards is refused instead of silently shrinking."""
    from swift.dev.config import DistributedConfig
    from swift.dev.recipe.infer.inferencer import SAMPLER_GROUP, _initialize_for_sampling

    captured = {}

    def fake_initialize(mode=None, nproc_per_node=None, groups=None):
        captured['groups'] = [(g.name, g.ranks, g.gpus_per_worker) for g in groups]

    import twinkle
    monkeypatch.setattr(twinkle, 'initialize', fake_initialize, raising=False)

    class _DG:

        def __init__(self, name, ranks, device_type, gpus_per_worker):
            self.name, self.ranks, self.gpus_per_worker = name, ranks, gpus_per_worker

    monkeypatch.setattr(twinkle, 'DeviceGroup', _DG, raising=False)

    # tp*pp=2 cards per worker, 2 replicas: the 4-card group and its reward block start after them
    dist = DistributedConfig(mode='ray', parallel_spec='dp2tp2')
    assert _initialize_for_sampling(dist, [('orm', 2, 1)], sampler_gpus_per_worker=2, sampler_replicas=2) == 2
    assert captured['groups'] == [(SAMPLER_GROUP, [0, 1, 2, 3], 2), ('orm', [4, 5], 1)]
    # 2 replicas of 2 cards do not fit on a 2-card run
    narrow = DistributedConfig(mode='ray', parallel_spec='dp2')
    with pytest.raises(ValueError, match='but the run has 2 cards'):
        _initialize_for_sampling(narrow, [], sampler_gpus_per_worker=2, sampler_replicas=2)


def test_sampler_gpus_per_worker_follows_the_engine_width():
    """A vLLM/SGLang worker spans exactly tp*pp cards: the default follows the engine, an agreeing
    value is accepted, a disagreeing one is refused; other engines keep the written value."""
    from swift.dev.recipe.infer.inferencer import _sampler_gpus_per_worker

    assert _sampler_gpus_per_worker((2, 2, None), 1) == 4
    assert _sampler_gpus_per_worker((2, 2, None), 4) == 4
    with pytest.raises(ValueError, match='disagrees with the sampler layout'):
        _sampler_gpus_per_worker((2, 2, None), 2)
    # transformers (no tensor parallelism): the spelling stands on its own
    assert _sampler_gpus_per_worker((1, 1, None), 2) == 2
    assert _sampler_gpus_per_worker((1, 1, None)) == 1


def test_sampler_mesh_config_keeps_one_rank_per_worker():
    """A sampler worker spans more than one card when the engine is that wide: its mesh is data
    parallel over the workers, whatever the config's own layout is."""
    from swift.dev.builder import build_parallel_mesh
    from swift.dev.config import DistributedConfig
    from swift.dev.recipe.infer.inferencer import _sampler_mesh_config

    dist = DistributedConfig(mode='ray', parallel_spec='dp4')
    # one card per worker (the default): the config is the sampler's
    assert _sampler_mesh_config(dist, None) is dist
    assert _sampler_mesh_config(dist, 4) is dist
    two_workers = _sampler_mesh_config(dist, 2)
    assert two_workers is not dist and two_workers.parallel_spec == 'dp2'
    assert dist.parallel_spec == 'dp4'
    assert build_parallel_mesh(two_workers, none_if_single_rank=True).data_world_size == 2
    # the tp axis describes one engine, not the mesh: the mesh is dp over the workers
    tp = DistributedConfig(mode='ray', parallel_spec='tp2')
    two_workers = _sampler_mesh_config(tp, 1)
    assert two_workers.parallel_spec == 'dp1'
    assert build_parallel_mesh(two_workers, none_if_single_rank=True) is None


def test_pooling_task_map_and_is_pooling():
    from swift.dev.builder import is_pooling_task, pooling_task_for
    assert pooling_task_for('embedding') == 'embed'
    assert pooling_task_for('seq_cls') == 'classify'
    assert pooling_task_for('reranker') == 'classify'
    # generation tasks have no pooling head
    assert pooling_task_for('causal_lm') is None
    assert pooling_task_for('generative_reranker') is None
    assert pooling_task_for(None) is None  # defaults to causal_lm
    assert is_pooling_task('seq_cls') and is_pooling_task('embedding') and is_pooling_task('reranker')
    assert not is_pooling_task('causal_lm') and not is_pooling_task('generative_reranker')
    assert not is_pooling_task(None)
