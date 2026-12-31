# Copyright (c) ModelScope Contributors. All rights reserved.
"""Builders surfaces the carried-over suites do not reach: param-group spec composition,
encode-mode/loader-layout resolution, prompt-side dataset builders, trajectory splitting,
frozen-auxiliary config shrinking, reference/reward model dispatch, engine-arg shaping,
sampling-param mapping and RL sampler placement.
"""
import pytest
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------- param groups


def test_param_groups_lora_plus_emits_three_rules_in_order():
    from swift.dev.builder.optimizer import build_param_groups_spec
    from swift.dev.config import TrainConfig, TunerConfig

    cfg = TrainConfig(learning_rate=1e-4)
    tuner = TunerConfig(tuner='lora', lorap_lr_ratio=16.0, lorap_emb_lr=2e-6)
    spec = build_param_groups_spec(cfg, tuner, None)
    # legacy's isinstance chain, reproduced as ordered first-match-wins rules: Embedding ->
    # lora_B -> any 1-D param; lora_A matches none of them and keeps the base lr
    assert [r['match'] for r in spec] == [{'module_type': 'Embedding'}, {'name': '*lora_B*'}, {'ndim': 1}]
    assert spec[0]['lr'] == 2e-6
    assert spec[1]['lr_mult'] == 16.0 and spec[2]['lr_mult'] == 16.0
    # no knob set at all -> None, leaving twinkle's default grouping untouched
    assert build_param_groups_spec(TrainConfig(), TunerConfig(tuner='lora'), None) is None


def test_param_groups_tower_rules_aligner_claims_first():
    from swift.dev.builder.optimizer import build_param_groups_spec
    from swift.dev.config import TrainConfig

    # only vit_lr set: the aligner rule is STILL emitted (at base lr) so the broader
    # vision_tower rule cannot swallow aligner params -- its prefix nests under the tower's
    spec = build_param_groups_spec(TrainConfig(learning_rate=1e-4, vit_lr=2e-5), None, None)
    assert [r['match'] for r in spec] == [{'tower': 'aligner'}, {'tower': 'vision_tower'}]
    assert spec[0]['lr'] == 1e-4 and spec[1]['lr'] == 2e-5

    # only aligner_lr set: no vision_tower rule at all
    spec = build_param_groups_spec(TrainConfig(learning_rate=1e-4, aligner_lr=3e-5), None, None)
    assert [r['match'] for r in spec] == [{'tower': 'aligner'}] and spec[0]['lr'] == 3e-5

    # both: each tower keeps its own lr, aligner first
    spec = build_param_groups_spec(TrainConfig(learning_rate=1e-4, vit_lr=2e-5, aligner_lr=3e-5), None, None)
    assert [(r['match']['tower'], r['lr']) for r in spec] == [('aligner', 3e-5), ('vision_tower', 2e-5)]


def test_param_groups_plugins_append_after_builtins():
    from swift.dev.builder.optimizer import build_param_groups_spec
    from swift.dev.builder.optimizer_plugins import PARAM_GROUPS
    from swift.dev.config import TrainConfig, TunerConfig
    from swift.dev.utils.plugin import PluginRegistry

    @PluginRegistry.register(PARAM_GROUPS, 's5_double')
    class _Double(PARAM_GROUPS.base):

        def __call__(self, *, train_config, tuner_config):
            return [{'match': {'name': '*a*'}, 'lr_mult': 2.0}, {'match': {'name': '*b*'}, 'lr_mult': 3.0}]

    cfg = TrainConfig(learning_rate=1e-4, vit_lr=2e-5, param_groups_plugins=['s5_double'])
    spec = build_param_groups_spec(cfg, TunerConfig(tuner='lora', lorap_lr_ratio=4.0), None)
    # builtin rules first (3 LoRA+ + aligner claim + vision_tower), plugin rules extend after
    assert len(spec) == 3 + 2 + 2
    assert spec[-2:] == [{'match': {'name': '*a*'}, 'lr_mult': 2.0}, {'match': {'name': '*b*'}, 'lr_mult': 3.0}]
    assert spec[0]['match'] == {'module_type': 'Embedding'}
    PluginRegistry.kind(PARAM_GROUPS.name).entries.pop('s5_double', None)


# ---------------------------------------------------------------- encode mode / loader layout


def test_encode_mode_three_states():
    from swift.dev.builder.dataset import _encode_mode
    from swift.dev.config import DatasetConfig

    mm_template = SimpleNamespace(model_meta=SimpleNamespace(is_multimodal=True))
    text_template = SimpleNamespace(model_meta=SimpleNamespace(is_multimodal=False))

    assert _encode_mode(DatasetConfig(streaming=True), text_template) == 'stream'
    # legacy default: multimodal without cache/packing/length-grouping tokenizes lazily
    assert _encode_mode(DatasetConfig(), mm_template) == 'lazy'
    assert _encode_mode(DatasetConfig(packing=True), mm_template) == 'eager'
    assert _encode_mode(DatasetConfig(cached_dataset=['x']), mm_template) == 'eager'
    assert _encode_mode(DatasetConfig(group_by_length=True), mm_template) == 'eager'
    assert _encode_mode(DatasetConfig(), text_template) == 'eager'
    # explicit knob wins over the derived default in both directions
    assert _encode_mode(DatasetConfig(lazy_tokenize=True), text_template) == 'lazy'
    assert _encode_mode(DatasetConfig(lazy_tokenize=False, streaming=False), mm_template) == 'eager'


def test_twinkle_loader_layout_scales_by_dp_width(monkeypatch):
    from swift.dev.builder import dataset as dataset_module
    from swift.dev.config import DistributedConfig

    # no mesh, no declared card count: plain torchrun scales by the env world size, mesh stays None
    monkeypatch.setattr('twinkle.utils.Platform.get_world_size', staticmethod(lambda: 4))
    assert dataset_module._twinkle_loader_layout(DistributedConfig(mode='local'), 2) == (8, None)

    # megatron + ray: the loader is a bare driver loader (DP scatter happens in forward_backward)
    fake_mesh = SimpleNamespace(data_world_size=3)
    monkeypatch.setattr(dataset_module, 'build_parallel_mesh', lambda dc: fake_mesh, raising=False)
    import swift.dev.builder.model as model_module
    monkeypatch.setattr(model_module, 'build_parallel_mesh', lambda dc: fake_mesh)
    dc = DistributedConfig(backend='megatron', parallel_spec='dp8', mode='ray')
    assert dataset_module._twinkle_loader_layout(dc, 2) == (6, None)
    # non-ray megatron hands the mesh to the loader's sampler
    dc_local = DistributedConfig(backend='megatron', parallel_spec='dp8', mode='local')
    assert dataset_module._twinkle_loader_layout(dc_local, 2) == (6, fake_mesh)

    # An HF Ulysses mesh scales by data_world_size; under ray the mesh is deliberately NOT handed
    # to the driver loader (dispatch slices on the model workers), so this local case names its mode.
    sp_mesh = SimpleNamespace(data_world_size=2)
    assert dataset_module._twinkle_loader_layout(
        DistributedConfig(mode='local'), 4, device_mesh=sp_mesh) == (8, sp_mesh)
    assert dataset_module._twinkle_loader_layout(DistributedConfig(mode='ray'), 4, device_mesh=sp_mesh) == (8, None)


# ---------------------------------------------------------------- prompt-side dataset


def test_load_prompt_only_rows_val_wins_and_ratio_slices(tmp_path):
    from swift.dev.builder.dataset import load_prompt_only_rows
    from swift.dev.config import DatasetConfig
    from tests.v5.tiny import TinyData

    train_path = TinyData.sft(tmp_path / 'train.jsonl', n=8)
    val_path = TinyData.sft(tmp_path / 'val.jsonl', n=3)

    # val_dataset wins outright and loads WHOLE (ratio forced to 1.0 internally)
    rows = load_prompt_only_rows(DatasetConfig(dataset=[train_path], val_dataset=[val_path]), None, 0.25)
    assert len(rows) == 3

    # no val_dataset + ratio>0: only the eval slice of --dataset
    rows = load_prompt_only_rows(DatasetConfig(dataset=[train_path]), None, 0.25)
    assert len(rows) == 2

    # ratio=0 runs over ALL of --dataset
    rows = load_prompt_only_rows(DatasetConfig(dataset=[train_path]), None, 0.0)
    assert len(rows) == 8

    # max_rows cuts after the split
    rows = load_prompt_only_rows(DatasetConfig(dataset=[train_path]), 3, 0.0)
    assert len(rows) == 3


def test_build_prompt_dataloader_guards_and_iterates():
    from twinkle.data_format import user_data_get

    from swift.dev.builder.dataset import build_prompt_dataloader

    with pytest.raises(ValueError, match='at least one prompt'):
        build_prompt_dataloader([], seed=0)
    rows = [{'messages': [{'role': 'user', 'content': 'hi'}]}]
    with pytest.raises(ValueError, match='batch_size must be > 0'):
        build_prompt_dataloader(rows, seed=0, batch_size=0)

    # raw rows in, shaped when drawn: the prompt columns stay top-level, every other column is packed
    loader = build_prompt_dataloader([
        {
            'messages': [{
                'role': 'user',
                'content': 'a'
            }],
            'solution': '4'
        },
        {
            'messages': [{
                'role': 'user',
                'content': 'b'
            }],
            'solution': '5'
        },
    ],
                                     seed=42,
                                     batch_size=2)
    batch = next(iter(loader))
    # rows carry messages, their labels packed into user_data, and a partial batch is never dropped
    assert len(batch) == 2
    # user_data_get JSON-decodes the packed value, so the numeric-looking strings '4'/'5' come
    # back as the ints 4/5; the label survives packing and is retrievable.
    assert {user_data_get(row['user_data'], 'solution') for row in batch} == {4, 5}
    assert all('solution' not in row for row in batch)
    assert all(row['messages'][0]['role'] == 'user' for row in batch)


# ---------------------------------------------------------------- trajectory shaping


def test_to_trajectory_replaces_system_and_carries_mm_columns():
    from swift.dev.builder.dataset import to_trajectory
    from swift.dev.config import TemplateConfig

    messages = [{'role': 'system', 'content': 'old'}, {'role': 'user', 'content': 'hi'}]
    traj = to_trajectory({'images': ['x.png']}, messages, TemplateConfig(system='new'))
    # TemplateConfig.system REPLACES the row's system turn instead of stacking a second one
    assert [m['role'] for m in traj['messages']] == ['system', 'user']
    assert traj['messages'][0]['content'] == 'new'
    assert traj['images'] == ['x.png']

    # no system configured: messages pass through, empty mm columns are not invented
    traj = to_trajectory({}, messages, TemplateConfig())
    assert traj['messages'] == messages and 'images' not in traj


def test_split_prompt_and_reference_moves_trailing_assistant():
    from swift.dev.builder.dataset import split_prompt_and_reference
    from swift.dev.config import TemplateConfig

    rows = [
        {
            'messages': [
                {
                    'role': 'user',
                    'content': 'q1'
                },
                {
                    'role': 'assistant',
                    'content': 'a1'
                },
            ]
        },
        {
            'messages': [{
                'role': 'user',
                'content': 'q2'
            }]
        },
    ]
    trajectories, references = split_prompt_and_reference(rows, TemplateConfig())
    assert references == ['a1', None]
    # generation sees a prompt that stops BEFORE the answer
    assert [m['role'] for m in trajectories[0]['messages']] == ['user']
    assert trajectories[1]['messages'][0]['content'] == 'q2'
    # the input rows are not mutated
    assert rows[0]['messages'][-1]['role'] == 'assistant'


# ---------------------------------------------------------------- frozen auxiliary / ref model


def test_frozen_auxiliary_config_inherits_identity_only():
    from swift.dev.builder.model import frozen_auxiliary_distributed_config
    from swift.dev.config import DistributedConfig

    trainer = DistributedConfig(backend='megatron', mode='local', parallel_spec='dp2tp4', tensor_model_parallel_size=4)
    aux = frozen_auxiliary_distributed_config(trainer, 2, parallel_spec='tp2')
    # backend identity is inherited; the trainer's parallel layout and process count are NOT
    assert aux.backend == 'megatron' and aux.bridge_backend == trainer.bridge_backend
    assert aux.world_size == 2
    assert aux.parallel_spec == 'tp2'
    assert aux.tensor_model_parallel_size == DistributedConfig().tensor_model_parallel_size
    # RL never runs local: mode is forced to ray
    assert aux.mode == 'ray'


def test_build_ref_model_three_branches(monkeypatch):
    from swift.dev.builder import model as model_module
    from swift.dev.config import DistributedConfig, ModelConfig, TemplateConfig

    # disable_adapter without the policy model is a hard error (the shared-weights view IS the ref)
    with pytest.raises(ValueError, match='needs the policy model'):
        model_module.build_ref_model(
            name='ref',
            model_id=None,
            model_config=ModelConfig(model='m'),
            template=None,
            distributed_config=DistributedConfig(),
            disable_adapter=True)
    policy = object()
    assert model_module.build_ref_model(
        name='ref',
        model_id=None,
        model_config=ModelConfig(model='m'),
        template=None,
        distributed_config=DistributedConfig(),
        policy_model=policy,
        disable_adapter=True) is policy
    # an empty model_id means the channel is off
    assert model_module.build_ref_model(
        name='ref',
        model_id=None,
        model_config=ModelConfig(model='m'),
        template=None,
        distributed_config=DistributedConfig()) is None

    # the real build path: frozen dist config, its own remote group named after the channel,
    # and more than one frozen adapter is refused
    calls: Dict[str, Any] = {'order': []}

    class _Frozen:

        def freeze_parameters(self, **kwargs):
            calls['freeze'] = kwargs
            calls['order'].append('freeze')

        def set_eval_mode(self, enabled=True):
            calls['eval_mode'] = enabled
            calls['order'].append('eval_mode')

        def add_adapter_to_model(self, name, path, is_trainable):
            calls['adapter'] = (name, path, is_trainable)
            calls['order'].append('adapter')

        def set_processor(self, *a, **k):
            calls['processor'] = k

        def set_template(self, *a, **k):
            calls['template'] = a

    def fake_build_model(config, dist, train_config=None, **kwargs):
        calls['config'] = config
        calls['dist'] = dist
        calls['train_config'] = train_config
        calls['kwargs'] = kwargs
        return _Frozen()

    monkeypatch.setattr(model_module, 'build_model', fake_build_model)
    frozen = model_module.build_ref_model(
        name='teacher',
        model_id='teacher-id',
        model_config=ModelConfig(model='policy-id'),
        template='T',
        distributed_config=DistributedConfig(backend='megatron'),
        adapters=['/tmp/a'],
        model_type='qwen2',
        template_config=TemplateConfig())
    assert isinstance(frozen, _Frozen)
    assert calls['config'].model == 'teacher-id' and calls['config'].model_type == 'qwen2'
    assert calls['dist'].mode == 'ray' and calls['dist'].world_size == 1
    assert calls['kwargs']['remote_group'] == 'teacher'
    # an explicit model_type means cross-family: the policy's train_config must NOT ride along
    assert calls['train_config'] is None
    # the auxiliary model is frozen whole so mcore DDP skips the fp32 grad buffer
    assert calls['freeze'] == {'freeze_regex': '.*'}
    assert calls['eval_mode'] is True
    assert calls['adapter'] == ('teacher_adapter', '/tmp/a', False)
    assert calls['order'].index('adapter') < calls['order'].index('eval_mode')

    # template_config is guarded BEFORE the adapter-count check, so the multi-adapter refusal
    # must supply it to reach the 'exactly one frozen adapter' guard under test.
    with pytest.raises(ValueError, match='exactly one frozen adapter'):
        model_module.build_ref_model(
            name='teacher',
            model_id='t',
            model_config=ModelConfig(model='m'),
            template=None,
            distributed_config=DistributedConfig(),
            adapters=['a', 'b'],
            template_config=TemplateConfig())


# ---------------------------------------------------------------- reward model dispatch


def test_build_reward_model_dispatches_by_kind(monkeypatch):
    from twinkle.reward import FunctionWorker, GenerativeWorker

    from swift.dev.builder import reward as reward_module
    from swift.dev.config import DistributedConfig, ModelConfig, TemplateConfig
    from swift.dev.reward.scorer import ApiJudgeReward, RewardModel, RewardSpec

    common = dict(
        model_config=ModelConfig(model='policy'),
        template_config=TemplateConfig(),
        distributed_config=DistributedConfig(),
        rollout_config=SimpleNamespace())

    # api judge: no engine at all, a FunctionWorker around the endpoint client (the OpenAI client
    # it builds insists on a key, so give the env a fake one)
    monkeypatch.setenv('OPENAI_API_KEY', 'test-key')
    scorer = reward_module.build_reward_model(
        RewardSpec(kind='api', model_id='http://judge/v1'), engine_args={'model': 'gpt'}, **common)
    assert isinstance(scorer, FunctionWorker) and isinstance(scorer.fn, ApiJudgeReward)

    # generative_reuse shares the caller's sampler and does NOT own it
    sampler = object()
    scorer = reward_module.build_reward_model(
        RewardSpec(kind='generative_reuse', model_id='judge'), sampler=sampler, **common)
    assert isinstance(scorer, GenerativeWorker) and scorer.sampler is sampler

    # scalar: the frozen seq-cls model is wrapped, and spec.display_name stamps the metric column.
    # Placement rides the remote_group the frozen model is built on, not an attribute of the worker.
    monkeypatch.setattr(reward_module, '_build_frozen_reward_model', lambda *a, **k: (SimpleNamespace(), 'T'))
    spec = RewardSpec(kind='scalar', model_id='rm-0.6b')
    scorer = reward_module.build_reward_model(spec, remote_group='reward_0', **common)
    assert isinstance(scorer, FunctionWorker) and isinstance(scorer.fn, RewardModel)
    assert scorer.fn.display_name == 'rm-0.6b'
    # display_name falls back through adapter -> 'judge'
    assert RewardSpec(kind='scalar', adapter='/tmp/a').display_name == '/tmp/a'
    assert RewardSpec(kind='api').display_name == 'judge'


# ------------------------------------------------- frozen reward padding_free isolation (fix3a)


def _fake_frozen_reward_seams(monkeypatch):
    """Stub the heavy model/processor/template seams (NOT the changed padding_free logic), so the
    real _frozen_reward_setup runs its config processing. The fake build_template inherits
    padding_free from the config it is handed, mirroring the real builder, so the clearing is observable."""
    import swift.dev.builder as builder
    import swift.dev.model.loader as loader

    captured = {}

    def fake_resolve_model_info(model_id, **kwargs):
        return SimpleNamespace(model_type='qwen2', task_type='seq_cls', num_labels=1)

    def fake_load_model_processor(cfg, **kwargs):
        return None, SimpleNamespace()

    def fake_build_template(cfg, processor, task_type=None):
        captured['config'] = cfg
        return SimpleNamespace(padding_free=cfg.padding_free, max_length=cfg.max_length)

    monkeypatch.setattr(loader, 'resolve_model_info', fake_resolve_model_info)
    monkeypatch.setattr(builder, 'load_model_processor', fake_load_model_processor)
    monkeypatch.setattr(builder, 'build_template', fake_build_template)
    return captured


def test_frozen_reward_clears_policy_padding_free(monkeypatch):
    """fix3a: a frozen scalar RM scores inference-side rows; the policy's padding_free/packing (a
    training-only THD representation) must not leak into the reward template, even when the policy
    enables it. Both the handed config and the built template end up padding_free=False."""
    from swift.dev.builder.reward import _frozen_reward_setup
    from swift.dev.config import ModelConfig, TemplateConfig
    from swift.dev.reward.scorer import RewardSpec

    captured = _fake_frozen_reward_seams(monkeypatch)
    spec = RewardSpec(kind='scalar', model_id='rm', task_type='seq_cls', num_labels=1)
    policy_template = TemplateConfig(padding_free=True, max_length=4096)
    _, template, _ = _frozen_reward_setup(spec, ModelConfig(model='policy'), policy_template)
    assert template.padding_free is False, 'the frozen reward template must drop the policy packing'
    assert captured['config'].padding_free is False, 'the config handed to build_template is cleared too'
    assert captured['config'].max_length is None
    assert policy_template.padding_free is True, 'the policy template config is copied, not mutated'


def test_a13_reverse_without_clear_padding_free_leaks(monkeypatch):
    """Reverse control for fix3a: revert the two padding_free=False assignments (test-local source
    revert, product untouched); the policy's padding_free=True then leaks into the reward template."""
    import inspect
    import textwrap

    import swift.dev.builder.reward as reward_mod
    from swift.dev.config import ModelConfig, TemplateConfig
    from swift.dev.reward.scorer import RewardSpec

    captured = _fake_frozen_reward_seams(monkeypatch)
    src = inspect.getsource(reward_mod._frozen_reward_setup)
    marker_a = '    reward_template_config.padding_free = False\n'
    marker_b = '    reward_template.padding_free = False\n'
    assert marker_a in src and marker_b in src, 'fix3a absent from product source; control cannot be installed'
    reverted = src.replace(marker_a, '').replace(marker_b, '')
    namespace = dict(vars(reward_mod))
    exec(
        compile('from __future__ import annotations\n' + textwrap.dedent(reverted), '<reverted _frozen_reward_setup>',
                'exec'), namespace)
    reverted_fn = namespace['_frozen_reward_setup']
    monkeypatch.setattr(reward_mod, '_frozen_reward_setup', reverted_fn)
    assert reward_mod._frozen_reward_setup is reverted_fn, 'reverse control not installed'

    spec = RewardSpec(kind='scalar', model_id='rm', task_type='seq_cls', num_labels=1)
    _, template, _ = reverted_fn(spec, ModelConfig(model='policy'), TemplateConfig(padding_free=True, max_length=4096))
    assert template.padding_free is True, 'without the clearing the policy padding_free leaks into the RM template'
    assert captured['config'].padding_free is True


# ---------------------------------------------------------------- engine args / sampling


def test_build_engine_args_prefix_stripping():
    from swift.dev.builder.sampler import build_engine_args
    from swift.dev.config import InferConfig, RolloutConfig

    # 'pt' is an alias; the transformers engine only takes the batch ceiling
    assert build_engine_args('pt', InferConfig(max_batch_size=8), RolloutConfig()) == {'max_batch_size': 8}

    rollout = RolloutConfig(
        vllm_gpu_memory_utilization=0.5,
        vllm_enforce_eager=True,
        vllm_engine_kwargs={'override_me': 1},
        sglang_mem_fraction_static=0.7)
    args = build_engine_args('vllm', None, rollout)
    # the backend prefix is stripped off every non-None vllm_* field
    assert args['gpu_memory_utilization'] == 0.5 and args['enforce_eager'] is True
    # the other backend's knobs never leak across
    assert 'mem_fraction_static' not in args and not any(k.startswith(('vllm_', 'sglang_')) for k in args)
    # engine_kwargs is merged verbatim and its own key is excluded from the prefix sweep
    assert args['override_me'] == 1 and 'engine_kwargs' not in args


@pytest.mark.parametrize('backend,rollout', [
    ('vllm', dict(vllm_tensor_parallel_size=1, vllm_data_parallel_size=4)),
    ('sglang', dict(rollout_sampler='sglang', sglang_tp_size=1, sglang_dp_size=4)),
])
def test_judge_engine_never_inherits_the_sampler_dp(backend, rollout):
    """RL runs one judge actor per reward rank, each on its own card(s): the sampler's dp (one
    replica per trainer card under colocate) would start that many replicas inside every actor."""
    from swift.dev.builder.reward import _shaped_engine_args
    from swift.dev.config import RolloutConfig

    shaped = _shaped_engine_args(backend, RolloutConfig(**rollout), None)
    assert shaped['data_parallel_size'] == 1
    # an explicit judge engine arg still wins over the default
    assert _shaped_engine_args(backend, RolloutConfig(**rollout), {'data_parallel_size': 2})['data_parallel_size'] == 2


def test_judge_engine_args_of_the_transformers_backend_carry_no_dp():
    from swift.dev.builder.reward import _shaped_engine_args
    from swift.dev.config import RolloutConfig

    assert 'data_parallel_size' not in _shaped_engine_args('transformers', RolloutConfig(), None)


def test_template_engine_kwargs_fill_only_missing_vllm_keys():
    from types import SimpleNamespace

    from swift.dev.builder.sampler import _template_engine_kwargs

    template = SimpleNamespace(prepare_engine_kwargs=lambda: {'chat_template_kwargs': {'enable_thinking': False}})
    kwargs = {}
    _template_engine_kwargs(template, 'vllm', kwargs)
    assert kwargs == {'chat_template_kwargs': {'enable_thinking': False}}
    # An explicit engine kwarg is the user's: the template only fills what is absent.
    explicit = {'chat_template_kwargs': {'enable_thinking': True}}
    _template_engine_kwargs(template, 'vllm', explicit)
    assert explicit == {'chat_template_kwargs': {'enable_thinking': True}}
    # Other engines and a missing template leave the kwargs untouched.
    other = {}
    _template_engine_kwargs(template, 'sglang', other)
    _template_engine_kwargs(None, 'vllm', other)
    assert other == {}


def test_to_sampling_params_maps_and_rejects():
    from swift.dev.builder.sampler import to_sampling_params
    from swift.dev.config import GenerationConfig

    gen = GenerationConfig(
        max_new_tokens=64,
        temperature=0.7,
        top_k=20,
        top_p=0.9,
        repetition_penalty=1.1,
        stop_words=['<|end|>'],
        logprobs=True,
        top_logprobs=5)
    params = to_sampling_params(gen)
    assert params.max_tokens == 64 and params.temperature == 0.7
    assert params.top_k == 20 and params.top_p == 0.9 and params.repetition_penalty == 1.1
    assert params.stop == ['<|end|>']
    # logprobs + top_logprobs collapse into ONE int (vLLM semantics)
    assert params.logprobs == 5
    # overrides win over the generation config
    assert to_sampling_params(gen, temperature=0.0).temperature == 0.0
    # unset fields stay at twinkle's defaults
    to_sampling_params(None)  # no generation config: twinkle defaults stand, nothing raises

    with pytest.raises(ValueError, match='num_beams'):
        to_sampling_params(GenerationConfig(num_beams=2))
    with pytest.raises(ValueError, match='structured_outputs_regex'):
        to_sampling_params(GenerationConfig(structured_outputs_regex='[0-9]+'))


def test_rollout_sampling_params_shares_the_infer_mapping():
    """The rollout's sampling knobs share the infer mapping (repetition_penalty, logprobs,
    top_k=0 -> -1) and run the same unsupported-knob refusals -- no second hand-kept copy."""
    from swift.dev.builder.sampler import sampling_params_dict
    from swift.dev.builder.streaming import rollout_sampling_params
    from swift.dev.config import GenerationConfig

    gen = GenerationConfig(
        max_new_tokens=64,
        temperature=0.7,
        top_k=0,
        top_p=0.9,
        repetition_penalty=1.1,
        stop_words=['<|end|>'],
        logprobs=True,
        top_logprobs=5)
    expected = {
        'max_tokens': 64,
        'temperature': 0.7,
        'top_k': -1,
        'top_p': 0.9,
        'repetition_penalty': 1.1,
        'stop': ['<|end|>'],
        'logprobs': 5
    }
    assert rollout_sampling_params(64, gen) == expected == sampling_params_dict(gen, max_tokens=64)
    # no budget: no OVERRIDE is applied -- max_new_tokens still maps to max_tokens=64 through
    # the shared mapping (the unset key is the override, not the mapped generation knob).
    assert rollout_sampling_params(None, gen) == sampling_params_dict(gen)
    assert rollout_sampling_params(None, gen)['max_tokens'] == 64
    for rejected in (GenerationConfig(num_beams=2), GenerationConfig(structured_outputs_regex='[0-9]+')):
        with pytest.raises(ValueError):
            rollout_sampling_params(64, rejected)


def test_rollout_sampling_params_takes_the_overrides_a_role_passes():
    """The distillation rollout passes its own sampling temperature through **overrides;
    the signature must stay open and overrides must win over the generation knobs."""
    from swift.dev.builder.streaming import rollout_sampling_params
    from swift.dev.config import GenerationConfig

    gen = GenerationConfig(temperature=0.7, top_p=0.9)
    params = rollout_sampling_params(32, gen, temperature=0.3)
    assert params['temperature'] == 0.3 and params['top_p'] == 0.9 and params['max_tokens'] == 32


def test_distill_sampling_params_reads_generation_temperature():
    """GKD rollout and loss share GenerationConfig.temperature; unset means v4's default 1.0."""
    from types import SimpleNamespace

    from swift.dev.config import GenerationConfig
    from swift.dev.recipe.distill.assembly import distill_sampling_params

    rl = SimpleNamespace(max_completion_length=64)
    gen = GenerationConfig(temperature=0.7, top_k=0)
    params = distill_sampling_params(rl, gen)
    assert params['temperature'] == 0.7 and params['top_k'] == -1 and params['max_tokens'] == 64
    assert distill_sampling_params(rl, GenerationConfig())['temperature'] == 1.0
    assert distill_sampling_params(rl, None)['temperature'] == 1.0


@pytest.mark.parametrize('temperature', [0, -0.1, float('nan')])
def test_effective_temperature_rejects_non_positive_or_nan(temperature):
    from swift.dev.config import GenerationConfig
    from swift.dev.config.process import effective_temperature

    with pytest.raises(ValueError, match='temperature must be > 0'):
        effective_temperature(GenerationConfig(temperature=temperature))


def test_engine_args_for_a_command_without_an_infer_config():
    """No InferConfig means no batch ceiling: ``build_engine_args('transformers', None, ...)``
    keeps the engine's own default instead of reading ``max_batch_size`` off None."""
    from swift.dev.builder.sampler import build_engine_args
    from swift.dev.config import InferConfig, RolloutConfig

    assert build_engine_args('transformers', None, RolloutConfig()) == {}
    # InferConfig carries no ``model`` field (the served id lives on ModelConfig); a non-default
    # ceiling proves the value is passed through, not hardcoded.
    infer_config = InferConfig(max_batch_size=4)
    assert build_engine_args('pt', infer_config, RolloutConfig()) == {'max_batch_size': 4}


def test_sampled_texts_groups_per_input():
    from swift.dev.builder.sampler import sampled_texts

    responses = [
        SimpleNamespace(sequences=[SimpleNamespace(
            decoded='a1'), SimpleNamespace(decoded='a2')]),
        SimpleNamespace(sequences=[SimpleNamespace(decoded='b1')]),
    ]
    assert sampled_texts(responses) == [['a1', 'a2'], ['b1']]
    assert sampled_texts([]) == []


# ---------------------------------------------------------------- RL sampler placement


def test_build_rl_sampler_placement_and_replay_knob(monkeypatch):
    from swift.dev.config import ModelConfig, RolloutConfig, TunerConfig
    from swift.dev.recipe import utils as recipe_utils

    calls: List[Dict[str, Any]] = []

    def fake_build_sampler(model_config, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(**kwargs)

    monkeypatch.setattr('swift.dev.builder.build_sampler', fake_build_sampler)
    monkeypatch.setattr('swift.dev.builder.build_engine_args', lambda *a, **k: {})

    model_config = ModelConfig(model='m')
    template = SimpleNamespace()

    # colocate: sleep knob pinned; the sampler keeps its own group and replica mesh (device overlap
    # with the MODEL is decided by the group plan, not by dropping remote_group here).
    rollout = RolloutConfig(rollout_sampler='vllm', vllm_data_parallel_size=2)
    recipe_utils.build_rl_sampler(model_config=model_config, rollout_config=rollout, template=template, colocate=True)
    kw = calls[-1]
    assert kw['engine_args']['enable_sleep_mode'] is True
    assert kw['remote_group'] == 'sampler' and kw['device_mesh'].data_world_size == 2

    # standalone: its own DP-sized mesh in the sampler group
    recipe_utils.build_rl_sampler(model_config=model_config, rollout_config=rollout, template=template)
    kw = calls[-1]
    assert kw['remote_group'] == 'sampler' and kw['device_mesh'].data_world_size == 2

    # sglang reads its own replica knob and pins the memory saver instead of sleep mode
    sg = RolloutConfig(rollout_sampler='sglang', sglang_dp_size=3)
    recipe_utils.build_rl_sampler(model_config=model_config, rollout_config=sg, template=template, colocate=True)
    kw = calls[-1]
    assert kw['engine_args']['enable_memory_saver'] is True and 'enable_sleep_mode' not in kw['engine_args']

    # the replay knob rides the value passed in -- it must NOT be read from
    # rollout_config.enable_sampling_replay, a field RolloutConfig does not have
    recipe_utils.build_rl_sampler(
        model_config=model_config, rollout_config=RolloutConfig(), template=template, enable_sampling_replay=True)
    assert calls[-1]['engine_args']['enable_sampling_replay'] is True
    recipe_utils.build_rl_sampler(model_config=model_config, rollout_config=RolloutConfig(), template=template)
    assert 'enable_sampling_replay' not in calls[-1]['engine_args']

    # a resource plan sizes the replica pool and stamps the elastic instance id
    plan = SimpleNamespace(sampler=SimpleNamespace(replica_count=4))
    recipe_utils.build_rl_sampler(
        model_config=model_config, rollout_config=RolloutConfig(), template=template, resource_plan=plan)
    kw = calls[-1]
    assert kw['instance_id'] == 'adaptive-sampler' and kw['device_mesh'].data_world_size == 4


def test_build_model_torch_dtype_overrides_on_a_copy(monkeypatch, tmp_path):
    """build_model's torch_dtype override must land on a COPY of the caller's ModelConfig."""
    from swift.dev.builder import model as model_module
    from swift.dev.config import DistributedConfig, ModelConfig

    seen: Dict[str, Any] = {}

    def fake_build(cfg, *args, **kwargs):
        seen['cfg'] = cfg
        return SimpleNamespace()

    monkeypatch.setattr(model_module, '_build_transformers_model', fake_build)
    # a local dir short-circuits the hub download the build does first
    model_dir = tmp_path / 'model'
    model_dir.mkdir()
    mc = ModelConfig(model=str(model_dir), torch_dtype='bfloat16')
    model_module.build_model(mc, DistributedConfig(), torch_dtype='float16')
    assert seen['cfg'].torch_dtype == 'float16'
    # the caller's config is untouched -- the override rode a copy
    assert mc.torch_dtype == 'bfloat16'


@pytest.mark.parametrize('mode', ['local', 'ray'])
@pytest.mark.parametrize('world,sp', [(2, 2), (4, 2), (4, 4)])
def test_fsdp_ulysses_mesh_layout(monkeypatch, mode, world, sp):
    from swift.dev.builder.model import build_dp_mesh
    from swift.dev.config import DistributedConfig

    monkeypatch.setattr('twinkle.utils.Platform.get_world_size', staticmethod(lambda: world))
    # No layout of its own: a ray driver takes its card count from NPROC_PER_NODE, a local run from torchrun.
    monkeypatch.setenv('NPROC_PER_NODE', str(world))
    monkeypatch.delenv('WORLD_SIZE', raising=False)
    config = DistributedConfig(mode=mode, fsdp='full_shard')
    mesh = build_dp_mesh(config, sp)
    assert mesh.ulysses_size == sp
    assert mesh.fsdp_world_size == world
    assert mesh.data_world_size == world // sp
    assert mesh.mesh.size == world


@pytest.mark.parametrize('spec', ['dp1fsdp4ul1', 'dp1fsdp4ul4'])
def test_parallel_spec_rejects_mismatched_sp(spec):
    from swift.dev.builder.model import build_dp_mesh
    from swift.dev.config import DistributedConfig

    config = DistributedConfig(mode='ray', parallel_spec=spec, fsdp='full_shard')
    with pytest.raises(ValueError, match='ulysses_size'):
        build_dp_mesh(config, 2)


def test_parallel_spec_accepts_matching_sp():
    from swift.dev.builder.model import build_dp_mesh
    from swift.dev.config import DistributedConfig

    config = DistributedConfig(mode='ray', parallel_spec='dp1fsdp4ul2', fsdp='full_shard')
    mesh = build_dp_mesh(config, 2)
    assert mesh.ulysses_size == 2
    assert mesh.data_world_size == 2


@pytest.mark.parametrize('mode', ['ray', 'local'])
def test_hf_sp_loader_mesh_ownership(mode):
    from swift.dev.builder.dataset import _twinkle_loader_layout
    from swift.dev.config import DistributedConfig

    mesh = SimpleNamespace(data_world_size=2)
    batch, loader_mesh = _twinkle_loader_layout(DistributedConfig(mode=mode), 3, mesh)
    assert batch == 6
    assert loader_mesh is (None if mode == 'ray' else mesh)


def test_build_engine_args_applies_the_sampler_layout_where_the_sampler_is_the_run():
    """infer / eval / deploy hand their DistributedConfig in: parallel_spec (else the engine's own
    size knobs) becomes the engine's tensor/pipeline width, the mesh holds the replicas, and the
    engine's own kwargs stay the last word. An RL rollout hands none in and is untouched."""
    from swift.dev.builder.sampler import build_engine_args
    from swift.dev.config import DistributedConfig, InferConfig, RolloutConfig

    args = build_engine_args('vllm', None, RolloutConfig(), DistributedConfig(parallel_spec='tp2pp2'))
    assert (args['tensor_parallel_size'], args['pipeline_parallel_size'], args['data_parallel_size']) == (2, 2, 1)
    # the size knobs alone spell the same layout; the engine's data parallelism gives way to the workers
    args = build_engine_args('vllm', None, RolloutConfig(vllm_tensor_parallel_size=4, vllm_data_parallel_size=2),
                             DistributedConfig(parallel_spec='dp2tp4'))
    assert (args['tensor_parallel_size'], args['data_parallel_size']) == (4, 1)
    # SGLang keeps its short pipeline name
    args = build_engine_args('sglang', None, RolloutConfig(), DistributedConfig(parallel_spec='tp2pp2'))
    assert (args['tensor_parallel_size'], args['pp_size']) == (2, 2) and 'pipeline_parallel_size' not in args
    # the engine's own kwargs win over the layout, as over the size knobs
    args = build_engine_args('vllm', None, RolloutConfig(vllm_engine_kwargs={'tensor_parallel_size': 4}),
                             DistributedConfig(parallel_spec='tp2'))
    assert args['tensor_parallel_size'] == 4
    # an in-process run declares no cards: the engine keeps its own data parallelism
    args = build_engine_args('vllm', None, RolloutConfig(vllm_data_parallel_size=2), DistributedConfig(mode='local'))
    assert args['data_parallel_size'] == 2
    # no DistributedConfig (an RL rollout): nothing is derived
    assert build_engine_args('vllm', None, RolloutConfig())['tensor_parallel_size'] == 1
    # transformers takes no parallel width at all
    assert build_engine_args('transformers', InferConfig(max_batch_size=8), RolloutConfig(),
                             DistributedConfig(parallel_spec='dp2')) == {
                                 'max_batch_size': 8
                             }
