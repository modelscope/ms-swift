# Copyright (c) ModelScope Contributors. All rights reserved.
import asyncio
import pytest


# compute_advantages: the dev entry delegating to twinkle.advantage
class TestComputeAdvantages:
    """The group advantage reuses the twinkle estimator (no dev-side fork); the group scale
    zero-centers and divides by the UNBIASED (sample) std, and the entry validates its knobs."""

    def test_group_scale_uses_unbiased_std(self):
        """rewards [1,2,3,4], one group of 4: mean 2.5, sample std sqrt(5/3) -- hand-computed oracle
        (a population-std fork would give sqrt(1.25) and shift every value)."""
        from twinkle.advantage import compute_advantages

        std = (5.0 / 3.0)**0.5
        oracle = [(r - 2.5) / std for r in (1.0, 2.0, 3.0, 4.0)]
        assert list(compute_advantages([1.0, 2.0, 3.0, 4.0], num_generations=4,
                                       scale_rewards='group')) == pytest.approx(oracle)

    def test_groups_are_independent(self):
        """Two groups of 2 zero-center within their OWN group, not across the batch (scale='none'
        isolates the centering; group [10, 30] centers to +-10, a batch-wide center would not)."""
        from twinkle.advantage import compute_advantages

        out = list(compute_advantages([0.0, 2.0, 10.0, 30.0], num_generations=2, scale_rewards='none'))
        assert out == pytest.approx([-1.0, 1.0, -10.0, 10.0])

    @pytest.mark.parametrize(
        'kwargs',
        [
            dict(reward_weights=[1.0, 2.0]),  # 2 weights for 1 function
            dict(advantage_estimator='nope'),  # unknown estimator
            dict(num_generations=3),  # 4 rewards do not split into groups of 3
            dict(kl_in_reward=True, beta=0.1),  # KL-in-reward without kl_values
        ])
    def test_validation_rejects_bad_knobs(self, kwargs):
        from twinkle.advantage import compute_advantages

        with pytest.raises((ValueError, TypeError)):
            compute_advantages([1.0, 2.0, 3.0, 4.0], num_generations=4, **kwargs)


# The estimator family, each resolved through compute_advantages, hand-computed
@pytest.mark.parametrize(
    'estimator, kwargs, oracle',
    [
        # rloo: r_i - mean(other three) = [1-3, 2-7/3, 3-5/3, 4-1]
        ('rloo', {}, [-2.0, -2.0 / 3.0, 2.0 / 3.0, 2.0]),
        # reinforce++: plain group centering, no length term
        ('reinforce_plus_plus', {}, [-1.5, -0.5, 0.5, 1.5]),
        # opo: length-weighted baseline = sum(r*l)/sum(l) = 30/10 = 3 -> r - 3
        ('opo', dict(response_lengths=[1, 2, 3, 4]), [-2.0, -1.0, 0.0, 1.0]),
        # gpg: group-centered (f_norm=1 default)
        ('gpg', {}, [-1.5, -0.5, 0.5, 1.5]),
        # remax: reward - baseline, baselines all 0 -> reward itself
        ('remax', dict(reward_baselines=[0.0, 0.0, 0.0, 0.0]), [1.0, 2.0, 3.0, 4.0]),
    ])
def test_advantage_estimator_family(estimator, kwargs, oracle):
    """Every estimator resolves through the same entry and matches its hand-computed formula
    (scale='none' isolates the estimator from the std normalization)."""
    from twinkle.advantage import compute_advantages

    out = compute_advantages([1.0, 2.0, 3.0, 4.0],
                             num_generations=4,
                             scale_rewards='none',
                             advantage_estimator=estimator,
                             **kwargs)
    assert list(out) == pytest.approx(oracle)


# get_reward_funcs: resolve registered names and raw callables
class TestGetRewardFuncs:

    def test_registered_name_resolves_to_wrapped_callable(self):
        """'accuracy' resolves through the registry to a MathAccuracy instance wrapped for sync
        calling, and the metric label keeps the registry display name."""
        from swift.dev.reward.reward import _AwaitableToSync, get_reward_funcs

        funcs, names = get_reward_funcs(['accuracy'])
        assert names == ['MathAccuracy']
        assert isinstance(funcs[0], _AwaitableToSync)
        assert callable(funcs[0])

    def test_plain_callable_is_accepted_and_wrapped(self):
        """A raw callable is accepted without registration, wrapped for sync calling (it may be
        async), and keeps its own metric label."""
        from swift.dev.reward.reward import _AwaitableToSync, get_reward_funcs

        def my_reward(completions, **kwargs):
            return [0.0 for _ in completions]

        funcs, names = get_reward_funcs([my_reward])
        assert isinstance(funcs[0], _AwaitableToSync)
        assert funcs[0](['a', 'b']) == [0.0, 0.0]  # delegates to the original callable
        assert names == ['my_reward']


# is_registered_reward: the input states every channel dispatches on
@pytest.mark.parametrize(
    'spec, expected',
    [
        ('accuracy', True),  # a registered rule name
        ('not_a_registered_reward', False),  # an unknown string is a MODEL id, never a rule
        (None, False),
    ])
def test_is_registered_reward_string_states(spec, expected):
    from swift.dev.reward.reward import is_registered_reward

    assert is_registered_reward(spec) is expected


def test_is_registered_reward_class_and_callable_states():
    from swift.dev.reward.reward import RewardRule, is_registered_reward
    from swift.dev.reward.rules import MathAccuracy

    assert is_registered_reward(RewardRule) is True  # a Reward subclass is a rule
    assert is_registered_reward(MathAccuracy) is True
    assert is_registered_reward(lambda completions, **kw: [0.0]) is True  # any callable is a rule
    assert is_registered_reward(object) is True  # every class is callable -> a rule
    assert is_registered_reward(42) is False  # a plain value is neither


# _AwaitableToSync: the async-reward seam
class TestAwaitableToSync:

    def test_sync_passthrough(self):
        """A sync reward's list passes through untouched (no event loop is spun up)."""
        from swift.dev.reward.reward import _AwaitableToSync

        def sync_reward(completions, **kwargs):
            return [float(len(c)) for c in completions]

        wrapped = _AwaitableToSync(sync_reward)
        assert wrapped(['ab', 'c']) == [2.0, 1.0]

    def test_async_resolved_via_asyncio_run(self):
        """An ``async def`` reward is resolved to completion: the coroutine's awaited value, not the
        coroutine object, comes back."""
        from swift.dev.reward.reward import _AwaitableToSync

        async def async_reward(completions, **kwargs):
            await asyncio.sleep(0)
            return [float(len(c)) for c in completions]

        wrapped = _AwaitableToSync(async_reward)
        assert wrapped(['ab', 'c']) == [2.0, 1.0]

    def test_display_name_preserved(self):
        """The wrapper's __name__ keeps the reward's metric label (display_name reads it first)."""
        from swift.dev.reward.reward import _AwaitableToSync

        def my_custom_reward(completions, **kwargs):
            return [0.0]

        wrapped = _AwaitableToSync(my_custom_reward)
        assert wrapped.__name__ == 'my_custom_reward'


# The privileged teacher views (RLSD / SDAR / OPSD shared tail)
class _StubPrivilegedTemplate:
    """Stands in for the dev Template: records the encoded row and the mode, exposes exactly
    ``len(response_ids)`` trainable label positions so the alignment check can pass or fail on cue."""

    def __init__(self, trainable_positions=3, response_ids=None):
        self.modes = []
        self.rows = []
        self._trainable = trainable_positions
        # encode_privileged_feature appends the assistant turn carrying the ids; a direct
        # encode_privileged_view call hands the messages alone, so the ids come from here instead.
        self._response_ids = response_ids

    def set_mode(self, mode):
        self.modes.append(mode)

    def encode(self, row):
        self.rows.append(row)
        # The align-check compares each trainable label against the student's response id verbatim,
        # so the trainable tail must BE those ids; truncating to _trainable makes a count mismatch.
        messages = row.get('messages') or []
        from_row = (messages[-1].get('content') if messages and messages[-1].get('role') == 'assistant' else None)
        response_ids = self._response_ids if self._response_ids is not None else (from_row or [])
        labels = [-100] * 2 + list(response_ids)[:self._trainable]
        return {'input_ids': [1, 2, 3, 4, 5], 'labels': labels}


class TestEncodePrivilegedView:

    def test_encodes_in_train_mode_and_checks_alignment(self):
        """The shared response ids encode under a train-mode COPY of the template; the encoded
        feature must expose exactly one trainable position per response id (teacher and student score
        identical tokens)."""
        from swift.dev.utils.scoring import encode_privileged_view

        template = _StubPrivilegedTemplate(trainable_positions=3, response_ids=[11, 12, 13])
        feature = encode_privileged_view(template, [{'role': 'user', 'content': 'q'}], [11, 12, 13])
        assert feature['labels'] == [-100, -100, 11, 12, 13]
        assert template.modes == ['train']  # the copy is switched to train; row seen once
        assert template.rows[0]['add_eos'] is False  # the assistant turn is exactly response_ids

    def test_response_count_mismatch_is_a_hard_error(self):
        """A tokenizer/template difference changing the response-token count silently mis-scores
        teacher vs student -- raise instead of truncating."""
        from swift.dev.utils.scoring import encode_privileged_view

        template = _StubPrivilegedTemplate(trainable_positions=2)  # 2 trainable vs 3 response ids
        with pytest.raises(RuntimeError, match='response-token count'):
            encode_privileged_view(template, [{'role': 'user', 'content': 'q'}], [11, 12, 13])

    def test_missing_template_rejected(self):
        from swift.dev.utils.scoring import encode_privileged_view

        with pytest.raises(ValueError, match='template'):
            encode_privileged_view(None, [{'role': 'user', 'content': 'q'}], [11])


class TestEncodePrivilegedFeature:

    def test_single_turn_privileged_construction(self):
        """The FIRST user turn's content becomes the teacher prompt, the student's response ids
        ride the appended assistant turn verbatim, and the shared align-check tail runs."""
        from swift.dev.utils.scoring import encode_privileged_feature

        template = _StubPrivilegedTemplate(trainable_positions=2)
        feature = encode_privileged_feature(
            template, [{
                'role': 'user',
                'content': 'original question'
            }],
            teacher_prompt='privileged teacher hint',
            response_ids=[21, 22])
        assert feature['labels'] == [-100, -100, 21, 22]
        row = template.rows[0]
        assert row['messages'] == [
            {
                'role': 'user',
                'content': 'privileged teacher hint'
            },
            {
                'role': 'assistant',
                'content': [21, 22]
            },  # ids verbatim, not text
        ]

    def test_requires_a_user_turn(self):
        from swift.dev.utils.scoring import encode_privileged_feature

        with pytest.raises(ValueError, match='user turn'):
            encode_privileged_feature(_StubPrivilegedTemplate(), [{'role': 'system', 'content': 's'}], 'teacher', [1])


# Channel split and companion alignment
class TestSplitChannel:

    def test_mixed_channel_splits_rules_and_model_ids(self):
        """is_registered_reward decides the split -- registered names stay rules, unknown strings
        are model ids; order is preserved within each half."""
        from swift.dev.reward.scorer import split_channel

        rules, model_ids = split_channel(['accuracy', 'format', 'openai/gpt-oss-20b'])
        assert rules == ['accuracy', 'format']
        assert model_ids == ['openai/gpt-oss-20b']

    def test_all_rules_channel_has_no_model_ids(self):
        from swift.dev.reward.scorer import split_channel

        assert split_channel(['accuracy', 'format']) == (['accuracy', 'format'], [])


class TestResolveChannelCompanions:

    def test_companion_must_align_with_model_ids(self):
        """Companion lists carry exactly one entry per model id in the channel; a mismatched length
        is rejected (a silently misaligned adapter/model_type would target the wrong model)."""
        from swift.dev.reward.scorer import ChannelCompanions, resolve_channel

        companions = ChannelCompanions(model_types=['a', 'b'])  # 2 entries, 0 model ids
        with pytest.raises(ValueError, match='model_type'):
            resolve_channel(['accuracy'], companions, channel='orm', sampler_model=None, backend='transformers')

    def test_multiple_model_ids_resolve_with_per_model_specs(self):
        """Several reward models resolve in one channel (http ids take the API path, no hub read);
        the typed order survives and each spec carries its OWN positional parallel layout."""
        from swift.dev.reward.scorer import ChannelCompanions, resolve_channel

        plan = resolve_channel(['accuracy', 'http://rm-a:8000/v1', 'http://rm-b:8000/v1'],
                               ChannelCompanions(parallel_spec=['dp1', 'dp2']),
                               channel='orm',
                               sampler_model=None,
                               backend='transformers')
        assert plan.entries[0] == 'accuracy' and plan.rules == ['accuracy']
        assert [spec.model_id for spec in plan.specs] == ['http://rm-a:8000/v1', 'http://rm-b:8000/v1']
        assert [spec.parallel_spec for spec in plan.specs] == ['dp1', 'dp2']
        assert all(spec.kind == 'api' for spec in plan.specs)

    def test_duplicate_model_id_rejected(self):
        """One (base, adapter) slot scores once per channel; a repeat would double-count its score."""
        from swift.dev.reward.scorer import ChannelCompanions, resolve_channel

        with pytest.raises(ValueError, match=r'repeats a \(model, adapter\)'):
            resolve_channel(['http://rm-a:8000/v1', 'http://rm-a:8000/v1'],
                            ChannelCompanions(),
                            channel='orm',
                            sampler_model=None,
                            backend='transformers')

    def test_multiple_bases_each_with_adapter_resolve(self, monkeypatch):
        """N base ids align 1:1 with N adapters -- several LoRA judges on DIFFERENT bases are legal
        (each its own engine); the old single-base LoRA guard must not refuse this shape. Local base
        ids: an api endpoint serves its own weights and refuses a LoRA slot."""
        import swift.dev.reward.scorer as scorer
        from swift.dev.reward.scorer import ChannelCompanions, RewardSpec, resolve_channel

        monkeypatch.setattr(scorer, 'resolve_reward_model',
                            lambda value, adapter, *a, **kw: RewardSpec('scalar', model_id=value, adapter=adapter))
        plan = resolve_channel(['rm-a', 'rm-b'],
                               ChannelCompanions(adapters=['adapter-a', 'adapter-b']),
                               channel='orm',
                               sampler_model=None,
                               backend='transformers')
        assert [(s.model_id, s.adapter) for s in plan.specs] == [('rm-a', 'adapter-a'), ('rm-b', 'adapter-b')]

    def test_lora_adapter_with_one_model_still_resolves(self, monkeypatch):
        """The single-base guard must not widen to the supported shape: one model id + its adapter."""
        import swift.dev.reward.scorer as scorer
        from swift.dev.reward.scorer import ChannelCompanions, RewardSpec, resolve_channel

        monkeypatch.setattr(scorer, 'resolve_reward_model',
                            lambda value, adapter, *a, **kw: RewardSpec('scalar', model_id=value, adapter=adapter))
        plan = resolve_channel(['rm-a'],
                               ChannelCompanions(adapters=['adapter-a']),
                               channel='orm',
                               sampler_model=None,
                               backend='transformers')
        assert plan.specs[0].adapter == 'adapter-a'

    def test_parallel_spec_length_mismatch_rejected(self):
        """A layout list that neither broadcasts (one entry) nor aligns (one per model) is refused
        rather than silently truncated."""
        from swift.dev.reward.scorer import ChannelCompanions, resolve_channel

        with pytest.raises(ValueError, match='parallel_spec must carry'):
            resolve_channel(['http://rm-a:8000/v1'],
                            ChannelCompanions(parallel_spec=['dp1', 'dp2']),
                            channel='orm',
                            sampler_model=None,
                            backend='transformers')

    def test_rules_only_plan_preserves_typed_order(self):
        """The plan keeps the user's typed order (that is what *_weights align against)."""
        from swift.dev.reward.scorer import ChannelCompanions, resolve_channel

        plan = resolve_channel(['format', 'accuracy'],
                               ChannelCompanions(),
                               channel='orm',
                               sampler_model=None,
                               backend='transformers')
        assert plan.entries == ['format', 'accuracy']  # typed names preserved, in order
        assert plan.rules == plan.entries and plan.specs == []  # all rules, no model specs


# aligned_parallel_specs: the broadcast/align helper every reward-model layout goes through
@pytest.mark.parametrize(
    'spec, n, expected',
    [
        (None, 2, [None, None]),  # all-default
        ('dp2', 2, ['dp2', 'dp2']),  # legacy single-string spelling broadcasts
        (['dp2'], 2, ['dp2', 'dp2']),  # the CLI's nargs='+' single value broadcasts too
        (['dp1', 'dp2'], 2, ['dp1', 'dp2']),  # positional alignment
        (['dp1', 'dp2'], 1, ValueError),  # 2 layouts, 1 model: neither broadcast nor align
        (['dp1', 'dp2', 'dp3'], 2, ValueError),  # too many
        ([], 2, ValueError),  # empty list is not None
    ])
def test_aligned_parallel_specs(spec, n, expected):
    from swift.dev.reward.scorer import aligned_parallel_specs

    if expected is ValueError:
        with pytest.raises(ValueError, match='parallel_spec must carry'):
            aligned_parallel_specs(spec, n)
    else:
        assert aligned_parallel_specs(spec, n) == expected


# Single base broadcasting to N adapters: the adapter list defines the scoring slots.
class TestMultiAdapterSlots:

    @pytest.fixture(autouse=True)
    def _no_hub_resolve(self, monkeypatch):
        # A LoRA slot needs a LOCAL base (an api endpoint refuses adapters); stub the kind resolution
        # so the slot plumbing stays testable without a hub read.
        import swift.dev.reward.scorer as scorer
        from swift.dev.reward.scorer import RewardSpec
        monkeypatch.setattr(scorer, 'resolve_reward_model',
                            lambda value, adapter, *a, **kw: RewardSpec('scalar', model_id=value, adapter=adapter))

    def _resolve(self, items, adapters, **kw):
        from swift.dev.reward.scorer import ChannelCompanions, resolve_channel
        companions = ChannelCompanions(adapters=adapters, **kw)
        return resolve_channel(
            items, companions, channel='orm', sampler_model='http://policy:8000/v1', backend='transformers')

    def test_single_base_broadcasts_across_adapters(self):
        """One base id + N adapters = N slots all on that base (the base is not repeated on the CLI)."""
        plan = self._resolve(['rm-a'], ['/ckpts/a1', '/ckpts/a2', '/ckpts/a3'])
        assert [(s.model_id, s.adapter) for s in plan.specs] == [('rm-a', '/ckpts/a1'), ('rm-a', '/ckpts/a2'),
                                                                 ('rm-a', '/ckpts/a3')]

    def test_adapter_only_reuses_policy_for_every_slot(self):
        """No base id: every adapter reuses the policy sampler base (the solo-adapter shape widens to N)."""
        plan = self._resolve(['accuracy'], ['/ckpts/a1', '/ckpts/a2'])
        assert [s.model_id for s in plan.specs] == ['http://policy:8000/v1'] * 2
        assert [s.adapter for s in plan.specs] == ['/ckpts/a1', '/ckpts/a2']

    def test_base_adapter_length_mismatch_refused(self):
        """2 base ids with 3 adapters is neither 1:1 nor a single-base broadcast: refused, not guessed."""
        with pytest.raises(ValueError, match='carries 2 model ids'):
            self._resolve(['rm-a', 'rm-b'], ['/a1', '/a2', '/a3'])

    def test_duplicate_base_adapter_slot_refused(self):
        """The same adapter twice on one base is one scoring slot repeated: double-count, refused."""
        with pytest.raises(ValueError, match=r'repeats a \(model, adapter\)'):
            self._resolve(['rm-a'], ['/ckpts/a1', '/ckpts/a1'])

    def test_companion_broadcasts_to_slots(self):
        """A single model_type broadcasts to every adapter slot of the base."""
        plan = self._resolve(['rm-a'], ['/ckpts/a1', '/ckpts/a2'], model_types=['mtype'])
        assert [s.model_type for s in plan.specs] == ['mtype', 'mtype']

    def test_companion_length_mismatch_refused(self):
        """A companion list that neither broadcasts nor aligns to the slot count is refused."""
        with pytest.raises(ValueError, match='model_type'):
            self._resolve(['rm-a'], ['/ckpts/a1', '/ckpts/a2'], model_types=['x', 'y', 'z'])

    def test_merge_group_parallel_spec_must_agree(self):
        """Adapters merged on one base share one engine (one mesh): differing layouts are refused."""
        with pytest.raises(ValueError, match='different parallel_spec'):
            self._resolve(['rm-a'], ['/ckpts/a1', '/ckpts/a2'], parallel_spec=['dp1', 'dp2'])

    def test_entries_expand_in_typed_order(self):
        """A base entry expands to its adapter slots in place; rules keep their typed positions, so the
        channel weights align positionally with the resolved scorers."""
        plan = self._resolve(['accuracy', 'rm-a', 'format'], ['/ckpts/a1', '/ckpts/a2'])
        assert plan.entries[0] == 'accuracy' and plan.entries[3] == 'format'
        assert [s.adapter for s in plan.specs] == ['/ckpts/a1', '/ckpts/a2']
        assert plan.entries[1] is plan.specs[0] and plan.entries[2] is plan.specs[1]

    def test_service_name_is_adapter_basename(self):
        """The slot's service name (metric column / sandbox endpoint) is the adapter directory name."""
        plan = self._resolve(['rm-a'], ['/ckpts/rm_page', '/ckpts/rm_style'])
        assert [s.display_name for s in plan.specs] == ['rm_page', 'rm_style']


# Service-name derivation and the planning helpers (no hub: pure slot/name logic).
class TestServiceNamesAndGroups:

    def test_basename_collision_falls_back_to_full_path(self):
        from swift.dev.reward.scorer import RewardSpec, _assign_service_names
        specs = [
            RewardSpec('scalar', model_id='base', adapter='/a/rm'),
            RewardSpec('scalar', model_id='base', adapter='/b/rm')
        ]
        _assign_service_names(specs, 'orm')
        assert [s.adapter_name for s in specs] == ['/a/rm', '/b/rm']

    def test_service_name_collision_with_bare_id_refused(self):
        from swift.dev.reward.scorer import RewardSpec, _assign_service_names
        specs = [
            RewardSpec('scalar', model_id='rm', adapter=None),
            RewardSpec('scalar', model_id='base', adapter='/ckpts/rm')
        ]
        with pytest.raises(ValueError, match='share the service name'):
            _assign_service_names(specs, 'orm')

    def test_channel_service_names(self):
        from swift.dev.reward.scorer import channel_service_names
        assert channel_service_names(['http://rm-a:8000/v1'], ['/ckpts/rm_page']) == ['rm_page']
        assert channel_service_names(['org/bare-rm'], None) == ['org/bare-rm']

    def test_channel_slot_groups_one_per_base(self):
        from swift.dev.reward.scorer import channel_slot_groups

        # A LOCAL base: an api endpoint keeps no weights resident and gets no engine group.
        groups = channel_slot_groups(['rm-a'], ['/ckpts/a1', '/ckpts/a2'], 'dp1', channel='orm')
        assert groups == [('rm-a', 'dp1')]  # two adapters, ONE engine group

    def test_channel_entry_names_expand_for_narrowing(self):
        from swift.dev.reward.scorer import channel_entry_names
        names = channel_entry_names(['accuracy', 'http://rm-a:8000/v1'], ['/ckpts/a1', '/ckpts/a2'], channel='orm')
        assert names == ['accuracy', 'a1', 'a2']  # rule as typed, slots expanded by service name


# build_reward_group: the kind x mode multi-adapter gates and the shared-engine grouping.
class TestBuildRewardGroup:

    def _specs(self, kind, n=2):
        from swift.dev.reward.scorer import RewardSpec
        return [RewardSpec(kind, model_id='base', adapter=f'/ckpts/a{i}') for i in range(n)]

    def _kwargs(self, mode):
        from types import SimpleNamespace

        from swift.dev.config import RolloutConfig
        return dict(
            remote_group='reward_0',
            worker_group=None,
            instance_prefix='reward0_',
            distributed_config=SimpleNamespace(mode=mode),
            model_config=None,
            template_config=None,
            rollout_config=RolloutConfig(vllm_gpu_memory_utilization=0.4),
            backend='vllm',
            sampler=None,
            judge_template=None,
            quantize_config=None)

    def test_local_scalar_multi_adapter_refused(self):
        from swift.dev.builder.reward import build_reward_group
        with pytest.raises(ValueError, match='need --mode remote'):
            build_reward_group(self._specs('scalar'), **self._kwargs('local'))

    def test_reuse_multi_adapter_refused(self):
        from swift.dev.builder.reward import build_reward_group
        with pytest.raises(ValueError, match='generative-reuse'):
            build_reward_group(self._specs('generative_reuse'), **self._kwargs('remote'))

    def test_remote_scalar_shares_one_base(self, monkeypatch):
        import swift.dev.builder.reward as br
        calls = {'base': 0, 'adapters': []}

        class FakeModel:

            def add_adapter_to_model(self, name, config, **kw):
                calls['adapters'].append(name)

            def load(self, adapter, adapter_name=None, load_optimizer=False):
                pass

            def set_template(self, template, adapter_name=None):
                pass

        info = type('Info', (), {'task_type': 'seq_cls'})()
        monkeypatch.setattr(br, '_frozen_reward_setup', lambda spec, mc, tc: ('cfg', 'template', info))
        monkeypatch.setattr(br, '_remote_adapter_config', lambda adapter: 'cfg')
        monkeypatch.setattr('swift.dev.builder.remote.build_remote_model', lambda cfg, dist:
                            (calls.__setitem__('base', calls['base'] + 1), FakeModel())[1])
        monkeypatch.setattr('swift.dev.builder.remote._remote_task_head_kwargs', lambda *a: {})
        scorers = br.build_reward_group(self._specs('scalar'), **self._kwargs('remote'))
        assert calls['base'] == 1  # ONE base build for the whole group
        assert calls['adapters'] == ['reward_slot_0', 'reward_slot_1']  # a head slot per adapter
        assert len(scorers) == 2

    def test_judge_shares_one_engine(self, monkeypatch):
        import swift.dev.builder.reward as br
        captured = {'calls': 0}

        def fake_judge_sampler(spec, mc, tc, backend, engine_args, dist, quant, remote_group=None, adapters=None):
            captured['calls'] += 1
            captured['adapters'] = adapters
            captured['engine_args'] = engine_args
            return 'sampler'

        monkeypatch.setattr(br, '_build_judge_sampler', fake_judge_sampler)
        scorers = br.build_reward_group(self._specs('generative_independent'), **self._kwargs('remote'))
        assert captured['calls'] == 1 and captured['adapters'] == ['/ckpts/a0', '/ckpts/a1']
        assert len(scorers) == 2
        # A group's judge engine gets the SAME shaped rollout args as a single-spec one, not empty args.
        assert captured['engine_args']['gpu_memory_utilization'] == 0.4
        assert captured['engine_args']['data_parallel_size'] == 1
        br.build_reward_group(self._specs('generative_independent', n=1), **self._kwargs('remote'))
        assert captured['engine_args']['gpu_memory_utilization'] == 0.4


def test_resolve_reward_scorers_names_follow_typed_entries(monkeypatch):
    """resolve_reward_scorers assembles scorers/names in the typed entries order (rules interleaved with
    expanded adapter slots), which is what the channel weights align against."""
    import swift.dev.builder.reward as br
    import swift.dev.reward.scorer as scorer
    from swift.dev.config import DistributedConfig, ModelConfig, RewardConfig, RolloutConfig, TemplateConfig
    from swift.dev.recipe.utils import resolve_reward_scorers
    from swift.dev.reward.scorer import RewardSpec

    monkeypatch.setattr(br, 'build_reward_group', lambda specs, **kw: [f'scorer:{s.adapter}' for s in specs])
    monkeypatch.setattr(br, 'build_reward_model', lambda spec, **kw: f'scorer:{spec.adapter}')
    # Kind resolution reads the hub; this test is about assembly order, so stub it to reuse judges.
    monkeypatch.setattr(
        scorer, 'resolve_reward_model', lambda value, adapter, *a, **kw: RewardSpec(
            'generative_reuse', model_id=value, adapter=adapter, task_type='causal_lm'))
    # Adapter-only slots reuse the policy sampler (a local base): an api endpoint refuses a LoRA slot.
    reward = RewardConfig(orm=['accuracy'], orm_adapters=['/ckpts/x', '/ckpts/y'])
    scorers, names = resolve_reward_scorers(
        'orm',
        reward_config=reward,
        model_config=ModelConfig(model='policy'),
        template_config=TemplateConfig(),
        distributed_config=DistributedConfig(mode='local'),
        rollout_config=RolloutConfig(),
        backend='transformers',
        sampler=None)
    assert names == ['MathAccuracy', 'x', 'y']  # rule by registry display name, then the two adapter slots
    assert len(scorers) == 3
