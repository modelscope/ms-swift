# Copyright (c) ModelScope Contributors. All rights reserved.
"""Forward payloads never materialise in the session: lanes are selected by NAME off the handle
and split lazily; the stand-in handles' ``result`` raises, so any materialisation fails the test."""
from __future__ import annotations

import copy
import pytest
import torch

from swift.dev.webui.component import ComponentError
from swift.dev.webui.components.encoding import EncodeStage, KlEstimateStage
from swift.dev.webui.components.signals import ModelForwardStage
from swift.dev.webui.components.training import TrainStepStage, _aligned_slice, _loss_lane, _micro_slices, _teacher_lane
from swift.dev.webui.components.workers import RowEncoder, SequenceKl
from swift.dev.webui.dag import _collect_refs
from swift.dev.webui.numeric import LaneRef, deref, lane_handle, lane_rows, numeric_group
from swift.dev.webui.session import _deref
from tests.v5.webui._fakes import MODEL_ID, base_declaration, edge, node
from tests.v5.webui.test_graph import refusal


class _Poison:
    """A forward handle: ``__getitem__`` / ``split`` project lazily; ``result`` must never be called."""

    def __init__(self, marker='lane'):
        self.marker = marker
        self.splits = []

    def result(self, timeout=None):
        raise AssertionError('a forward payload was materialised in the session')

    def done(self):
        return True

    def __getitem__(self, key):
        return ('projection', self.marker, key)

    def split(self, parts):
        self.splits.append(list(parts))
        return [('piece', self.marker, index) for index, _ in enumerate(parts)]


class TestLanes:

    def test_lane_selection_reads_names_never_the_payload(self):
        handle = _Poison()
        lane = LaneRef(handle, ('logps', 'values'))
        assert lane.get('logps') == ('projection', 'lane', 'logps')
        assert lane_rows(lane, ('logits', 'logps'), 'n', 'the reference') == ('projection', 'lane', 'logps')
        with pytest.raises(KeyError):
            lane.get('logits')

    def test_loss_lane_follows_the_slot_then_a_single_channel(self):
        handle = _Poison()
        assert _loss_lane('ref_logps', LaneRef(handle, ('logps', )), 't') == ('projection', 'lane', 'logps')
        assert _loss_lane('teacher', LaneRef(handle, ('values', )), 't') == ('projection', 'lane', 'values')
        with pytest.raises(ComponentError) as err:
            _loss_lane('values', LaneRef(handle, ('logps', 'logits')), 't')
        assert 'values' in str(err.value) and 'logits' in str(err.value)
        # A DATA lane (encode's label list, kl_estimate's scalar) rides through untouched.
        assert _loss_lane('label', [True, False], 't') == [True, False]

    def test_teacher_binds_logits_before_logps(self):
        both = LaneRef(_Poison(), ('logits', 'logps'))
        assert _teacher_lane(both, 't') == ('teacher_logits', ('projection', 'lane', 'logits'))
        only = LaneRef(_Poison(), ('logps', ))
        assert _teacher_lane(only, 't') == ('teacher_logps', ('projection', 'lane', 'logps'))
        with pytest.raises(ComponentError):
            _teacher_lane(LaneRef(_Poison(), ('values', )), 't')

    def test_plain_model_output_in_local_mode_selects_by_key(self):
        out = {'logps': torch.zeros(2, 3), 'values': torch.ones(2)}
        assert lane_rows(out, ('logps', ), 'n', 'x') is out['logps']
        assert _teacher_lane(out, 't') == ('teacher_logps', out['logps'])
        with pytest.raises(ComponentError):
            _loss_lane('ref_logps', {'values': 1, 'logits': 2}, 't')
        assert _loss_lane('ref_logps', {'values': 1}, 't') == 1  # one channel: its rows are the lane
        assert lane_handle(LaneRef(out, ('logps', ))) is out and lane_handle(out) is out

    def test_micro_slices_split_a_handle_once_and_slice_a_list_by_sample(self):
        handle = _Poison()
        bounds = [(0, 2), (2, 5)]
        pieces = _micro_slices(handle, bounds)
        assert pieces == [('piece', 'lane', 0), ('piece', 'lane', 1)]
        assert handle.splits == [[slice(0, 2), slice(2, 5)]]
        assert _micro_slices([1, 2, 3, 4, 5], bounds) == [[1, 2], [3, 4, 5]]
        assert _micro_slices(torch.arange(5), bounds)[1].tolist() == [2, 3, 4]
        # A scalar lane rides every micro batch whole; one micro batch never splits a handle.
        assert _micro_slices(0.5, bounds) == [0.5, 0.5]
        single = _Poison()
        assert _micro_slices(single, [(0, 4)]) == [single] and single.splits == []
        assert _aligned_slice({'a': 1}, 0, 2) == {'a': 1}

    def test_train_step_hands_the_reference_handle_to_the_model(self, monkeypatch):
        """End to end: a LaneRef on the reference port reaches ``forward_backward`` as the
        projected handle -- the stand-in handle's ``result`` raises, so any resolution here fails."""
        import swift.dev.webui.components.training as training
        calls = []
        monkeypatch.setattr(training.TrainStepStage, '_configure_optimizer', lambda self, model: None)
        monkeypatch.setattr(training.TrainStepStage, '_register_metrics', lambda self, model: None)

        class FakeModel:

            def set_loss(self, *args, **kwargs):
                pass

            def add_metric(self, *args, **kwargs):
                pass

            def forward_backward(self, **kwargs):
                calls.append(kwargs)

            def clip_grad_and_step(self, **kwargs):
                pass

        features = [{'input_ids': [1, 2], 'labels': [1, 2]}]
        stage = TrainStepStage('train', {'micro_batch_size': '1'})
        stage.invoke(
            {
                'model': FakeModel(),
                'loss': object(),
                'batch': features,
                'reference': LaneRef(_Poison('ref'), ('logps', ))
            }, features)
        assert len(calls) == 1 and calls[0]['inputs'] == features
        assert calls[0]['ref_logps'] == ('projection', 'ref', 'logps')

    @pytest.mark.parametrize('rows, units', [(16, 1), (32, 2)])
    def test_train_step_submits_one_whole_group_per_update(self, monkeypatch, rows, units):
        """ga>1 is ONE whole-group call per update, the recipe contract: twinkle normalizes over the
        unit, so ga separately submitted slices cannot each renormalize to 1 and sum to ga."""
        import swift.dev.webui.components.training as training
        calls, clips = [], []
        monkeypatch.setattr(training.TrainStepStage, '_configure_optimizer', lambda self, model: None)
        monkeypatch.setattr(training.TrainStepStage, '_register_metrics', lambda self, model: None)

        class FakeModel:

            def set_loss(self, *args, **kwargs):
                pass

            def add_metric(self, *args, **kwargs):
                pass

            def forward_backward(self, **kwargs):
                calls.append(kwargs)

            def clip_grad_and_step(self, **kwargs):
                clips.append(kwargs)

        features = [{'input_ids': [index], 'labels': [index]} for index in range(rows)]
        stage = TrainStepStage('train', {'micro_batch_size': '2', 'gradient_accumulation_steps': '8'})
        receipt = stage.invoke({'model': FakeModel(), 'loss': object(), 'batch': features}, features)
        assert len(calls) == units and len(clips) == units
        assert receipt['optimizer_steps'] == units
        for index, call in enumerate(calls):
            assert call['inputs'] == features[index * 16:(index + 1) * 16]
            assert call['gradient_accumulation_steps'] == 1
            assert call['micro_batch_size'] == 2
        assert all(clip['gradient_accumulation_steps'] == 1 for clip in clips)

    def test_awaiting_a_lane_waits_for_its_handle(self, monkeypatch):
        import swift.dev.webui.dag as dag
        from swift.dev.webui.dag import DAGController
        polls = {'n': 0}

        class Pending(_Poison):

            def done(self):
                polls['n'] += 1
                return polls['n'] > 2

        monkeypatch.setattr(dag.time, 'sleep', lambda seconds: None)
        DAGController._await_stage_outputs('fwd', {'out': LaneRef(Pending(), ('logps', ))})
        assert polls['n'] >= 3

    def test_refs_and_preview_unwrap_a_lane(self):
        handle = _Poison()
        lane = LaneRef(handle, ('logps', ))
        assert _collect_refs({'out': lane}) == [handle]
        assert _deref(LaneRef({'logps': 1}, ('logps', ))) == {'logps': 1}

    def test_preview_resolves_object_refs_nested_in_the_lane(self, monkeypatch):
        """A stash channel's lane is a reference whose payload is a LIST of bare ObjectRefs (no
        ``result``): the overview's head and the page's rows must show the stashed elements, and
        the page materialises only its rows, never the whole lane."""
        import swift.dev.webui.numeric as numeric
        from swift.dev.webui.session import DEREF_DEPTH, GraphSession, _lane_payload, _lane_summary

        gets = []

        class Ref:
            """A stand-in for ray.ObjectRef: resolved through ``ray.get`` only."""

            def __init__(self, payload):
                self.payload = payload

        monkeypatch.setattr(numeric, '_RayObjectRef', Ref)
        monkeypatch.setattr(numeric, '_ray_get', lambda ref: gets.append(ref) or ref.payload)
        rows = [{'input_ids': [i, i + 1]} for i in range(3)]
        lane = Ref([Ref(row) for row in rows])

        # Overview: the chain and the head's two members are materialised, the third row stays lazy
        overview = _lane_summary(_lane_payload(lane))
        assert overview['total'] == 3
        assert overview['head'] == rows[:2] and len(gets) == 3

        # Page (offset 2, limit 1): the chain once more plus the one row on this page
        session = GraphSession.__new__(GraphSession)
        session._outputs = {'sampler': {'type': 'sampler', 'output': {'batch': lane}}}
        reply = session._preview({'node_id': 'sampler', 'lane': 'batch', 'offset': 2, 'limit': 1})
        assert reply['rows'] == rows[2:] and len(gets) == 5

        # References nested inside containers are resolved too, down to DEREF_DEPTH
        assert _deref({'a': {'b': Ref({'c': 1})}}) == {'a': {'b': {'c': 1}}}
        deep = Ref(0)
        for _ in range(DEREF_DEPTH + 1):
            deep = [deep]
        resolved = _deref(deep)
        while isinstance(resolved, list):
            resolved = resolved[0]
        assert isinstance(resolved, Ref)  # past the depth bound the reference stays lazy


class TestConsumers:

    def _train(self, params=None):
        return TrainStepStage('train', dict(params or {}))

    def test_train_step_refuses_raw_rows_and_names_the_encode_node(self):
        rows = [{'messages': [{'role': 'user', 'content': 'a'}, {'role': 'assistant', 'content': 'b'}]}]
        with pytest.raises(ComponentError) as err:
            self._train()._features(rows)
        assert 'encode' in str(err.value)
        features = [{'input_ids': [1, 2], 'labels': [1, 2]}]
        assert self._train()._features(features) == features
        trajectory = dict(features[0], messages=[{'role': 'user', 'content': 'a'}], rollout_logps=[0.1, 0.2])
        assert self._train()._features([trajectory]) == [trajectory]

    def test_model_forward_hands_the_input_handle_on_and_declares_its_channels(self):
        seen = {}

        class Model:

            def forward_only(self, **kwargs):
                seen.update(kwargs)
                return {'logps': torch.zeros(1, 2)}

        stage = ModelForwardStage('fwd', {'outputs': ['logps'], 'temperature': 0.7})
        batch = [{'input_ids': [1, 2]}]
        out = stage.invoke({'model': Model(), 'trajectory': batch}, None)['out']
        assert isinstance(out, LaneRef) and out.channels == ('logps', )
        assert seen['inputs'] is batch and seen['compute_loss'] is False
        assert seen['output_fields'] == ('logps', ) and seen['temperature'] == 0.7
        assert out.get('logps').equal(torch.zeros(1, 2))

    def test_no_tokenizer_params_remain_on_the_consumers(self):
        from swift.dev.webui.registry import MODEL_FORWARD, TRAIN_STEP
        assert not {'tokenizer', 'template_config'} & {p.name for p in MODEL_FORWARD.params}
        assert not {'tokenizer', 'template_config'} & {p.name for p in TRAIN_STEP.params}
        assert 'model_config' in {p.name for p in TRAIN_STEP.params}

    def test_a_current_graph_cannot_carry_the_retired_knob(self):
        declaration = base_declaration()
        for n in declaration['nodes']:
            if n['id'] == 'train':
                n['params']['tokenizer'] = MODEL_ID
        assert 'tokenizer' in str(refusal(declaration))

    def test_upgrade_retires_the_tokenizer_and_points_at_the_encode_node(self):
        """An old graph: the knob is dropped silently when the node eats encoded data, and the
        upgrade names the encode node when a dataloader's raw rows fed it."""
        from swift.dev.webui.graph import GraphUpgrade
        raw = copy.deepcopy(base_declaration())
        raw['version'] = 4
        for n in raw['nodes']:
            if n['id'] == 'train':
                n['params']['tokenizer'] = MODEL_ID
        raw['edges'] = [e for e in raw['edges'] if e['id'] != 'e7'
                        ] + [edge('e_raw', 'loader', 'batch', 'train', 'batch')]
        preview = GraphUpgrade(raw).preview()
        reasons = [choice['reason'] for choice in preview['choices']]
        assert any('encode' in reason and 'train' in reason for reason in reasons), reasons
        encoded = copy.deepcopy(base_declaration())
        encoded['version'] = 4
        for n in encoded['nodes']:
            if n['id'] == 'train':
                n['params']['tokenizer'] = MODEL_ID
        preview = GraphUpgrade(encoded).preview()
        assert preview['can_confirm'], (preview['choices'], preview['validation_error'])
        train = next(n for n in preview['candidate']['nodes'] if n['id'] == 'train')
        assert 'tokenizer' not in train['params']


class TestWorkerBodies:
    """Local mode (``remote_group=None``): the bodies run in-process and return plain values."""

    class _Template:

        def batch_encode(self, rows):
            return [{'input_ids': [1, 2, 3], 'labels': [1, 2, 3]} for _ in rows]

        def encode(self, sample):
            return {'input_ids': [1, 2, 3], 'labels': [1, 2, 3], 'length': 3}

    def test_numeric_group_is_the_cpu_group_under_ray_and_in_process_when_served(self):

        class Served:
            remote_target = object()

        class Ray:
            remote_target = None

        assert numeric_group(Ray()) and numeric_group(Served()) is None

    def test_row_encoder_passes_encoded_rows_through_and_encodes_raw_rows(self, monkeypatch):
        import swift.dev.webui.components.resources as resources
        monkeypatch.setattr(resources, 'build_template_from', lambda *a, **k: self._Template())
        encoder = RowEncoder('tok', {}, {}, 'conversation', remote_group=None)
        raw = [{'messages': [{'role': 'user', 'content': 'a'}]}]
        out = encoder.encode(raw)
        assert out == {'features': [{'input_ids': [1, 2, 3], 'labels': [1, 2, 3]}], 'kl_features': None, 'label': None}
        features = [{'input_ids': [9]}]
        assert encoder.encode(features)['features'] == features
        with pytest.raises(ValueError, match='non-empty'):
            encoder.encode([])
        with pytest.raises(ValueError, match='divisible'):
            RowEncoder('tok', {}, {}, 'preference_pairs', data_parallel_size=2, remote_group=None).encode(raw)

    def test_sequence_kl_reads_the_logps_channel_by_name(self):
        # Two response tokens per row (labels != -100): policy 2.0, reference 0.0 -> mean 2.0, clamped at 0.
        features = [{'input_ids': [1, 2, 3], 'labels': [-100, 1, 1]}] * 2
        policy = LaneRef({'logps': torch.ones(2, 3)}, ('logps', ))
        reference = LaneRef({'logps': torch.zeros(2, 3)}, ('logps', ))
        kl = SequenceKl(node_id='k', remote_group=None)
        assert kl.z_kl(policy, reference, features) == 2.0
        assert kl.z_kl(reference, policy, features) == 0.0
        with pytest.raises(ValueError, match='logps'):
            SequenceKl(node_id='k', remote_group=None).z_kl(LaneRef({'values': 1}, ('values', )), reference, features)
        with pytest.raises(ValueError, match='needs'):
            SequenceKl(node_id='k', remote_group=None).z_kl(policy, None, features)

    def test_kl_estimate_stage_reads_back_only_the_scalar(self):
        stage = KlEstimateStage('k', {})
        stage.remote_target = object()  # a served session: the body runs in-process
        features = [{'input_ids': [1, 2, 3]}] * 2
        policy = LaneRef({'logps': torch.ones(2, 3)}, ('logps', ))
        out = stage.invoke({'policy': policy, 'reference': policy, 'batch': features}, None)
        assert out == {'z_kl': 0.0}
        with pytest.raises(ComponentError):
            stage.invoke({'policy': policy, 'batch': features}, None)
        stage.release()

    def test_encode_stage_reports_a_format_mismatch_by_name(self, monkeypatch):
        import swift.dev.webui.components.resources as resources
        monkeypatch.setattr(resources, 'build_template_from', lambda *a, **k: self._Template())
        stage = EncodeStage('enc', {'format': 'kto', 'tokenizer': 'tok', 'model_config': {}})
        stage.remote_target = object()
        rows = [{'messages': [{'role': 'user', 'content': 'a'}, {'role': 'assistant', 'content': 'b'}]}]
        with pytest.raises(ComponentError) as err:
            stage.invoke({'batch': rows}, None)
        assert "format='kto'" in str(err.value) and 'enc' in str(err.value)
        stage.release()
