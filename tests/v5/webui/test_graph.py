# Copyright (c) ModelScope Contributors. All rights reserved.
"""Graph validation, declaration migration and scope resolution (S20 20a-20c).

Every negative case asserts the guard's own error message: the message IS the
product surface a user sees when the drag-and-drop editor refuses a wire.
The declaration dicts come from ``_fakes`` -- the test input is the oracle.
"""
import copy
import json

import pytest

from swift.dev.webui.graph import Graph, GraphUpgrade, GraphValidationError
from swift.dev.webui.registry import REGISTRY, REGISTRY_VERSION, validate_registry
from swift.dev.webui.schema import CHANNEL_SCHEMAS

from ._fakes import MODEL_ID, base_declaration, edge, node, v3_declaration, with_second_model


def refusal(declaration):
    """Build the declaration, returning the GraphValidationError it raises."""
    with pytest.raises(GraphValidationError) as excinfo:
        Graph.from_declaration(copy.deepcopy(declaration))
    return excinfo.value


class TestKindMatrix:
    """20a: edge legality against KIND_ALLOWS and the descriptor surface."""

    def test_endpoint_cannot_feed_scorers(self):  # S20-01
        declaration = base_declaration()
        declaration['nodes'].append(node('api', 'api_endpoint',
                                         {'base_url': 'http://x', 'model': 'm'}))
        declaration['edges'].append(edge('ea', 'api', 'endpoint', 'score', 'scorers', 'api'))
        error = refusal(declaration)
        message = str(error)
        assert 'ea' in message and 'ENDPOINT' in message
        assert 'score.scorers' in message and 'SCORER' in message

    def test_metric_cannot_feed_forward_traj(self):  # S20-02
        # v5 removed the REWARD channel: a scorer writes its named columns back onto the trajectory
        # and ``score`` exports only trajectory/score/metric. The guard this case targets -- a kind
        # mismatch on a TRAJ input must be refused naming both kinds -- is therefore driven with the
        # METRIC summary, which is the port that still exists and still must not be accepted as sample data.
        declaration = base_declaration()
        declaration['nodes'].append(node('fwd', 'model_forward', {'outputs': ['logps']}))
        declaration['edges'].append(edge('er', 'score', 'metric', 'fwd', 'trajectory'))
        message = str(refusal(declaration))
        assert 'er' in message and 'METRIC' in message
        assert 'fwd.trajectory' in message and 'TRAJ' in message

    def test_single_input_rejects_slot(self):  # S20-03
        declaration = copy.deepcopy(base_declaration())
        declaration['edges'] = [dict(e, slot='x') if e['id'] == 'e4' else e
                                for e in declaration['edges']]
        message = str(refusal(declaration))
        assert '单输入不能声明 slot' in message and 'e4' in message

    def test_missing_many_port_wire_refused(self):  # S20-04
        declaration = copy.deepcopy(base_declaration())
        declaration['edges'] = [e for e in declaration['edges'] if e['id'] != 'e_s']
        message = str(refusal(declaration))
        assert 'score.scorers' in message and '必需输入未接线' in message

    def test_undeclared_ctrl_cycle_refused_with_path(self):  # S20-05
        declaration = copy.deepcopy(base_declaration())
        for frame in declaration['frames']:
            if frame['id'] == 'loop':
                frame['feedback'] = []
        message = str(refusal(declaration))
        assert '非法同轮环' in message
        assert 'driver' in message and 'train' in message

    def test_feedback_must_return_to_the_frame_source(self):  # S20-06
        declaration = copy.deepcopy(base_declaration())
        for frame in declaration['frames']:
            if frame['id'] == 'loop':
                frame['feedback'] = ['e4']
        message = str(refusal(declaration))
        assert 'feedback' in message and 'loop' in message

    def test_descriptor_surface_matches_channels(self):  # S20-07
        validate_registry()  # raises on any matrix inconsistency
        for descriptor in REGISTRY.values():
            for port in (*descriptor.ports_in, *descriptor.ports_out):
                assert port.kind in CHANNEL_SCHEMAS, f'{descriptor.type}.{port.key}: {port.kind}'

    def test_unknown_node_type_refused(self):  # S20-08
        declaration = copy.deepcopy(base_declaration())
        declaration['nodes'].append(node('zz', 'transformer', {}))
        message = str(refusal(declaration))
        assert "未注册组件 'transformer'" in message and 'zz' in message

    def test_unsupported_version_refused(self):  # S20-09
        declaration = copy.deepcopy(base_declaration())
        declaration['version'] = 99
        message = str(refusal(declaration))
        assert 'version' in message and f'仅运行 v{REGISTRY_VERSION}' in message

    def test_to_dict_is_field_lossless(self):  # S20-10
        """Serialization must not rewrite anything the user declared: every
        field in the input survives verbatim in ``to_dict`` (defaults the
        parser adds are additive), and the canonical form is idempotent."""
        declaration = base_declaration()
        graph = Graph.from_declaration(copy.deepcopy(declaration))
        result = json.loads(json.dumps(graph.to_dict()))
        declared = {n['id']: n for n in declaration['nodes']}
        for entry in result['nodes']:
            source = declared[entry['id']]
            assert entry['type'] == source['type']
            for key, value in source['params'].items():
                assert entry['params'][key] == value, f"{entry['id']}.{key}"
        assert result['resource']['mode'] == declaration['resource']['mode']
        assert result['resource']['cards'] == declaration['resource']['cards']
        assert [e for e in result['edges'] if 'slot' in e] == \
            [e for e in declaration['edges'] if 'slot' in e]
        again = Graph.from_declaration(copy.deepcopy(result)).to_dict()
        assert json.loads(json.dumps(again)) == result  # canonical form is stable


class TestDeclarationMigration:
    """20b: the v2/v3 -> current explicit upgrade path."""

    def test_v3_upgrade_lifts_mode_and_loss(self):  # S20-11
        preview = GraphUpgrade(v3_declaration()).preview()
        assert preview['can_confirm'], preview.get('validation_error')
        candidate = preview['candidate']
        upgraded_nodes = {n['id']: n for n in candidate['nodes']}
        # V4_LIFTED_PARAMS are consumed by the lift, never a KeyError.
        assert 'mode' not in upgraded_nodes['policy']['params']
        assert 'mode' not in upgraded_nodes['smp']['params']
        assert upgraded_nodes['train:loss']['type'] == 'loss'
        assert upgraded_nodes['train:loss']['params']['kind'] == 'grpo'

    def test_upgrade_takes_over_driver_batch_size(self):  # S20-12
        v3 = v3_declaration()
        for entry in v3['nodes']:
            if entry['id'] == 'driver':
                entry['params']['batch_size'] = 8
        preview = GraphUpgrade(v3).preview()
        driver = {n['id']: n for n in preview['candidate']['nodes']}['driver']
        assert 'batch_size' not in driver['params']

    def test_upgraded_graph_keeps_the_core_wiring(self):  # S20-13
        preview = GraphUpgrade(v3_declaration()).preview()
        upgraded = GraphUpgrade.confirm(preview)
        assert upgraded.inputs_of('driver')['prompts'].source == 'driver:loader'
        assert upgraded.inputs_of('train')['loss'].source == 'train:loss'

    def test_upgraded_graph_still_needs_a_resource(self):  # S20-14
        preview = GraphUpgrade(v3_declaration()).preview()  # v3 carries no resource section
        upgraded = GraphUpgrade.confirm(preview)
        from swift.dev.webui.placement import plan_device_groups
        with pytest.raises(GraphValidationError):
            plan_device_groups(upgraded)


class TestScopeResolution:
    """20c: the implicit variable passing contract -- three observable states."""

    def test_unique_candidate_resolves_implicitly(self):  # S20-15
        graph = Graph.from_declaration(base_declaration())
        assert graph.scope_of('sync') == {'model': ('policy', 'model')}

    def test_multiple_candidates_refused_by_name(self):  # S20-16
        error = refusal(with_second_model(base_declaration()))
        message = str(error)
        assert 'sync.model' in message
        assert 'policy' in message and 'policy2' in message

    def test_explicit_wire_disambiguates(self):  # S20-17
        disambiguated = with_second_model(base_declaration())
        disambiguated['edges'].append(edge('x4', 'policy2', 'model', 'sync', 'model'))
        resolved = Graph.from_declaration(disambiguated)
        assert resolved.scope_of('sync') == {}

    def test_scope_crosses_frame_boundaries(self):  # S20-18
        """A loop-external checkpoint still resolves the in-loop model WITHOUT
        a wire: the identity closure INCLUDES cross-frame edges (they are
        round boundaries, not identity boundaries)."""
        declaration = copy.deepcopy(base_declaration())
        declaration['nodes'].append(node('ckpt', 'checkpoint'))
        declaration['edges'].append(edge('xck', 'train', 'step', 'ckpt', 'step'))
        graph = Graph.from_declaration(declaration)
        assert graph.scope_of('ckpt') == {'model': ('policy', 'model')}


def _with_params(declaration, node_id, **params):
    declaration = copy.deepcopy(declaration)
    next(n for n in declaration['nodes'] if n['id'] == node_id)['params'].update(params)
    return declaration


class TestTemperatureConsistency:
    """Within one loop the sampling temperature and the train / forward temperatures are one value.

    The recipes read ``sampling_params.temperature`` for the forward logps; on the canvas the two
    are separate parameters, and a mismatch computes ratios and ref_logps at the wrong temperature
    without a word. The validator names the offending nodes; a graph that never states a sampling
    temperature (engine default) is not compared.
    """

    def test_mismatch_is_refused_naming_both_sides(self):
        declaration = _with_params(base_declaration(), 'driver', generation_config={'temperature': 0.8})
        error = refusal(declaration)
        message = str(error)
        assert '温度不一致' in message
        assert 'driver 采样 0.8' in message
        assert 'train 1.0' in message and 'fwd_q 1.0' in message  # the train step and the forward both drift

    def test_equal_temperatures_build(self):
        declaration = _with_params(base_declaration(), 'driver', generation_config={'temperature': 0.8})
        for node_id in ('train', 'fwd_q', 'train_q'):
            declaration = _with_params(declaration, node_id, temperature=0.8)
        Graph.from_declaration(declaration)  # raises on mismatch

    def test_only_the_sampled_loop_is_compared(self):
        # train_q sits in the question loop (no sampler there): its default temperature is fine.
        declaration = _with_params(base_declaration(), 'driver', generation_config={'temperature': 0.8})
        for node_id in ('train', 'fwd_q'):
            declaration = _with_params(declaration, node_id, temperature=0.8)
        Graph.from_declaration(declaration)

    def test_no_sampling_temperature_configured_is_not_compared(self):
        declaration = _with_params(base_declaration(), 'train', temperature=0.3)
        Graph.from_declaration(declaration)

    def test_only_logps_forwards_are_compared(self):
        # The recipes pass the temperature to ``output_fields=("logps",)`` forwards alone; a values
        # forward (the PPO critic) has no temperature to keep equal.
        declaration = _with_params(base_declaration(), 'driver', generation_config={'temperature': 0.8})
        declaration = _with_params(declaration, 'train', temperature=0.8)
        declaration = _with_params(declaration, 'fwd_q', outputs=['values'])
        Graph.from_declaration(declaration)

    def test_sampling_config_without_a_temperature_is_not_compared(self):
        declaration = _with_params(base_declaration(), 'driver', generation_config={'max_completion_length': 512})
        declaration = _with_params(declaration, 'train', temperature=0.3)
        Graph.from_declaration(declaration)


def _paired_declaration(micro_batch_size):
    """The offline preference loop: dataset -> dataloader -> encode(preference_pairs) -> train_step."""
    nodes = [
        node('ds', 'dataset', {'dataset': ['org/preference-pairs#8']}),
        node('loader', 'dataloader'),
        node('enc', 'encode', {'tokenizer': MODEL_ID, 'format': 'preference_pairs'}),
        node('policy', 'model', {'model': MODEL_ID}),
        node('loss_n', 'loss', {'kind': 'dpo'}),
        node('train', 'train_step', {'micro_batch_size': micro_batch_size}),
    ]
    edges = [
        edge('e1', 'ds', 'data', 'loader', 'data'), edge('e2', 'loader', 'batch', 'enc', 'batch'),
        edge('e3', 'enc', 'features', 'train', 'batch'), edge('e4', 'policy', 'model', 'train', 'model'),
        edge('e5', 'loss_n', 'loss', 'train', 'loss'), edge('e6', 'train', 'then', 'loader', 'after'),
    ]
    frames = [{'id': 'loop', 'name': 'train', 'members': ['loader', 'enc', 'train'], 'sources': ['loader'],
               'consumers': ['enc', 'train'], 'budget_owner': 'train', 'feedback': ['e6']}]
    return {'version': REGISTRY_VERSION, 'workflow_id': 'paired', 'resource': {'mode': 'local', 'cards': [0]},
            'nodes': nodes, 'edges': edges, 'frames': frames}


class TestPairedMicroBatch:
    """encode(format=preference_pairs) doubles every record; the loss splits each micro-batch even/odd."""

    def test_even_micro_batch_builds(self):
        Graph.from_declaration(_paired_declaration(4))

    @pytest.mark.parametrize('micro', [1, 3])
    def test_odd_micro_batch_is_refused_by_name(self, micro):
        # Kills: the default micro_batch_size=1 reaching DPOLoss's `batch_size % 2 == 0` assert at
        # the first step. Reverse: drop the rule -> Graph builds and the assertion is the only guard.
        error = refusal(_paired_declaration(micro))
        message = str(error)
        assert 'train.micro_batch_size=' + str(micro) in message and 'preference_pairs' in message

    def test_other_formats_are_not_constrained(self):
        declaration = _paired_declaration(1)
        declaration['nodes'][2]['params']['format'] = 'kto'
        Graph.from_declaration(declaration)  # KTO is unpaired: one sequence per record
