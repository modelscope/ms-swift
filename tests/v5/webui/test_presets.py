# Copyright (c) ModelScope Contributors. All rights reserved.
"""Frontend preset contracts through the REAL presets.ts: scaffolds are dumped as v4 declarations,
carried through the product's upgrade service, then fed to the real python graph validator."""
import json
import pytest
import subprocess
from pathlib import Path

from swift.dev.webui import upgrade
from swift.dev.webui.graph import Graph, GraphValidationError
from swift.dev.webui.placement import plan_device_groups
from swift.dev.webui.registry import REGISTRY

pytestmark = [pytest.mark.requires_node, pytest.mark.slow]

_WEBUI = Path(__file__).resolve().parents[4] / 'web-ui-v5' / 'webui'

SCAFFOLDS = ('grpo', 'ppo', 'rft', 'rsi', 'sft', 'dpo', 'kto', 'embedding', 'reranker', 'seq_cls', 'decision')
#: offline scaffolds: dataset rows go through an ``encode`` node whose ``format`` names the layout
OFFLINE = {
    'sft': 'conversation',
    'dpo': 'preference_pairs',
    'kto': 'kto',
    'embedding': 'embedding',
    'reranker': 'reranker',
    'seq_cls': 'seq_cls',
    'decision': 'decision',
}
#: scaffolds whose loss has no reference model at all (cross-entropy on trajectories / rows)
NO_REFERENCE = {'rsi', 'rft', 'sft', 'embedding', 'reranker', 'seq_cls', 'decision'}
#: the editor's node width; heights are content-driven (header + one row per port + one per param)
NODE_W = 208


@pytest.fixture(scope='module')
def dump():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        bundle = f'{tmp}/presets_bundle.mjs'
        subprocess.run([
            str(_WEBUI / 'node_modules' / '.bin' / 'esbuild'), 'src/pages/workflow/presets.ts', '--bundle',
            '--format=esm', f'--outfile={bundle}'
        ],
                       cwd=_WEBUI,
                       check=True,
                       capture_output=True,
                       text=True)
        out = subprocess.run(['node', str(Path(__file__).parent / '_presets_dump.mjs'), bundle],
                             check=True,
                             capture_output=True,
                             text=True)
        return json.loads(out.stdout)


@pytest.fixture(scope='module')
def declarations(dump):
    """The 12 scaffolds x 2 training types as v4 declaration dicts, off the real TS source."""
    return dump['declarations']


@pytest.fixture(scope='module')
def geometry(dump):
    """Node x/y and frame rectangles per preset key, in the editor's own coordinates."""
    return dump['geometry']


@pytest.fixture(scope='module')
def built(declarations):
    """The presets as graphs of the current registry version via the upgrade service; a preset
    with open migration choices or a failing candidate is broken -- fail here, not skip."""
    graphs = {}
    for declaration in declarations:
        result = upgrade.run({'graph': declaration})
        assert 'error' not in result, f"{declaration['workflow_id']}: {result.get('error')}"
        assert result['can_confirm'], (f"{declaration['workflow_id']} cannot be upgraded "
                                       f"unattended: choices={result['choices']} "
                                       f"validation_error={result['validation_error']}")
        graphs[declaration['workflow_id']] = Graph.from_declaration(result['candidate'])
    return graphs


def test_retired_distillation_scaffolds_are_absent(declarations):
    workflow_ids = {declaration['workflow_id'] for declaration in declarations}
    assert not {'opsd', 'mopd'}.intersection(workflow_ids)


def test_retired_distillation_training_options_are_absent():
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        bundle = f'{tmp}/train_form.mjs'
        subprocess.run([
            str(_WEBUI / 'node_modules' / '.bin' / 'esbuild'), 'src/config/trainForm.ts', '--bundle', '--format=esm',
            f'--outfile={bundle}'
        ],
                       cwd=_WEBUI,
                       check=True,
                       capture_output=True,
                       text=True)
        script = (f'import({json.dumps(Path(bundle).as_uri())}).then(m => console.log(JSON.stringify('
                  '{options: m.RL_TYPE_OPTIONS.flatMap(g => g.items.map(i => i.value)), '
                  'online: m.ONLINE_RL_TYPES, params: Object.keys(m.RL_PARAMS), '
                  'gkdParams: m.RL_PARAMS.gkd.map(f => f.key)})))')
        out = subprocess.run(['node', '-e', script], check=True, capture_output=True, text=True)
    form = json.loads(out.stdout)
    retired = {'opsd', 'mopd'}
    assert not retired.intersection(form['options'])
    assert not retired.intersection(form['online'])
    assert not retired.intersection(form['params'])
    assert 'gkd' in form['options'] and 'gkd' in form['online'] and 'gkd' in form['params']
    assert {'teacher_model', 'teacher_tags', 'teacher_tag_key'} <= set(form['gkdParams'])

    registry = json.loads((_WEBUI / 'src' / 'pages' / 'workflow' / 'registry.json').read_text())
    loss_kind = next(param for param in registry['components']['loss']['params'] if param['name'] == 'kind')
    assert not retired.intersection(loss_kind['options'])


def test_gkd_multi_teacher_planner_keeps_one_group_per_teacher():
    import tempfile

    payload = {
        'taskType': 'rl',
        'rlType': 'gkd',
        'tuner': 'lora',
        'params': {
            'teacher_model': 'teacher-a teacher-b',
            'teacher_backend': 'model'
        },
        'model': 'student',
        'nproc': 4,
        'rlInfo': {
            'valid': True,
            'actorCards': 2,
            'samplerCards': 0,
            'auxSegments': [1, 1],
            'auxCards': 2,
            'totalCards': 4
        },
        'ormRules': [],
        'prmRules': [],
    }
    with tempfile.TemporaryDirectory() as tmp:
        bundle = f'{tmp}/parallel_spec.mjs'
        subprocess.run([
            str(_WEBUI / 'node_modules' / '.bin' / 'esbuild'), 'src/pages/train/parallelSpec.ts', '--bundle',
            '--format=esm', f'--outfile={bundle}'
        ],
                       cwd=_WEBUI,
                       check=True,
                       capture_output=True,
                       text=True)
        script = (f'import({json.dumps(Path(bundle).as_uri())}).then(m => console.log(JSON.stringify('
                  f'm.deriveGroups({json.dumps(payload)}))))')
        out = subprocess.run(['node', '-e', script], check=True, capture_output=True, text=True)
    groups = json.loads(out.stdout)
    teacher = next(group for group in groups if group['key'] == 'teacher')
    assert teacher['count'] == 2 and teacher['cards'] == 1


def _ts_module(relative_path: str, expression: str):
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        bundle = f'{tmp}/module.mjs'
        subprocess.run([
            str(_WEBUI / 'node_modules' / '.bin' / 'esbuild'), relative_path, '--bundle', '--format=esm',
            f'--outfile={bundle}'
        ],
                       cwd=_WEBUI,
                       check=True,
                       capture_output=True,
                       text=True)
        script = (f'import({json.dumps(Path(bundle).as_uri())}).then(m => console.log(JSON.stringify('
                  f'{expression})))')
        out = subprocess.run(['node', '-e', script], check=True, capture_output=True, text=True)
    return json.loads(out.stdout)


def test_gkd_form_defaults_to_a_valid_sampler_teacher():
    form = _ts_module(
        'src/config/trainForm.ts', '{'
        'keys: m.RL_PARAMS.gkd.map(f => f.key), '
        "sampler: m.withRlDefaults({teacher_model: 'teacher'}, 'gkd'), "
        "model: m.withRlDefaults({teacher_model: 'teacher', teacher_backend: 'model'}, 'gkd'), "
        "extraModel: m.withRlDefaults({teacher_model: 'teacher'}, 'gkd', {teacher_backend: 'model'}), "
        "extraTopk: m.withRlDefaults({teacher_model: 'teacher'}, 'gkd', {gkd_logits_topk: 4}), "
        "samplerFields: m.paramFieldsFor('rl', 'gkd', 'lora', "
        "{teacher_backend: 'sampler'}).map(f => f.key), "
        "modelFields: m.paramFieldsFor('rl', 'gkd', 'lora', {teacher_backend: 'model'}).map(f => f.key)}")
    assert {'teacher_backend', 'gkd_logits_topk'} <= set(form['keys'])
    assert form['sampler'] == {
        'teacher_model': 'teacher',
        'teacher_backend': 'sampler',
        'gkd_logits_topk': 8,
    }
    assert form['model'] == {'teacher_model': 'teacher', 'teacher_backend': 'model'}
    assert form['extraModel'] == {'teacher_model': 'teacher'}
    assert form['extraTopk'] == {'teacher_model': 'teacher', 'teacher_backend': 'sampler'}
    assert 'offload_teacher_model' not in form['samplerFields']
    assert 'offload_teacher_model' in form['modelFields']


def test_teacher_planner_uses_backend_specific_flags():
    base = {
        'taskType': 'rl',
        'rlType': 'gkd',
        'tuner': 'lora',
        'params': {
            'teacher_model': 'teacher'
        },
        'model': 'student',
        'nproc': 4,
        'rlInfo': {
            'valid': True,
            'actorCards': 2,
            'samplerCards': 0,
            'auxSegments': [2],
            'auxCards': 2,
            'totalCards': 4
        },
        'ormRules': [],
        'prmRules': [],
    }
    groups = _ts_module(
        'src/pages/train/parallelSpec.ts', '['
        "m.deriveGroups({...BASE, params: {...BASE.params, teacher_backend: 'model'}}), "
        "m.deriveGroups({...BASE, params: {...BASE.params, teacher_backend: 'sampler'}})]".replace(
            'BASE', json.dumps(base)))
    model_teacher = next(group for group in groups[0] if group['key'] == 'teacher')
    sampler_teacher = next(group for group in groups[1] if group['key'] == 'sampler_teacher')
    assert model_teacher['flag'] == 'teacher_model_parallel_spec'
    assert sampler_teacher['flag'] == 'teacher_sampler_parallel_spec'
    assert sampler_teacher['dims'] == ['dp', 'tp']


@pytest.mark.parametrize('tuner, teacher_group', [('lora', None), ('full', 'teacher')])
def test_explicit_self_teacher_reuses_policy_only_for_adapters(tuner, teacher_group):
    payload = {
        'taskType': 'rl',
        'rlType': 'gkd',
        'tuner': tuner,
        'params': {
            'teacher_model': 'student',
            'teacher_backend': 'model'
        },
        'model': 'student',
        'nproc': 2,
        'rlInfo': {
            'valid': True,
            'actorCards': 1,
            'samplerCards': 0,
            'auxSegments': [1],
            'auxCards': 1,
            'totalCards': 2
        },
        'ormRules': [],
        'prmRules': [],
    }
    groups = _ts_module('src/pages/train/parallelSpec.ts', f'm.deriveGroups({json.dumps(payload)})')
    teachers = [group for group in groups if group['key'] in {'teacher', 'sampler_teacher'}]
    assert [group['key'] for group in teachers] == ([] if teacher_group is None else [teacher_group])


def test_self_teacher_with_adapter_keeps_a_teacher_group():
    payload = {
        'taskType': 'rl',
        'rlType': 'gkd',
        'tuner': 'lora',
        'params': {
            'teacher_model': 'student',
            'teacher_adapters': 'adapter'
        },
        'model': 'student',
        'nproc': 2,
        'rlInfo': {
            'valid': True,
            'actorCards': 1,
            'samplerCards': 0,
            'auxSegments': [1],
            'auxCards': 1,
            'totalCards': 2
        },
        'ormRules': [],
        'prmRules': [],
    }
    groups = _ts_module('src/pages/train/parallelSpec.ts', f'm.deriveGroups({json.dumps(payload)})')
    assert any(group['key'] == 'sampler_teacher' for group in groups)


def test_grpo_teacher_is_a_learning_signal():
    signals = _ts_module(
        'src/config/trainForm.ts', '{'
        "teacher: m.hasGrpoLearningSignal({teacher_model: 'teacher'}), "
        "extraTeacher: m.hasGrpoLearningSignal({}, {teacher_model: 'teacher'}), "
        "orm: m.hasGrpoLearningSignal({orm: 'accuracy'}), "
        'empty: m.hasGrpoLearningSignal({})}')
    assert signals == {'teacher': True, 'extraTeacher': True, 'orm': True, 'empty': False}


def test_a_v4_declaration_is_refused_until_it_is_explicitly_upgraded(declarations):
    """The version guard makes the upgrade mandatory: a stale v4 declaration is refused by the
    validator instead of being run as if it meant the current thing."""
    with pytest.raises(GraphValidationError, match='version'):
        Graph.from_declaration(declarations[0])


def _nodes_of(graph, type_key):
    return [n for n in graph.nodes if graph.descriptor(n.id).type == type_key]


def _param(graph, node_id, name):
    descriptor = graph.descriptor(node_id)
    spec = next(p for p in descriptor.params if p.name == name)
    return graph.node(node_id).params.get(name, spec.default)


class TestPresetContracts:
    """Every preset upgrades to the current registry version and keeps the wiring it claims."""

    def test_scaffolds_in_both_training_types(self, declarations):
        assert sorted(d['workflow_id'] for d in declarations) == sorted([*SCAFFOLDS, *(f'{k}_full' for k in SCAFFOLDS)])

    def test_every_preset_builds(self, built):
        assert len(built) == 2 * len(SCAFFOLDS)

    def test_grpo_prompt_stream_comes_from_the_dataloader(self, built):
        graph = built['grpo']
        prompts = graph.inputs_of('g_driver')['prompts']
        assert prompts.source == 'g_loader'

    def test_grpo_loss_and_scorer_are_wired(self, built):
        graph = built['grpo']
        assert graph.inputs_of('g_train')['loss'].source == 'g_loss'
        scorers = graph.inputs_of('g_score')['scorers']
        # The grpo preset's single scorer occupies the 'math' slot.
        assert isinstance(scorers, list) and scorers[0].slot == 'math'
        assert scorers[0].source == 'g_scor'

    def test_every_train_step_has_its_loss(self, built):
        # A train_step without a loss node cannot build its update rule: a preset that drops the
        # edge looks healthy on the canvas and fails only at the first click.
        for key, graph in built.items():
            for node in _nodes_of(graph, 'train_step'):
                assert graph.inputs_of(node.id)['loss'].source, f'{key}.{node.id}'

    @pytest.mark.parametrize('key', sorted(OFFLINE))
    def test_offline_data_flows_through_an_explicit_encode(self, built, key):
        # The format is a canvas parameter, never inferred from the rows: dataloader (rows face)
        # -> encode(format) -> train_step.batch; no consumer sits directly on the dataloader.
        graph = built[key]
        train = _nodes_of(graph, 'train_step')
        assert len(train) == 1
        encode = graph.inputs_of(train[0].id)['batch']
        assert graph.descriptor(encode.source).type == 'encode'
        assert _param(graph, encode.source, 'format') == OFFLINE[key]
        loader = graph.inputs_of(encode.source)['batch']
        assert graph.descriptor(loader.source).type == 'dataloader'
        assert _param(graph, loader.source, 'source') == 'rows'
        for edge in graph.outgoing(loader.source):
            assert graph.descriptor(edge.target).type == 'encode', edge.id

    @pytest.mark.parametrize('key', ['dpo', 'kto'])
    def test_preference_reference_reads_the_same_encoded_batch(self, built, key):
        # The reference logps must be computed on the very features the train step reads (the
        # interleaved chosen/rejected layout); a reference wired elsewhere scores another batch.
        graph = built[key]
        train = _nodes_of(graph, 'train_step')[0]
        reference = graph.inputs_of(train.id)['reference']
        assert graph.inputs_of(reference.source)['trajectory'].source == graph.inputs_of(train.id)['batch'].source
        assert graph.descriptor(reference.source).type == 'model_forward'

    def test_kto_kl_anchor_is_estimated_from_both_forwards(self, built):
        graph = built['kto']
        train = graph.inputs_of('k_train')
        lanes = {lane.slot: lane.source for lane in train['lanes']}
        assert set(lanes) == {'z_kl', 'label'}
        assert lanes['label'] == train['batch'].source  # the per-row label comes from the same encode
        estimate = graph.inputs_of(lanes['z_kl'])
        # LoRA: the reference forward is the policy itself (adapter disabled) -- one model node.
        assert {graph.inputs_of(estimate[s].source)['model'].source for s in ('policy', 'reference')} == {'k_policy'}
        for side in ('policy', 'reference'):
            forward = graph.inputs_of(estimate[side].source)
            kl_batch = forward['trajectory']
            # both forwards read the mismatched-KL batch, a different output of the same encode
            assert kl_batch.source == train['batch'].source and kl_batch.source_port == 'kl_features'
        assert estimate['batch'].source == train['batch'].source and estimate['batch'].source_port == 'kl_features'

    def test_decision_calibrates_before_the_checkpoint(self, built):
        graph = built['decision']
        calib = _nodes_of(graph, 'temperature_calibration')
        assert len(calib) == 1
        checkpoint = _nodes_of(graph, 'checkpoint')[0]
        assert graph.inputs_of(checkpoint.id)['model'].source == calib[0].id
        assert graph.inputs_of(calib[0].id)['model'].source == 't_train'
        assert 'DecisionScoringMetric' in _param(graph, 't_train', 'metrics')
        # the calibration set is its own dataset node, never the training rows (the recipe fits on eval)
        calibration_data = graph.inputs_of(calib[0].id)['data'].source
        assert calibration_data == 't_cdata' and calibration_data != graph.inputs_of('t_loader')['data'].source
        assert _param(graph, 't_cdata', 'dataset_config')['val_dataset']

    @pytest.mark.parametrize('key', SCAFFOLDS)
    def test_lora_and_full_differ_exactly_where_the_recipes_do(self, built, key):
        # LoRA: the reference forward IS the policy (adapter disabled), artifact goes through merge.
        # Full: an independent frozen reference, nothing to merge; the checkpoint export is the artifact.
        lora, full = built[key], built[key + '_full']

        def graph_model(graph, forward_id):
            return graph.inputs_of(forward_id)['model'].source

        def train_model(graph):
            return graph.inputs_of(_nodes_of(graph, 'train_step')[0].id)['model'].source

        for graph, train_type in ((lora, 'lora'), (full, 'full')):
            for node in _nodes_of(graph, 'model'):
                assert _param(graph, node.id, 'train_type') == train_type, f'{key}.{node.id}'
        assert _nodes_of(lora, 'merge') and not _nodes_of(full, 'merge')
        if key in NO_REFERENCE:
            return

        def reference_forwards(graph):
            ids = set()
            for node in graph.nodes:
                inputs = graph.inputs_of(node.id)
                if graph.descriptor(node.id).type == 'train_step' and inputs.get('reference') is not None:
                    ids.add(inputs['reference'].source)
                if graph.descriptor(node.id).type == 'advantage' and 'ref_out' in inputs:
                    ids.add(inputs['ref_out'].source)
                if graph.descriptor(node.id).type == 'train_step' and inputs.get('teacher') is not None:
                    ids.add(inputs['teacher'].source)
                if graph.descriptor(node.id).type == 'kl_estimate':
                    ids.add(inputs['reference'].source)
            return ids

        lora_refs, full_refs = reference_forwards(lora), reference_forwards(full)
        assert lora_refs and lora_refs == full_refs, key
        for node_id in lora_refs:
            # LoRA: the reference forward is the policy itself with its adapter disabled
            assert _param(lora, node_id, 'disable_lora') is True, node_id
            assert graph_model(lora, node_id) == train_model(lora)
            # Full: the same forward reads an independent frozen copy
            assert _param(full, node_id, 'disable_lora') is False, node_id
            assert _param(full, graph_model(full, node_id), 'freeze') is True, node_id
        assert not [n for n in _nodes_of(lora, 'model') if _param(lora, n.id, 'freeze')], key
        # forwards that are NOT reference forwards keep the adapter on
        for node in _nodes_of(lora, 'model_forward'):
            if node.id not in lora_refs:
                assert _param(lora, node.id, 'disable_lora') is False, node.id

    def test_full_ppo_keeps_the_ema_reference(self, built):
        graph = built['ppo_full']
        averages = _nodes_of(graph, 'weight_average')
        assert len(averages) == 1
        assert graph.inputs_of(averages[0].id)['source'].source == 'p_train'
        assert graph.inputs_of(averages[0].id)['target'].source == 'p_ref'
        assert not _nodes_of(built['ppo'], 'weight_average')

    def test_frontend_registry_matches_the_backend(self):
        registry = json.loads((_WEBUI / 'src' / 'pages' / 'workflow' / 'registry.json').read_text())
        assert set(registry['components']) == set(REGISTRY)
        for type_key, descriptor in REGISTRY.items():
            frontend = registry['components'][type_key]
            for port in (*descriptor.ports_in, *descriptor.ports_out):
                side = 'ports_in' if port in descriptor.ports_in else 'ports_out'
                assert any(p['key'] == port.key and p['kind'] == port.kind
                           for p in frontend[side]), f'{type_key}.{port.key}'

    def test_every_preset_plans_disjoint_groups(self, declarations):
        for declaration in declarations:
            # Upgrade first, then stock the candidate: the migration is allowed to reshape nodes,
            # so fields injected afterwards are the ones placement is guaranteed to see.
            upgraded = upgrade.run({'graph': declaration})['candidate']
            stocked = json.loads(json.dumps(upgraded))
            stocked['resource'] = {'mode': 'local', 'cards': list(range(16))}
            for node in stocked['nodes']:
                if node['type'] in ('model', 'sampler'):
                    node['params']['gpu_count'] = 1
            plan_device_groups(Graph.from_declaration(stocked))  # raises on overlap


def _card_height(type_key):
    """The canvas's nominal card height (header + port rows + param rows over the full parameter
    list); an estimate -- the preset layout uses the same formula for column spacing and frames."""
    descriptor = REGISTRY[type_key]
    return 72 + max(len(descriptor.ports_in), len(descriptor.ports_out)) * 20 + len(descriptor.params) * 19


def _overlaps(a, b):
    return a['x'] < b['x'] + b['w'] and b['x'] < a['x'] + a['w'] and a['y'] < b['y'] + b['h'] and b[
        'y'] < a['y'] + a['h']


class TestPresetLayout:
    """Reading order: loop members inside the frame, everything else left / above / after it,
    and no two cards on top of each other."""

    def _rects(self, key, geometry, declaration):
        types = {n['id']: n['type'] for n in declaration['nodes']}
        cards = [{
            'id': n['id'],
            'x': n['x'],
            'y': n['y'],
            'w': NODE_W,
            'h': _card_height(types[n['id']])
        } for n in geometry[key]['nodes']]
        frames = [dict(f, member_ids=set(m['members'])) for f, m in zip(geometry[key]['frames'], declaration['frames'])]
        return cards, frames

    @pytest.mark.parametrize('key', SCAFFOLDS)
    def test_no_card_sits_inside_a_loop_frame_unless_it_is_a_member(self, geometry, declarations, key):
        declaration = next(d for d in declarations if d['workflow_id'] == key)
        cards, frames = self._rects(key, geometry, declaration)
        assert len(frames) == 1
        frame = frames[0]
        for card in cards:
            inside_x = frame['x'] <= card['x'] and card['x'] + card['w'] <= frame['x'] + frame['w']
            inside_y = frame['y'] <= card['y'] and card['y'] + card['h'] <= frame['y'] + frame['h']
            if card['id'] in frame['member_ids']:
                assert inside_x and inside_y, f'{key}.{card["id"]} is a member drawn outside its frame'
            else:
                assert not (inside_x and inside_y), f'{key}.{card["id"]} is not a member but sits inside the frame'

    @pytest.mark.parametrize('key', SCAFFOLDS)
    def test_cards_do_not_overlap(self, geometry, declarations, key):
        declaration = next(d for d in declarations if d['workflow_id'] == key)
        cards, _ = self._rects(key, geometry, declaration)
        for i, a in enumerate(cards):
            for b in cards[i + 1:]:
                assert not _overlaps(a, b), f'{key}: {a["id"]} overlaps {b["id"]}'

    @pytest.mark.parametrize('key', SCAFFOLDS)
    def test_non_members_sit_left_above_or_after_the_loop(self, geometry, declarations, key):
        # Reading order: dataset/model/sampler/env columns left of the loop; loss/scorer above their
        # column; checkpoint/merge/infer/calibration after the last loop column. Nothing below.
        declaration = next(d for d in declarations if d['workflow_id'] == key)
        cards, (frame, ) = self._rects(key, geometry, declaration)
        types = {n['id']: n['type'] for n in declaration['nodes']}
        for card in cards:
            if card['id'] in frame['member_ids']:
                continue
            kind = types[card['id']]
            if kind in ('loss', 'scorer', 'rollout'):
                assert card['y'] + card['h'] <= frame['y'], f'{key}.{card["id"]} not above the frame'
                assert frame['x'] <= card['x'] <= frame['x'] + frame['w'], f'{key}.{card["id"]} not over its column'
            elif kind in ('checkpoint', 'merge', 'infer', 'temperature_calibration'):
                assert card['x'] >= frame['x'] + frame['w'], f'{key}.{card["id"]} not after the loop'
            else:
                assert card['x'] + card['w'] <= frame['x'], f'{key}.{card["id"]} not left of the loop'
