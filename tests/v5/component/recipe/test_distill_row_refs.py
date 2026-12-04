# Copyright (c) ModelScope Contributors. All rights reserved.
"""The driver-side distill teacher signal never opens a rollout row.

Under ray the streaming driver hands its rows over as ObjectRefs (``stash``), so a driver-side
``row.get(...)`` is an AttributeError, not a read. The response projection therefore runs on the
scoring ranks (``output_frame='response'``) and the privileged re-encode on its carrier actor.
"""
import pytest

ray = pytest.importorskip('ray')


@pytest.fixture(scope='module')
def ray_cluster():
    ray.init(address='local', num_cpus=2, include_dashboard=False, ignore_reinit_error=True,
             logging_level='ERROR')
    yield
    ray.shutdown()


def test_response_framed_scores_leave_reference_features_closed(ray_cluster):
    from swift.dev.utils.scoring import response_token_scores

    refs = [ray.put({'labels': [-100, 11, 12]}), ray.put({'labels': [-100, 13]})]
    frame = {'logps': [[1.0, 2.0], [3.0]], 'field_frames': {'logps': 'response'}}
    assert response_token_scores(frame, refs) == [[1.0, 2.0], [3.0]]
    with pytest.raises(RuntimeError, match='rows for'):
        response_token_scores({'logps': [[1.0]], 'field_frames': {'logps': 'response'}}, refs)


def test_response_logps_asks_the_scorer_for_the_response_frame(ray_cluster):
    from swift.dev.recipe.distill import signal

    seen = {}

    class _Scorer:

        class device_mesh:
            data_world_size = 1

        def forward_only(self, *, inputs, **kwargs):
            seen['inputs'] = inputs
            seen['kwargs'] = kwargs
            return {'logps': [[0.5, 0.25]], 'field_frames': {'logps': 'response'}}

    refs = [ray.put({'labels': [-100, 11, 12]})]
    out = signal._response_logps(_Scorer(), refs, train_batch_size=1)
    assert out == [[0.5, 0.25]]
    assert seen['kwargs']['output_frame'] == 'response'
    assert seen['kwargs']['output_fields'] == ('logps',)
    # the rows travel to the scorer exactly as they arrived: still references, never opened here
    assert isinstance(seen['inputs'][0], ray.ObjectRef)

@pytest.mark.parametrize('groups', [['g', 'g'], ['g0', 'g1']])
def test_mopd_scores_every_teacher_not_just_the_last(monkeypatch, groups):
    """K channels must come from K DISTINCT teachers.

    The task lambdas are built in a comprehension; a free ``teacher`` loop variable is late-binding,
    so every channel would score with the last teacher and the probability mixture would silently
    collapse to K copies of it (same group serial, disjoint groups overlapped -- both paths).
    """
    from types import SimpleNamespace

    from swift.dev.recipe.distill import signal

    calls = []

    class _Teacher:

        def __init__(self, name):
            self.name = name

    def fake_logps(scorer, features, *, train_batch_size, disable_lora=False):
        calls.append(scorer.name)
        return [[0.0]]

    monkeypatch.setattr(signal, '_response_logps', fake_logps)
    cluster = SimpleNamespace(
        signal='multi_logps', teachers=[_Teacher('a'), _Teacher('b')],
        teacher_options={'train_batch_size': 1, 'teacher_groups': groups, 'teacher_weights': [0.6, 0.4]})
    out = signal.teacher_signal(cluster, [{'labels': [-100, 1]}], True)
    assert sorted(calls) == ['a', 'b']
    assert set(out['teacher_logps']) == {0, 1}
    assert out['teacher_weights'] == (0.6, 0.4)


def test_opsd_reencodes_on_the_privileged_carrier_before_scoring(monkeypatch):
    """The OPSD (``logps``) branch: the rows go to the carrier actor as references, with the
    strict-prompt contract on, and the carrier's output -- never the raw rows -- is what the
    teacher scores. Roll back the wiring (drop ``require_teacher_prompt``, score the raw rows,
    or pick another teacher) and this goes red."""
    from types import SimpleNamespace

    from swift.dev.recipe.distill import signal

    seen = {}

    class _Carrier:

        def __call__(self, trajs, *, require_teacher_prompt=False):
            seen['trajs'], seen['strict'] = trajs, require_teacher_prompt
            return [{'input_ids': [1, 2]}]

    class _Teacher:
        pass

    def fake_logps(teacher, features, *, train_batch_size, disable_lora=False):
        seen['teacher'], seen['features'] = teacher, features
        return [[-0.5]]

    monkeypatch.setattr(signal, '_response_logps', fake_logps)
    teacher = _Teacher()
    cluster = SimpleNamespace(
        signal='logps', privileged=_Carrier(), teachers=[teacher], teacher_options={'train_batch_size': 1})
    rows = [{'response_token_ids': [7]}]
    out = signal.teacher_signal(cluster, rows, True)
    assert seen['trajs'] is rows and seen['strict'] is True
    assert seen['teacher'] is teacher
    # The teacher scores the carrier's re-encoded view, not the raw rollout rows.
    assert seen['features'] == [{'input_ids': [1, 2]}]
    assert out == {'teacher_logps': [[-0.5]]}
