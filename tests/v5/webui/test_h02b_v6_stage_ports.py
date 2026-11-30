# Copyright (c) ModelScope Contributors. All rights reserved.
"""H02b: the v6 port renames on the data/signal stages (M71-M74, M77-M79).

The repaired sibling fixtures (test_components.py / _fakes.py) cover the ScoreStage trajectory
lane and the graph declarations. What remains unasserted there, and what this file pins, is:

* M71 the widened streaming-driver refusal (wired episode + max_completion_length budget);
* M72 GenerateStage emitting ``trajectory`` (was ``traj``);
* M73 ScoreStage's ``score`` output port (the repaired case asserts trajectory/metric only);
* M74 SelectStage reading ``inputs['score']`` and emitting ``score`` (was ``scores``);
* M77 ModelForwardStage scoring the wired ``trajectory`` lane, not the positional batch;
* M78 PrivilegedViewStage emitting ``trajectory``;
* M79 AdvantageStage reading ``inputs['score']`` and emitting ``trajectory``.

All transforms are the REAL twinkle carriers in local mode (no ray, no engine, no weights).
The only boundary stand-ins are the episode callable (M72) and the recording ``forward_only``
model (M77) -- the GPU/engine seams the map itself names; every changed line runs for real.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from swift.dev.webui.component import ComponentError
from swift.dev.webui.components.data import GenerateStage, ScoreStage, SelectStage, StreamingDriverComponent
from swift.dev.webui.components.signals import AdvantageStage, ModelForwardStage, PrivilegedViewStage

from ._fakes import MODEL_ID


def test_streaming_driver_episode_refuses_the_completion_budget():
    """M71: a wired episode samples with its own generation_config -- the RL completion budget
    included. The refusal condition widened from `gen_kv` to `gen_kv or 'max_completion_length'
    in rl_kv`; the budget-only spelling must raise, naming the budget."""
    driver = StreamingDriverComponent('sd', {'rl_config': {'max_completion_length': 3072}})
    inputs = {'episode': object(), 'prompts': SimpleNamespace(type='dataloader', obj=object())}
    with pytest.raises(ComponentError, match='completion budget included'):
        driver._build_driver(inputs)


def test_generate_stage_emits_the_trajectory_port():
    """M72: invoke returns {'trajectory': rollout(trajs)} -- the old 'traj' key is gone."""
    rows = [{'messages': [{'role': 'user', 'content': 'q'}]}]
    seen = []

    def episode(trajs):
        seen.append(trajs)
        return trajs

    stage = GenerateStage('gen', {'num_generations': 2})
    out = stage.invoke({'episode': episode, 'prompts': rows}, None)
    assert set(out) == {'trajectory'}
    assert len(out['trajectory']) == 2
    assert len(seen) == 1 and seen[0] is out['trajectory']
    # the real TrajectoryUpdate.expand_prompts ran: distinct identities, one shared group
    assert out['trajectory'][0]['group_key'] == out['trajectory'][1]['group_key']
    assert out['trajectory'][0]['episode_id'] != out['trajectory'][1]['episode_id']


def test_score_stage_emits_the_score_port_aligned_with_the_rows():
    """M73: the output dict carries 'score' (was 'scores'): one row-shaped score fact per
    trajectory, exactly TrajectoryUpdate.score_rows' contract."""
    rows = [{'messages': [{'role': 'user', 'content': 'q'}]} for _ in range(2)]
    scorers = [('math', lambda rs: [1.0, 0.0])]
    stage = ScoreStage('sc', {})
    out = stage.invoke({'scorers': scorers, 'trajectory': rows}, [])
    assert 'scores' not in out
    assert out['score'] == [
        {'rewards': {'orm': {'math': 1.0}}, 'prm_segments': None},
        {'rewards': {'orm': {'math': 0.0}}, 'prm_segments': None},
    ]
    assert [row['rewards']['orm']['math'] for row in out['trajectory']] == [1.0, 0.0]


def test_select_stage_reads_and_emits_the_score_port():
    """M74: select reads inputs['score'] (was 'scores') and emits 'score' aligned with the kept
    batch. The explicit score facts carry values the rows do not, so ignoring the port is visible."""
    rows = [
        {'episode_id': 'e0', 'rewards': {'orm': {'math': 1.0}}},
        {'episode_id': 'e1', 'rewards': {'orm': {'math': 0.0}}},
    ]
    facts = [
        {'rewards': {'orm': {'math': 9.0}}, 'prm_segments': None},
        {'rewards': {'orm': {'math': 8.0}}, 'prm_segments': None},
    ]
    stage = SelectStage('sel', {'select': 'threshold', 'threshold': 0.5})
    out = stage.invoke({'batch': rows, 'score': facts}, None)
    assert 'scores' not in out
    assert out['batch'] == [rows[0]]
    assert out['score'] == [facts[0]]
    assert out['metric']['values'] == {'kept': 1, 'dropped': 1}


class _RecordingForward:
    """The model boundary: records the features the stage hands to forward_only."""

    def __init__(self):
        self.calls = []

    def forward_only(self, **kwargs):
        self.calls.append(kwargs)
        return {'logps': [[0.0] * len(row['input_ids']) for row in kwargs['inputs']]}


def test_model_forward_scores_the_wired_trajectory_not_the_positional_batch():
    """M77: the wired 'trajectory' lane is the data THIS forward scores; the positional batch
    is only the frame source's batch. Pre-encoded rows ride encode_rows verbatim, so the oracle
    is exact identity -- no tokenizer ambiguity."""
    traj_rows = [{'input_ids': [1, 2, 3], 'labels': [-100, 2, 3]}]
    batch_rows = [{'input_ids': [9, 9], 'labels': [-100, 9]}]
    model = _RecordingForward()
    stage = ModelForwardStage('fwd', {'tokenizer': MODEL_ID, 'outputs': ['logps']})
    out = stage.invoke({'model': model, 'trajectory': traj_rows}, batch_rows)
    assert set(out) == {'out'}
    assert len(model.calls) == 1
    assert model.calls[0]['inputs'] == traj_rows
    assert model.calls[0]['compute_loss'] is False
    assert model.calls[0]['output_fields'] == ('logps',)


def test_model_forward_unwired_trajectory_fails_loudly():
    """M77 refusal half: no trajectory lane and no positional batch -> the renamed message."""
    stage = ModelForwardStage('fwd', {'tokenizer': MODEL_ID, 'outputs': ['logps']})
    with pytest.raises(ComponentError, match='wired trajectory input'):
        stage.invoke({'model': _RecordingForward()}, None)


def test_privileged_view_emits_the_trajectory_port():
    """M78: invoke returns {'trajectory': view(rows)}; rows without teacher_prompt pass through
    unchanged (the real twinkle PrivilegedView, local mode)."""
    rows = [{'messages': [{'role': 'user', 'content': 'q'}], 'episode_id': 'e0'}]
    stage = PrivilegedViewStage('pv', {'tokenizer': MODEL_ID})
    out = stage.invoke({'trajectory': rows}, None)
    assert set(out) == {'trajectory'}
    assert out['trajectory'] == rows
    with pytest.raises(ComponentError, match='wired trajectory input'):
        stage.invoke({}, None)


def test_advantage_stage_reads_the_score_port_and_emits_trajectory():
    """M79: the estimator consumes inputs['score'] (was 'scores') and the stage emits
    'trajectory'. The explicit score facts FLIP the rows' own rewards, so a stage that drops
    the port computes the opposite advantages -- a hand-computed +-0.5 oracle (scale none)."""
    trajs = [
        {'episode_id': 'e0', 'group_key': 'g', 'input_ids': [0, 5, 6], 'labels': [-100, 5, 6],
         'response_token_ids': [5, 6], 'response_positions': [1, 2],
         'rollout_logps': [-0.1, -0.2], 'rewards': {'orm': {'math': 1.0}}},
        {'episode_id': 'e1', 'group_key': 'g', 'input_ids': [0, 7, 8], 'labels': [-100, 7, 8],
         'response_token_ids': [7, 8], 'response_positions': [1, 2],
         'rollout_logps': [-0.3, -0.4], 'rewards': {'orm': {'math': 0.0}}},
    ]
    facts = [
        {'rewards': {'orm': {'math': 0.0}}, 'prm_segments': None},
        {'rewards': {'orm': {'math': 1.0}}, 'prm_segments': None},
    ]
    stage = AdvantageStage('adv', {'estimator': 'grpo', 'num_generations': 2,
                                   'kwargs': {'scale_rewards': 'none'}})
    out = stage.invoke({'trajectory': trajs, 'score': facts}, None)
    assert 'traj' not in out
    assert out['trajectory'][0]['advantages'] == [-0.5, -0.5]
    assert out['trajectory'][1]['advantages'] == [0.5, 0.5]
    assert 'values' in out['metric']
    with pytest.raises(ComponentError, match='wired trajectory batch'):
        stage.invoke({}, None)
