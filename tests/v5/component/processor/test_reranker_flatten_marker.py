# Copyright (c) ModelScope Contributors. All rights reserved.
"""``_flatten_reranker_rows`` must drop the list-valued ``_trajectory_columns`` marker together with
the columns it names; left in, it is indexed by candidate index and overruns (IndexError)."""
from swift.dev.processor import InputProcessor


def test_flatten_reranker_drops_trajectory_marker():
    """A reranker row whose marker has fewer entries than candidates flattens cleanly."""
    ip = InputProcessor(task_type='reranker')
    # 4 candidates (1 positive + 3 negatives); the marker names ONE column ('extra') and so has 1 entry.
    row = {
        'input_ids': [[1, 2], [3, 4], [5, 6], [7, 8]],
        'labels': [1, 0, 0, 0],
        '_trajectory_columns': ['extra'],
        'extra': ['a', 'b', 'c', 'd'],
    }
    flat = ip._flatten_reranker_rows([row])  # must not IndexError on the marker overrun
    assert len(flat) == 4
    assert [r['labels'] for r in flat] == [1, 0, 0, 0]
    assert [r['input_ids'] for r in flat] == [[1, 2], [3, 4], [5, 6], [7, 8]]
    # neither the marker nor the column it names leaks into the per-candidate rows
    assert all('_trajectory_columns' not in r and 'extra' not in r for r in flat)
