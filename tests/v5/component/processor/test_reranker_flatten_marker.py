# Copyright (c) ModelScope Contributors. All rights reserved.
"""H02 M28 -- ``InputProcessor._flatten_reranker_rows`` drops the ``_trajectory_columns`` marker.

The marker is itself a LIST (of column names). It must drop out together with the columns it names:
left in, it is a list-valued field indexed by candidate index below, so any query with MORE candidates
than the marker has entries overruns it -> ``IndexError``. The fix adds ``| {'_trajectory_columns'}``
to the dropped metadata set. Pure CPU, no template/weights/network.

Reverse: drop the ``| {'_trajectory_columns'}`` term -> the marker survives, is indexed past its end
on the second candidate -> ``IndexError`` (and leaks into the flat rows).
"""
from swift.dev.processor import InputProcessor


def test_flatten_reranker_drops_trajectory_marker():
    """M28: a reranker row whose marker has fewer entries than candidates flattens cleanly.

    Kills: the marker left in the row (IndexError on candidate index >= len(marker), marker leakage).
    Reverse: remove ``| {'_trajectory_columns'}`` from the metadata set -> IndexError / leaked marker.
    """
    ip = InputProcessor(task_type="reranker")
    # 4 candidates (1 positive + 3 negatives); the marker names ONE column ('extra') and so has 1 entry.
    row = {
        "input_ids": [[1, 2], [3, 4], [5, 6], [7, 8]],
        "labels": [1, 0, 0, 0],
        "_trajectory_columns": ["extra"],
        "extra": ["a", "b", "c", "d"],
    }
    flat = ip._flatten_reranker_rows([row])  # must not IndexError on the marker overrun
    assert len(flat) == 4
    assert [r["labels"] for r in flat] == [1, 0, 0, 0]
    assert [r["input_ids"] for r in flat] == [[1, 2], [3, 4], [5, 6], [7, 8]]
    # neither the marker nor the column it names leaks into the per-candidate rows
    assert all("_trajectory_columns" not in r and "extra" not in r for r in flat)
