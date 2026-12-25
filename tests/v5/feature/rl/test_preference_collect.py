# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch
from concurrent.futures import Future

from swift.dev.utils.scoring import sequence_logps


def test_sequence_logps_materialises_a_future_and_sums_the_response_positions():
    future = Future()
    future.set_result(torch.tensor([[9.0, 9.0, 1.0, 2.0]]))
    out = sequence_logps(future, [{'labels': [-100, -100, 5, 6]}])
    torch.testing.assert_close(out, torch.tensor([3.0]))


def test_sequence_logps_plain_tensor_path_is_unchanged():
    out = sequence_logps(torch.tensor([[9.0, 9.0, 1.0, 2.0]]), [{'labels': [-100, -100, 5, 6]}])
    torch.testing.assert_close(out, torch.tensor([3.0]))


@pytest.mark.parametrize('n_rows, n_features', [(1, 2), (2, 1)])
def test_sequence_logps_rejects_misaligned_batches(n_rows, n_features):
    features = [{'labels': [-100, 5]} for _ in range(n_features)]
    with pytest.raises(RuntimeError, match=f'{n_rows} rows for {n_features} features'):
        sequence_logps(torch.zeros(n_rows, 2), features)


def test_sequence_logps_counts_rows_after_flattening_microbatches():
    groups = [torch.tensor([[0., -1.], [0., -2.]]), torch.tensor([[0., -3.]])]
    features = [{'labels': [-100, 5]} for _ in range(3)]
    torch.testing.assert_close(sequence_logps(groups, features), torch.tensor([-1., -2., -3.]))


def test_scoring_collect_resolves_nested_handles():
    from swift.dev.utils.scoring import collect
    inner = Future()
    inner.set_result(torch.tensor([1.0, 2.0]))
    out = collect({'a': [inner]})
    assert isinstance(out['a'][0], torch.Tensor)
    torch.testing.assert_close(out['a'][0], torch.tensor([1.0, 2.0]))
