# Copyright (c) ModelScope Contributors. All rights reserved.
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


def test_scoring_collect_resolves_nested_handles():
    from swift.dev.utils.scoring import collect
    inner = Future()
    inner.set_result(torch.tensor([1.0, 2.0]))
    out = collect({'a': [inner]})
    assert isinstance(out['a'][0], torch.Tensor)
    torch.testing.assert_close(out['a'][0], torch.tensor([1.0, 2.0]))
