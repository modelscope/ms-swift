# Copyright (c) ModelScope Contributors. All rights reserved.
"""F17 row 04-F-2 / 20-D-4 (ms-swift twin): the preference encoder materialises lazy logps.

Kills: 04-F-2 -- torch.as_tensor recursed into an un-materialised Future's scalar leaves (the KTO
z_KL crash). Reverse: drop the collect() call and the Future case goes red.
Oracle: hand-summed response positions: labels [-100, -100, 5, 6] select positions 2, 3 of
[9, 9, 1, 2] -> 1 + 2 = 3.0.
"""
from concurrent.futures import Future

import torch


class _PairedTemplate:

    def encode(self, row):
        return {'chosen_input_ids': row.get('chosen_ids', []),
                'chosen_labels': list(row.get('chosen_ids', []))}


def _encoder():
    from swift.dev.recipe.rlhf.encoder import PreferenceBatchEncoder
    return PreferenceBatchEncoder(model=None, template=_PairedTemplate(), rl_type='dpo', calculate_kl=False)


def test_sequence_logps_materialises_a_future_and_sums_the_response_positions():
    future = Future()
    future.set_result(torch.tensor([[9.0, 9.0, 1.0, 2.0]]))
    out = _encoder()._sequence_logps(future, [{'labels': [-100, -100, 5, 6]}])
    torch.testing.assert_close(out, torch.tensor([3.0]))


def test_sequence_logps_plain_tensor_path_is_unchanged():
    out = _encoder()._sequence_logps(torch.tensor([[9.0, 9.0, 1.0, 2.0]]),
                                     [{'labels': [-100, -100, 5, 6]}])
    torch.testing.assert_close(out, torch.tensor([3.0]))


def test_scoring_collect_resolves_nested_handles():
    from swift.dev.utils.scoring import collect
    inner = Future()
    inner.set_result(torch.tensor([1.0, 2.0]))
    out = collect({'a': [inner]})
    assert isinstance(out['a'][0], torch.Tensor)
    torch.testing.assert_close(out['a'][0], torch.tensor([1.0, 2.0]))
