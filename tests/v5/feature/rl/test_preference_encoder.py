# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest


class _PairedTemplate:
    """Encodes a row into chosen_/rejected_ prefixed features (the template's rlhf-mode shape)."""

    def encode(self, row):
        # .get(): a row missing one side must reach the ENCODER's guard, not crash the stub first.
        encoded = {}
        if 'chosen_ids' in row:
            encoded['chosen_input_ids'] = row['chosen_ids']
            encoded['chosen_labels'] = list(row['chosen_ids'])
        if 'rejected_ids' in row:
            encoded['rejected_input_ids'] = row['rejected_ids']
            encoded['rejected_labels'] = list(row['rejected_ids'])
        return encoded


def _encoder(rl_type='dpo'):
    from swift.dev.recipe.rlhf.encoder import PreferenceBatchEncoder

    return PreferenceBatchEncoder(model=None, template=_PairedTemplate(), rl_type=rl_type, calculate_kl=False)


def test_paired_interleave_order_and_prefix_strip():
    """Rows encode to [chosen_1, rejected_1, chosen_2, rejected_2, ...] with the
    chosen_/rejected_ prefixes stripped into standalone input_ids/labels features."""
    encoder = _encoder('dpo')
    kwargs = encoder(
        [
            {
                'chosen_ids': [1, 2],
                'rejected_ids': [3, 4]
            },
            {
                'chosen_ids': [5],
                'rejected_ids': [6, 7]
            },
        ],
        micro_batch_size=2,
    )
    features = kwargs['inputs']
    assert [f['input_ids'] for f in features] == [[1, 2], [3, 4], [5], [6, 7]]
    assert [f['labels'] for f in features] == [[1, 2], [3, 4], [5], [6, 7]]
    assert 'chosen_input_ids' not in features[0]  # prefixes stripped, not merged
    assert kwargs['micro_batch_size'] == 4


def test_rm_routes_seq_cls_without_labels():
    """The rm family forwards the head -- task='seq_cls' and no per-token labels (the encoder never
    adds labels back)."""

    class _RmTemplate:

        def encode(self, row):
            return {'chosen_input_ids': row['chosen_ids'], 'rejected_input_ids': row['rejected_ids']}

    from swift.dev.recipe.rlhf.encoder import PreferenceBatchEncoder

    encoder = PreferenceBatchEncoder(model=None, template=_RmTemplate(), rl_type='rm', calculate_kl=False)
    kwargs = encoder([{'chosen_ids': [1], 'rejected_ids': [2]}], micro_batch_size=1)
    assert kwargs['task'] == 'seq_cls'
    assert all('labels' not in f for f in kwargs['inputs'])
    assert [f['input_ids'] for f in kwargs['inputs']] == [[1], [2]]
    assert kwargs['gradient_accumulation_steps'] == 1
    assert kwargs['micro_batch_size'] == 2


def test_missing_side_fails_loudly():
    """A row that encodes only one side is a hard error -- a silent half-row would shift the
    interleave and pair the wrong completions."""
    encoder = _encoder('dpo')
    with pytest.raises(ValueError, match='rejected'):
        encoder([{'chosen_ids': [1]}], micro_batch_size=1)  # stub omits rejected_* -> template got no side


def test_missing_chosen_side_fails_loudly():
    encoder = _encoder('cpo')
    with pytest.raises(ValueError, match='chosen'):
        encoder([{'rejected_ids': [2]}], micro_batch_size=1)


@pytest.mark.parametrize('rl_type', ['dpo', 'cpo', 'orpo', 'simpo'])
@pytest.mark.parametrize('micro_batch_size', [1, 2])
def test_update_uses_backend_micro_batches_without_cross_call_accumulation(rl_type, micro_batch_size):
    """Submit the whole update with backend GA=1 and 2B sequences per paired micro-batch."""
    encoder = _encoder(rl_type)
    rows = [{'chosen_ids': [2 * i], 'rejected_ids': [2 * i + 1]} for i in range(4 * micro_batch_size)]
    kwargs = encoder(rows, micro_batch_size=micro_batch_size)
    assert kwargs['gradient_accumulation_steps'] == 1
    assert kwargs['micro_batch_size'] == 2 * micro_batch_size
    assert [feature['input_ids'] for feature in kwargs['inputs']] == [[i] for i in range(8 * micro_batch_size)]


class _KtoTemplate:
    """KTO-shaped stub. Records each row's own completion next to the synthesized KL-batch partner
    (``rejected_response``) so the test can assert no prompt is paired with its OWN text."""

    def __init__(self):
        self.pairs = []  # (own_completion, kl_partner)

    def encode(self, row):
        own = row['messages'][-1]['content']
        partner = row['rejected_response']
        self.pairs.append((own, partner))
        cid, rid = [ord(own[-1])], [ord(partner[-1])]
        return {
            'chosen_input_ids': cid,
            'chosen_labels': list(cid),
            'rejected_input_ids': rid,
            'rejected_labels': list(rid),
            'label': True,
        }


def _kto_encoder():
    from swift.dev.recipe.rlhf.encoder import PreferenceBatchEncoder

    template = _KtoTemplate()
    # calculate_kl=False + reference=None: the rotation (and its guard) runs in _encode_kto_batch before
    # any forward, so the degenerate-batch behaviour is observable without a model.
    return PreferenceBatchEncoder(model=None, template=template, rl_type='kto', calculate_kl=False), template


def _kto_rows(completions):
    return [{'messages': [{'role': 'assistant', 'content': c}]} for c in completions]


@pytest.mark.parametrize('completions', [['a'], ['a', 'a', 'a']])
def test_kto_degenerate_batch_fails_loudly(completions):
    """A one-row batch -- or one where every completion is identical -- cannot form the mismatched KL
    pair z_KL needs; batch >= 2 with distinct completions is intrinsic to the unpaired objective, so
    the encoder fails loudly instead of self-pairing."""
    encoder, _ = _kto_encoder()
    with pytest.raises(ValueError, match='distinct completions'):
        encoder(_kto_rows(completions), micro_batch_size=len(completions))


@pytest.mark.parametrize('completions', [['a', 'b'], ['a', 'a', 'b'], ['a', 'b', 'a']])
def test_kto_kl_batch_pairs_every_prompt_with_a_distinct_completion(completions):
    """The collision-free rotation gives EVERY row a partner differing from its own completion -- including
    the adjacent-duplicate (['a','a','b']) and wrap-duplicate (['a','b','a']) layouts where a plain
    rotate-by-one (``[last] + rest``) hands a row its own text and trips the template guard."""
    encoder, template = _kto_encoder()
    encoder(_kto_rows(completions), micro_batch_size=len(completions))
    assert len(template.pairs) == len(completions)
    for own, partner in template.pairs:
        assert partner != own, f'KL batch paired {own!r} with its own completion'
