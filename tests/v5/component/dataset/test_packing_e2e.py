# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import os
import pytest
from itertools import chain

MODEL = os.environ.get('SWIFT_TEST_MODEL', '/mnt/workspace/yzhao/tastelikefeet/Qwen3.5-4B-CM-v2')
MODEL_TYPE = os.environ.get('SWIFT_TEST_MODEL_TYPE', 'qwen3_5')

needs_model = pytest.mark.skipif(not os.path.isdir(MODEL), reason=f'no local model at {MODEL}')

# Short, varied-length rows. Lengths differ so a packing plan has a real choice to make, and are small
# enough that a modest ``packing_length`` still groups several of them together.
ROWS = [
    {
        'query': 'hello there, how are you doing today',
        'response': 'fine'
    },
    {
        'query': 'hi',
        'response': 'ok'
    },
    {
        'query': 'give me a somewhat longer answer please',
        'response': 'sure, here is a longer answer for you'
    },
    {
        'query': 'and one more',
        'response': 'done'
    },
    {
        'query': 'count to three',
        'response': 'one two three'
    },
    {
        'query': 'name a colour',
        'response': 'blue'
    },
    {
        'query': 'what is the capital of france',
        'response': 'paris'
    },
    {
        'query': 'say something short',
        'response': 'yes'
    },
]

# Rows encode to ~33-47 tokens each; a budget of 100 groups two or three per pack while
# no single row overflows it, so the plan partitions the whole dataset.
PACKING_LENGTH = 100


def write_jsonl(path, rows):
    with open(path, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    return str(path)


@pytest.fixture(scope='module')
def processor():
    from swift.model import get_model_processor
    return get_model_processor(MODEL, load_model=False, model_type=MODEL_TYPE)[1]


def build_template(processor, max_length=8192):
    from swift.template import get_template
    template = get_template(processor, template_type='qwen2_5', max_length=max_length)
    template.set_mode('train')
    return template


def assert_packed_concatenation(template, group):
    """One packed group collates into a single concatenated sequence whose position_ids
    restart at 0 for each member -- the layout flash-attn reads as separate sequences."""
    assert len(group) > 1, 'this group must hold several members, or packing is proven nothing'
    batch = template.data_collator([group])

    lengths = [row['length'] for row in group]
    total = sum(lengths)
    # padding_free packs the whole group into one row: shape is (1, total), not (members, ...).
    assert batch['input_ids'].shape == (1, total)
    assert batch['labels'].shape == (1, total)

    # position_ids is the concatenation of range(len) per member -- one 0-reset per member.
    position_ids = batch['position_ids'].flatten().tolist()
    expected = list(chain.from_iterable(range(length) for length in lengths))
    assert position_ids == expected
    assert position_ids.count(0) == len(group)


# ---- the map-style path: plan globally from measured lengths (needs the model) ----------------


@needs_model
def test_packing_dataset_partitions_and_plans(processor, tmp_path):
    """PackingDataset measures every row, then groups the indices so nothing is lost or doubled."""
    from swift.dev.dataset import PackingDataset, load_dataset

    path = write_jsonl(tmp_path / 'a6_map.jsonl', ROWS)
    train, _ = load_dataset([path])
    template = build_template(processor)
    pds = PackingDataset(template, train, load_from_cache_file=False, packing_length=PACKING_LENGTH)

    # Packing must have been switched on downstream, or the collator would pad instead of concatenating.
    assert template.packing is True and template.padding_free is True
    assert len(pds) == len(pds.packed_idx) > 0
    # Every encodable row lands in exactly one group: no row dropped, none counted twice.
    assert sorted(chain.from_iterable(pds.packed_idx)) == list(range(len(train)))
    # And packing actually packed -- at least one group holds more than one member.
    assert max(len(group) for group in pds.packed_idx) > 1
    # Each group's planned length is the sum of its members' measured lengths, within the budget.
    for group_idx, members in enumerate(pds.packed_idx):
        assert pds.packed_length[group_idx] == sum(pds.lengths[i] for i in members)


@needs_model
def test_packing_dataset_group_collates_into_one_concatenated_sequence(processor, tmp_path):
    """The hand-off: __getitem__ returns a group, and the template concatenates it into one sequence."""
    from swift.dev.dataset import PackingDataset, load_dataset

    path = write_jsonl(tmp_path / 'a6_collate.jsonl', ROWS)
    train, _ = load_dataset([path])
    template = build_template(processor)
    pds = PackingDataset(template, train, load_from_cache_file=False, packing_length=PACKING_LENGTH)

    group_index = next(i for i, members in enumerate(pds.packed_idx) if len(members) > 1)
    group = pds[group_index]
    # A group is a list of encoded rows, each already carrying tokens and its own length.
    assert isinstance(group, list) and all('input_ids' in row for row in group)
    assert_packed_concatenation(template, group)


@needs_model
def test_sequential_strategy_preserves_dataset_order(processor, tmp_path):
    """'sequential' next-fit keeps sample order (flattened plan reads 0..N-1); 'binpack' may reorder."""
    from swift.dev.dataset import PackingDataset, load_dataset

    path = write_jsonl(tmp_path / 'a6_seq.jsonl', ROWS)
    train, _ = load_dataset([path])
    template = build_template(processor)
    pds = PackingDataset(
        template, train, load_from_cache_file=False, packing_length=PACKING_LENGTH, packing_strategy='sequential')
    assert list(chain.from_iterable(pds.packed_idx)) == list(range(len(train)))


# ---- the streaming path: pack over a sliding window, lengths known only as rows arrive ---------


@needs_model
def test_iterable_packing_dataset_packs_a_stream(processor, tmp_path):
    """IterablePackingDataset packs a sliding window as rows arrive; iteration yields groups of
    already-encoded rows that must collate like the map-style __getitem__ groups."""
    from swift.dev.dataset import IterablePackingDataset, load_dataset

    path = write_jsonl(tmp_path / 'a6_stream.jsonl', ROWS)
    train, _ = load_dataset([path], streaming=True)
    template = build_template(processor)
    ipds = IterablePackingDataset(template, train, num_proc=1, packing_interval=4, packing_length=PACKING_LENGTH)

    groups = list(ipds)
    assert groups, 'the stream produced no packed groups'
    # Every yielded group is a list of encoded rows; at least one holds several members.
    assert all(isinstance(group, list) and all('input_ids' in row for row in group) for group in groups)
    multi = next(group for group in groups if len(group) > 1)
    assert_packed_concatenation(template, multi)


# ---- the streaming worker lifecycle: no orphaned packing children ----------------------------


def make_stream_packer(processor, tmp_path, name, dataset=None, num_proc=2):
    from swift.dev.dataset import IterablePackingDataset, load_dataset

    if dataset is None:
        path = write_jsonl(tmp_path / name, ROWS)
        dataset, _ = load_dataset([path], streaming=True)
    template = build_template(processor)
    return IterablePackingDataset(
        template, dataset, num_proc=num_proc, packing_interval=4, packing_length=PACKING_LENGTH)


def assert_reaped(workers):
    """Every packing child must be joined and reaped -- no live orphan, no unreaped zombie."""
    assert workers, 'the packer must have started workers'
    for worker in workers:
        worker.join(timeout=30)
        assert not worker.is_alive(), f'packing child {worker.pid} leaked (still alive)'
        assert worker.exitcode is not None, f'packing child {worker.pid} was never reaped'


@needs_model
def test_iterable_packing_workers_reaped_after_drain(processor, tmp_path):
    """Draining the stream to exhaustion reaps every packing child."""
    ipds = make_stream_packer(processor, tmp_path, 'h01_drain.jsonl')
    workers = list(ipds.workers)
    assert all(worker.is_alive() for worker in workers)
    groups = list(ipds)
    assert groups, 'the stream produced no packed groups'
    assert_reaped(workers)


@needs_model
def test_iterable_packing_workers_reaped_after_early_break(processor, tmp_path):
    """Breaking out of iteration early (generator close) reaps every packing child."""
    import gc

    ipds = make_stream_packer(processor, tmp_path, 'h01_break.jsonl')
    workers = list(ipds.workers)
    for _ in ipds:
        break
    gc.collect()  # drop the suspended generator -> its finally reaps the children
    assert_reaped(workers)


class FailingStream:
    """An iterable that fails after ``fail_after`` rows; module-level so spawn can pickle it
    into the workers."""

    def __init__(self, inner, fail_after):
        self.inner = inner
        self.fail_after = fail_after

    def __iter__(self):
        for i, row in enumerate(self.inner):
            if i == self.fail_after:
                raise RuntimeError('stream failed mid-pack')
            yield row


@needs_model
def test_iterable_packing_workers_reaped_after_stream_exception(processor, tmp_path):
    """A stream that raises mid-pack must not leave the encoding children behind either."""
    from swift.dev.dataset import load_dataset

    path = write_jsonl(tmp_path / 'h01_raise.jsonl', ROWS)
    train, _ = load_dataset([path], streaming=True)
    ipds = make_stream_packer(processor, tmp_path, 'h01_raise.jsonl', dataset=FailingStream(train, 5))
    workers = list(ipds.workers)
    with pytest.raises(RuntimeError, match='stream failed mid-pack'):
        list(ipds)
    assert_reaped(workers)


@needs_model
def test_iterable_packing_close_reaps_workers_and_stays_iterable(processor, tmp_path):
    """close() reaps the children; later passes start fresh workers and must not be poisoned
    by sentinels/rows left in the queues."""
    ipds = make_stream_packer(processor, tmp_path, 'h01_close.jsonl')
    workers = list(ipds.workers)
    ipds.close()
    assert_reaped(workers)

    # A pass after close() starts a FRESH set of workers (the old pids are gone for good).
    iterator = iter(ipds)
    group = next(iterator)
    assert isinstance(group, list) and all('input_ids' in row for row in group)
    fresh = list(ipds.workers)
    assert fresh and all(worker.is_alive() for worker in fresh)
    old_pids = {worker.pid for worker in workers}
    assert all(worker.pid not in old_pids for worker in fresh)
    iterator.close()
    assert_reaped(fresh)

    # Two full passes: identical packs, and every child reaped at exhaustion.
    first = list(ipds)
    assert first
    second = list(ipds)
    assert [[row['input_ids'] for row in g] for g in second] == [[row['input_ids'] for row in g] for g in first]
    assert not ipds.workers, 'workers must be reaped at exhaustion, not kept for the next pass'
