# Copyright (c) ModelScope Contributors. All rights reserved.
"""use_megatron_fsdp must actually SHARD parameters, not just be accepted by the config.

``component/megatron/test_fsdp.py`` proves the flag is validated and forwarded into ddp_config, and
that megatron's wrapper classes expose the methods twinkle calls. Every one of those tests is a pure
function of configs or of the class surface -- none constructs a wrapped model. So they cannot see
the original defect this feature was added for: the flag ACCEPTED and then IGNORED, with the wrapper
hardcoded to DistributedDataParallel, replicating parameters while reporting an FSDP run. That is
difficulty (3), "a field existing is not the field being wired".

PLAN (case | input | expected | failure it kills):
* DDP baseline | use_megatron_fsdp=False | plain tensors, full shape on every rank
  | a wrapper that shards when it was not asked to.
* FSDP + optim_grads_params | sharding requested | every parameter is a DTensor placed Shard(0),
  the local shards SUM to the logical row count, and each rank owns strictly less than the whole model
  | the flag being ignored (plain tensors / Replicate placement) -- the silent replication.
* FSDP + no_shard | the megatron default | DTensors but Replicate placement
  | conflating "wrapped by FSDP" with "sharded": no_shard is a legitimate FSDP mode, so a test
    that asserted Shard(0) unconditionally would be wrong, and one that accepted Replicate for
    optim_grads_params would miss the real hole.

Two judged properties were corrected against measurement, because the obvious assertions are wrong:

* Byte totals are NOT the judge. FSDP keeps fp32 main params, so an FSDP run can hold MORE bytes per
  rank than a bf16 DDP replica while still owning only part of the model. Measured here: DDP 40010240
  bytes/rank vs FSDP 80020480 -- comparing bytes would call sharding a failure.
* Per-parameter ``local < logical`` is NOT the judge either. Megatron-FSDP assigns whole parameters
  into per-rank buckets rather than splitting every tensor evenly: measured linear_proj.weight
  (128x128) lands entirely on rank0 (local 128) with rank1 holding 0 rows, while the 151665-row
  embedding splits 75833/75832. So the invariants are the SUM across ranks and the aggregate ownership
  per rank, not a strict per-tensor reduction.

Needs 2 real GPUs; run under torchrun (see _CHILD invocation below).
"""
import os
import pathlib
import subprocess
import sys

import pytest

pytestmark = [pytest.mark.slow, pytest.mark.accel(2)]

_CHILD = r'''
import os
import torch
import torch.distributed as dist
from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallelConfig
from transformers import AutoConfig
from mcore_bridge import ModelConfig, get_mcore_model, hf_to_mcore_config

rank = int(os.environ['RANK'])
world = int(os.environ['WORLD_SIZE'])
torch.cuda.set_device(rank)
dist.init_process_group('nccl')
parallel_state.initialize_model_parallel(1, 1)

model_dir = os.environ['TINY_MODEL_DIR']
strategy = os.environ['SHARDING_STRATEGY']
use_fsdp = os.environ['USE_FSDP'] == '1'

kwargs = hf_to_mcore_config(AutoConfig.from_pretrained(model_dir))
kwargs.pop('use_cpu_initialization', None)
config = ModelConfig(use_cpu_initialization=True, params_dtype=torch.bfloat16, bf16=True, **kwargs)
model = get_mcore_model(config)[0].cuda()
ddp_config = DistributedDataParallelConfig(
    grad_reduce_in_fp32=True,
    use_distributed_optimizer=True,
    use_megatron_fsdp=use_fsdp,
    data_parallel_sharding_strategy=strategy,
)
if use_fsdp:
    from megatron.core.distributed import FullyShardedDataParallel as Wrapper
else:
    from megatron.core.distributed import DistributedDataParallel as Wrapper
wrapped = Wrapper(config=config, ddp_config=ddp_config, module=model)

rows = []
for name, p in wrapped.named_parameters():
    if hasattr(p, 'placements'):
        placement = str(p.placements[0])
        local_rows = p.to_local().shape[0]
        kind = 'dtensor'
    else:
        placement = 'plain'
        local_rows = p.shape[0]
        kind = 'plain'
    rows.append((name, kind, placement, p.shape[0], local_rows))

import json
print('FSDP_PROBE ' + json.dumps({'rank': rank, 'world': world, 'wrapper': type(wrapped).__name__,
                                  'rows': rows}), flush=True)
dist.barrier()
dist.destroy_process_group()
'''


def _repo_root():
    return str(pathlib.Path(__file__).resolve().parents[4])


@pytest.fixture(scope='module')
def tiny_model_dir(tmp_path_factory):
    from tests.v5.tiny import TinyModel
    return TinyModel.build(tmp_path_factory.mktemp('fsdp_shard') / 'model')


def _run(tmp_path, model_dir, *, use_fsdp, strategy, port):
    import torch
    if torch.cuda.device_count() < 2:
        pytest.skip(f'needs 2 GPUs, found {torch.cuda.device_count()}')
    script = tmp_path / 'child.py'
    script.write_text(_CHILD)
    env = dict(os.environ)
    # torchrun exports MASTER_ADDR/MASTER_PORT/RANK/WORLD_SIZE into this process. Passing them on
    # would poison later single-rank tests that use os.environ.setdefault('MASTER_PORT', ...) -- they
    # would inherit this rendezvous instead of their own. Drop the launcher's variables.
    for var in ('MASTER_ADDR', 'MASTER_PORT', 'RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'LOCAL_WORLD_SIZE',
                'GROUP_RANK', 'ROLE_RANK', 'ROLE_NAME', 'ROLE_WORLD_SIZE', 'TORCHELASTIC_RUN_ID'):
        env.pop(var, None)
    root = _repo_root()
    env['PYTHONPATH'] = root + os.pathsep + env.get('PYTHONPATH', '')
    env['TINY_MODEL_DIR'] = str(model_dir)
    env['USE_FSDP'] = '1' if use_fsdp else '0'
    env['SHARDING_STRATEGY'] = strategy
    env.setdefault('FLASHINFER_DISABLE_VERSION_CHECK', '1')
    proc = subprocess.run(
        [sys.executable, '-m', 'torch.distributed.run', '--nproc_per_node=2',
         f'--master_port={port}', str(script)],
        env=env, cwd=root, capture_output=True, text=True, timeout=900)
    import json
    # torchrun multiplexes both ranks' stdout; concurrent FSDP_PROBE prints can interleave at the byte
    # level, merging two payloads onto one line (json.loads then raises "Extra data"). Scan every
    # FSDP_PROBE marker and raw_decode the JSON object after it, independent of line boundaries.
    decoder = json.JSONDecoder()
    reports = []
    stdout = proc.stdout
    idx = 0
    while True:
        pos = stdout.find('FSDP_PROBE ', idx)
        if pos < 0:
            break
        start = pos + len('FSDP_PROBE ')
        obj, end = decoder.raw_decode(stdout, start)
        reports.append(obj)
        idx = end
    assert len(reports) == 2, \
        f'expected 2 rank reports, got {len(reports)}\nstdout:{proc.stdout[-2000:]}\nstderr:{proc.stderr[-2000:]}'
    return reports


def test_ddp_replicates_plain_tensors(tmp_path, tiny_model_dir):
    """The baseline: without the flag, nothing is sharded and tensors are not DTensors."""
    reports = _run(tmp_path, tiny_model_dir, use_fsdp=False, strategy='no_shard', port=29691)
    for rep in reports:
        assert rep['wrapper'] == 'DistributedDataParallel'
        for name, kind, placement, logical, local in rep['rows']:
            assert kind == 'plain', f'{name} became a DTensor on a plain DDP run'
            assert local == logical, f'{name} was sharded on a plain DDP run'


def test_fsdp_with_param_sharding_really_shards(tmp_path, tiny_model_dir):
    """The hole this feature exists to close: the flag must change what each rank OWNS."""
    reports = _run(tmp_path, tiny_model_dir, use_fsdp=True,
                   strategy='optim_grads_params', port=29692)
    for rep in reports:
        assert 'FullyShardedDataParallel' in rep['wrapper'], \
            f"use_megatron_fsdp=True produced {rep['wrapper']}: the flag was ignored"
        for name, kind, placement, logical, local in rep['rows']:
            assert kind == 'dtensor', f'{name} is not a DTensor under Megatron-FSDP'
            assert placement == 'S(0)', \
                f'{name} placement is {placement}, not Shard(0): parameters are replicated, not sharded'

    # The shards must PARTITION each parameter: sum of local rows == logical rows.
    for name, _, _, logical, _ in reports[0]['rows']:
        total = sum(local for rep in reports for n, _, _, _, local in rep['rows'] if n == name)
        assert total == logical, f'{name}: local shards sum to {total}, expected {logical}'

    # And no rank may hold the whole model -- that is exactly the silent-replication defect.
    logical_total = sum(logical for _, _, _, logical, _ in reports[0]['rows'])
    for rep in reports:
        owned = sum(local for _, _, _, _, local in rep['rows'])
        assert owned < logical_total, \
            f"rank{rep['rank']} owns all {owned} rows: parameters were replicated, not sharded"


def test_fsdp_no_shard_is_replicated_by_design(tmp_path, tiny_model_dir):
    """megatron's default sharding strategy is 'no_shard': FSDP-wrapped but NOT sharded.

    Pinned so the sharding test above cannot be "fixed" by accepting Replicate, and so a future
    change of megatron's default is visible rather than silently altering memory behaviour.
    """
    reports = _run(tmp_path, tiny_model_dir, use_fsdp=True, strategy='no_shard', port=29693)
    for rep in reports:
        assert 'FullyShardedDataParallel' in rep['wrapper']
        for name, kind, placement, logical, local in rep['rows']:
            assert kind == 'dtensor', f'{name} is not a DTensor under Megatron-FSDP'
            assert placement == 'R', f'{name} placement {placement}: no_shard should replicate'
            assert local == logical