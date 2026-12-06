# Copyright (c) ModelScope Contributors. All rights reserved.
"""attn_impl must reach the REAL model's config.attention_backend as the right ENUM member.

``component/megatron/test_attn_backend.py`` covers the resolver and asserts, with mocks, that
``build_model`` forwards ``attention_backend``/``attn_impl``. It never constructs a model, so it
cannot see the failure mode this file pins: mcore stores the value on a plain dataclass and tests it
by IDENTITY (``self.attention_backend == AttnBackend.flash``). A string type-checks fine and then
compares unequal to every member, so the run silently takes a different kernel -- the refactor's
difficulty (3), "a field existing is not the field being wired", which already bit ``attn_impl`` on
Megatron while the audit stayed green.

PLAN (case | input | expected | failure it kills):
* each backend name reaches the model | flash/fused/unfused/auto + the HF aliases sdpa/eager
  | the built decoder's config.attention_backend IS the resolved enum member (identity, not ==)
  | a string or a look-alike landing on the config: every forwarding assertion still passes while
    mcore's identity comparisons all miss and the kernel silently differs.

ONE PROCESS PER BACKEND, deliberately. TE's attention-backend selection is PROCESS-WIDE (it sets
NVTE_* env and asserts compatibility): building 'flash' then 'fused' in one process raises
"NVTE_FLASH_ATTN is set to 1, but attention_backend='fused' ... require 0". That is a real
constraint on the code under test, not a defect -- so each case runs in a fresh subprocess rather
than asserting a false failure in-process.
"""
import os
import pathlib
import subprocess
import sys

import pytest

pytestmark = [pytest.mark.slow, pytest.mark.accel(1)]

# attn_impl -> the AttnBackend member it must resolve to. The HF aliases are included because
# attn_impl is ONE shared field: a config written for the transformers backend arrives here unchanged.
_CASES = [
    ('flash', 'flash'),
    ('fused', 'fused'),
    ('unfused', 'unfused'),
    ('auto', 'auto'),
    ('sdpa', 'unfused'),
    ('eager', 'local'),
]

_CHILD = r'''
import os, pathlib, tempfile
import torch, torch.distributed as dist
from megatron.core import parallel_state
from megatron.core.transformer.enums import AttnBackend
from transformers import AutoConfig
from mcore_bridge import ModelConfig, get_mcore_model, hf_to_mcore_config
from swift.dev.utils.naming import resolve_megatron_attn_backend
from tests.v5.tiny import TinyModel

name, expected = {name!r}, {expected!r}
model_dir = TinyModel.build(pathlib.Path(tempfile.mkdtemp()) / 'model')
hf_config = AutoConfig.from_pretrained(model_dir)
os.environ.setdefault('MASTER_ADDR', '127.0.0.1')
os.environ['MASTER_PORT'] = {port!r}
if not dist.is_initialized():
    dist.init_process_group('nccl', rank=0, world_size=1)
if not parallel_state.model_parallel_is_initialized():
    parallel_state.initialize_model_parallel(1, 1)

backend = resolve_megatron_attn_backend(name)
assert backend is getattr(AttnBackend, expected), f'resolver: {{backend!r}} != AttnBackend.{{expected}}'

kwargs = hf_to_mcore_config(hf_config)
kwargs.pop('use_cpu_initialization', None)
kwargs['attention_backend'] = backend
config = ModelConfig(use_cpu_initialization=True, params_dtype=torch.bfloat16, bf16=True, **kwargs)
model = get_mcore_model(config)[0]
got = model.decoder.config.attention_backend
# IDENTITY, not equality: mcore's own dispatch compares by identity, and a plain-dataclass field
# accepts a look-alike string that would compare unequal to every member.
assert got is backend, f'attn_impl={{name!r}}: built model reads {{got!r}}, expected {{backend!r}}'
assert isinstance(got, AttnBackend), f'attention_backend is not an enum member: {{type(got)}}'
print('ATTN_WIRING_OK')
'''


def _repo_root():
    """The ms-swift repo root (tests/ lives directly under it)."""
    return str(pathlib.Path(__file__).resolve().parents[4])


@pytest.mark.parametrize('name, expected', _CASES)
@pytest.mark.timeout(600)
def test_attn_impl_reaches_the_built_model_as_an_enum(name, expected, tmp_path):
    """Each requested kernel must be the one the constructed model will dispatch to.

    Reverse-verify: forward ``backend.name`` (a string) instead of the enum and the child fails on
    ``got is backend`` -- exactly the silent-kernel-substitution bug, which no forwarding assertion
    in the component suite can observe.
    """
    script = tmp_path / 'attn_child.py'
    # Allocate a free port per child: a fixed port (or one inherited from a prior test's lingering
    # MASTER_PORT) collides when the suite runs these subprocesses back-to-back (EADDRINUSE).
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as _s:
        _s.bind(('127.0.0.1', 0))
        _port = str(_s.getsockname()[1])
    script.write_text(_CHILD.format(name=name, expected=expected, port=_port))
    root = _repo_root()
    env = dict(os.environ)
    env['MASTER_PORT'] = _port
    # TE's attention-backend selection is PROCESS-WIDE and sets NVTE_* in os.environ. An earlier
    # in-process megatron test (fp8/FSDP/seq_cls) leaves NVTE_FLASH_ATTN/NVTE_FUSED_ATTN set in the
    # pytest process; a fresh subprocess still INHERITS that env, so the per-case backend conflicts
    # ("NVTE_FUSED_ATTN is set to 1, but attention_backend='flash' require 0"). Clear the attn selectors
    # so each child starts clean and TE derives them from the requested attention_backend -- this
    # completes the one-process-per-backend isolation (process AND env), not just the port.
    for _k in ('NVTE_FLASH_ATTN', 'NVTE_FUSED_ATTN', 'NVTE_UNFUSED_ATTN'):
        env.pop(_k, None)
    # The child imports tests.v5.tiny, so the repo root must be importable.
    env['PYTHONPATH'] = root + os.pathsep + env.get('PYTHONPATH', '')
    proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, env=env,
                          cwd=root, timeout=540)
    assert 'ATTN_WIRING_OK' in proc.stdout, (
        f'attn_impl={name!r} did not reach the built model as the resolved enum.\n'
        f'stdout:\n{proc.stdout[-3000:]}\nstderr:\n{proc.stderr[-3000:]}')