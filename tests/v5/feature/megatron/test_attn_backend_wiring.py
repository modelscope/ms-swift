# Copyright (c) ModelScope Contributors. All rights reserved.
"""TE's attention-backend selection is process-wide (it sets NVTE_* env), so each backend case must
run in a fresh subprocess with a clean env."""
import os
import pathlib
import pytest
import subprocess
import sys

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
    """Each requested kernel must be the one the constructed model dispatches to (enum identity)."""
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
    # TE's backend selection is process-wide via NVTE_* env, which children inherit; clear the attn
    # selectors so each child starts clean and TE derives them from the requested attention_backend.
    for _k in ('NVTE_FLASH_ATTN', 'NVTE_FUSED_ATTN', 'NVTE_UNFUSED_ATTN'):
        env.pop(_k, None)
    # The child imports tests.v5.tiny, so the repo root must be importable.
    env['PYTHONPATH'] = root + os.pathsep + env.get('PYTHONPATH', '')
    proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, env=env, cwd=root, timeout=540)
    assert 'ATTN_WIRING_OK' in proc.stdout, (f'attn_impl={name!r} did not reach the built model as the resolved enum.\n'
                                             f'stdout:\n{proc.stdout[-3000:]}\nstderr:\n{proc.stderr[-3000:]}')
