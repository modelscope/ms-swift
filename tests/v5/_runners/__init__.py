# Copyright (c) ModelScope Contributors. All rights reserved.
"""Entry scripts that tests launch under ``torchrun`` as fresh subprocesses.

They are not tests themselves -- collecting them would run a training job at import time -- so they
live here under a private name and are addressed by path, never imported.
"""
import os
import signal
import subprocess
import tempfile
from pathlib import Path
from typing import List


class Runners:
    """Resolve a runner script by name, so callers never rebuild the path themselves."""

    DIR = Path(__file__).parent
    #: How a caller gets a free rendezvous port. NOT ``--master_port=0``: that exports
    #: ``MASTER_PORT=0`` to the workers, so rank 0 binds a random port while rank 1 dials port 0 and
    #: the rendezvous hangs until its timeout (measured: a run stuck in ``init_process_group`` with no
    #: error). The c10d backend resolves port 0 to a real free port and publishes it, which also keeps
    #: concurrent pytest processes -- and a lingering rendezvous from the previous case -- apart.
    RENDEZVOUS = ['--rdzv-backend=c10d', '--rdzv-endpoint=localhost:0']

    @staticmethod
    def path(name: str) -> str:
        script = Runners.DIR / f'{name}.py'
        if not script.exists():
            raise FileNotFoundError(f'no runner named {name!r} in {Runners.DIR}')
        return str(script)

    @staticmethod
    def launch(cmd: List[str], *, timeout: int = 1800) -> 'subprocess.CompletedProcess':
        """Run a torchrun command with a timeout that actually fires; return the finished process.

        ``subprocess.run(capture_output=True, timeout=...)`` is not enough here: it kills torchrun
        itself, but the worker grandchildren inherit the pipes, so ``communicate()`` keeps blocking for
        EOF and the timeout never takes effect (one such run hung for 12 hours instead of 30 minutes).
        Giving torchrun its own process group and killing the whole group is what makes it bounded.

        The group kill is still not sufficient on its own: ray's raylet and workers daemonize into
        their OWN session (measured sid/pgid 1340672 vs the agent's 1340427, reparented to init), so
        ``killpg`` cannot reach them and they hold the inherited pipe open forever -- the post-kill
        ``communicate()`` then blocked 45 min and counting. Redirecting to temporary FILES removes the
        EOF dependency entirely: ``wait()`` returns as soon as torchrun itself exits, so the bound is
        real regardless of what escaped the group.
        """
        with tempfile.TemporaryFile(mode='w+') as out_file, tempfile.TemporaryFile(mode='w+') as err_file:
            proc = subprocess.Popen(
                cmd,
                env=dict(os.environ),
                stdout=out_file,
                stderr=err_file,
                text=True,
                start_new_session=True)
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired as expired:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                proc.wait()
                out_file.seek(0)
                err_file.seek(0)
                out, err = out_file.read(), err_file.read()
                raise AssertionError(f'torchrun exceeded {timeout}s and was killed: {" ".join(cmd)}\n'
                                     f'stdout tail:\n{out[-2000:]}\nstderr tail:\n{err[-3000:]}') from expired
            out_file.seek(0)
            err_file.seek(0)
            return subprocess.CompletedProcess(cmd, proc.returncode, out_file.read(), err_file.read())
