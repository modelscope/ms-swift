# Copyright (c) ModelScope Contributors. All rights reserved.
"""Entry scripts that tests launch under ``torchrun`` as fresh subprocesses.

Never imported (collecting them would run a training job at import time); addressed by path.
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
    #: Free rendezvous port via the c10d backend; NOT ``--master_port=0`` (workers would inherit
    #: MASTER_PORT=0 and the rendezvous hangs until its timeout).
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

        torchrun gets its own process group (killed whole on timeout), and output goes to
        temporary FILES: daemonized ray workers escape the group and would hold inherited pipes
        open forever, so ``wait()`` on torchrun itself is what makes the bound real.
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
