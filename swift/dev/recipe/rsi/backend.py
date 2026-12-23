# Copyright (c) ModelScope Contributors. All rights reserved.
"""The RSI loop's backend: every harness step runs as a detached ``twinkle.harness.worker``.

LocalBackend refuses GPU steps; the loop's shims need them, so this subclass passes GPU steps
within the slots the run declared and reports their occupancy back to the scheduler. The
execution body is unchanged: a ``twinkle.harness.worker`` subprocess that runs the step's argv
and writes the receipt, so a Ctrl-C on the loop leaves productive workers running and a rerun
reuses their jobs through the harness token.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from twinkle.harness.engine import PlanError, atomic_json, digest, read_json
from twinkle.harness.local import LocalBackend


class SwiftBackend(LocalBackend):

    def __init__(self, root, gpu_slots: int):
        super().__init__(root)
        self.gpu_slots = gpu_slots

    def submit(self, step: dict, token: str) -> str:
        found = self.find(token)
        if found:
            return found
        gpus = step.get('gpus', 0)
        if gpus > self.gpu_slots:
            raise PlanError(f'GPU step {step["id"]!r} requests {gpus} card(s); this run declared {self.gpu_slots}')
        if Path(step['result_path']).exists():
            raise PlanError('New tasks need a fresh result path; explicitly reuse a completed receipt')
        ident = digest(token)
        folder = self.jobs / ident
        folder.mkdir(parents=True, exist_ok=True)
        atomic_json(folder / 'job.json', {
            'job_id': ident,
            'token': token,
            'step': step,
            'host': socket.gethostname(),
            'created_at': time.time()
        })
        # The worker runs the swift stack against the ambient twinkle; one package cannot mix two
        # checkouts, so the harness branch is not prepended to PYTHONPATH. RSI_HARNESS_TWINKLE_ROOT
        # (set by the user, inherited here) names the branch checkout, and worker_entry appends it
        # to ``twinkle.__path__`` so ``twinkle.harness`` resolves while business imports stay ambient.
        import swift
        env = dict(os.environ)
        env['PYTHONPATH'] = os.pathsep.join([str(Path(swift.__file__).parents[1]), env.get('PYTHONPATH', '')])
        with (folder / 'worker.log').open('ab') as log:
            subprocess.Popen([sys.executable,
                              str(Path(__file__).parent / 'worker_entry.py'),
                              str(folder / 'job.json')],
                             stdout=log,
                             stderr=subprocess.STDOUT,
                             start_new_session=True,
                             env=env)
        return ident

    def active_resources(self) -> dict:
        gpu = cpu = 0
        uncertain = False
        for path in self.jobs.glob('*/job.json'):
            status = self.status(path.parent.name)['status']
            if status in ('running', 'starting', 'pending'):
                gpus = read_json(path)['step'].get('gpus', 0)
                gpu += gpus
                cpu += not gpus
            uncertain |= status in ('lost', 'unknown')
        # GPU steps wait for CPU steps to drain: both run on the same box, and a shim starting
        # vLLM while a report still writes its receipt is a needless contention.
        return {'gpus': gpu, 'cpu_slots': cpu, 'uncertain': uncertain, 'gpu_requires_idle_cpu': True}
