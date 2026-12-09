# Copyright (c) ModelScope Contributors. All rights reserved.
"""Tear down twinkle's Ray cluster + infra globals between in-process runs.

twinkle has no public shutdown; without a reset a second mode='ray' run collides on the
deterministic worker-actor name and stale infra globals leak between runs. Safe after run_sft
returns (histories are materialized); a best-effort no-op when Ray was never touched.
"""
import os


def reset_twinkle_runtime() -> None:
    """Reset twinkle's Ray session and infra globals to their import-time defaults."""
    try:
        from twinkle.infra._ray import RayHelper
        if RayHelper.ray_inited():
            RayHelper.shutdown()
    except Exception:  # noqa: BLE001 -- teardown is best-effort; never mask a caller's own result
        pass
    try:
        import ray
        if ray.is_initialized():
            ray.shutdown()
    except Exception:  # noqa: BLE001
        pass
    try:
        import twinkle.infra as infra

        # Restore _mode to the import-time default, NOT None: runs that never call initialize()
        # rely on it, and @remote_class __init__ raises "Unsupported mode: None".
        infra._mode = 'ray' if os.environ.get('TWINKLE_MODE', 'local') == 'ray' else 'local'
        infra._device_group, infra._device_mesh = None, None
    except Exception:  # noqa: BLE001
        pass
    try:
        # AcceleratorState/PartialState are process-global singletons fixed at first init; clear
        # both between tests or a later run with a different setting raises "already initialized".
        from accelerate.state import AcceleratorState
        AcceleratorState._reset_state(reset_partial_state=True)
    except Exception:  # noqa: BLE001
        pass
