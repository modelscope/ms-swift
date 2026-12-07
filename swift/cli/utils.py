# Copyright (c) ModelScope Contributors. All rights reserved.
import importlib.util
import os


def is_torch_musa_installed():
    """Whether torch_musa (Moore Threads GPU support for PyTorch) is installed.

    It does not import torch, so it is safe to call before torch is loaded. Use
    `transformers.utils.is_torch_musa_available` to check for a usable MUSA device.
    """
    return importlib.util.find_spec('torch_musa') is not None


def is_torchada_available():
    """Whether torchada (the CUDA-to-MUSA adapter for torch_musa) is installed."""
    return importlib.util.find_spec('torchada') is not None


def sync_musa_visible_devices():
    """Honor CUDA_VISIBLE_DEVICES on Moore Threads GPUs.

    torch_musa only reads MUSA_VISIBLE_DEVICES, so move CUDA_VISIBLE_DEVICES over (an explicit MUSA_VISIBLE_DEVICES
    wins), which makes MUSA_VISIBLE_DEVICES the only source of truth. `import torchada` then mirrors it back to
    CUDA_VISIBLE_DEVICES (or drops that when it is unset), so the two stay equal. Must run before torch is imported:
    torch autoloads torch_musa, which reads the variable only once.
    """
    visible_devices = os.environ.pop('CUDA_VISIBLE_DEVICES', None)
    if visible_devices is not None and 'MUSA_VISIBLE_DEVICES' not in os.environ:
        os.environ['MUSA_VISIBLE_DEVICES'] = visible_devices


def try_use_single_device_mode(*, npu_only=False):
    if os.environ.get('SWIFT_SINGLE_DEVICE_MODE', '0') != '1':
        return
    local_rank = os.environ.get('LOCAL_RANK')
    if local_rank is None:
        return

    # select_device sets all three variables. The installed backend determines whether to use the Ascend list.
    if (os.environ.get('ASCEND_RT_VISIBLE_DEVICES') and importlib.util.find_spec('torch_npu') is not None
            and not (is_torch_musa_installed() and is_torchada_available())):
        env_key = 'ASCEND_RT_VISIBLE_DEVICES'
    elif npu_only:
        return
    else:
        # On MUSA the runtime reads MUSA_VISIBLE_DEVICES (see `sync_musa_visible_devices`).
        env_key = 'MUSA_VISIBLE_DEVICES' if 'MUSA_VISIBLE_DEVICES' in os.environ else 'CUDA_VISIBLE_DEVICES'
    visible_devices = os.environ.get(env_key)
    if not visible_devices:
        return
    os.environ[env_key] = visible_devices.split(',')[int(local_rank)]
    os.environ['LOCAL_RANK'] = '0'
