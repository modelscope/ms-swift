# Copyright (c) ModelScope Contributors. All rights reserved.

import sys
from importlib import import_module
from importlib.util import find_spec
from typing import TYPE_CHECKING


def _register_fla_module_aliases() -> None:
    # MCore 0.18 and mcore-bridge still import the pre-0.6 module paths.
    aliases = {
        'fla.modules.convolution': 'fla.modules.causal_conv1d',
        'fla.modules.l2norm': 'fla.modules.norm.l2norm',
    }
    for legacy_name, current_name in aliases.items():
        if legacy_name in sys.modules:
            continue
        try:
            if find_spec(legacy_name) is None:
                sys.modules.setdefault(legacy_name, import_module(current_name))
        except ImportError:
            # Leave optional FLA dependency handling to MegatronAdaptor.
            continue


try:
    from transformers.utils import is_torch_npu_available

    if is_torch_npu_available():
        try:
            # The adaptor imports MCore's GDN during initialization.
            _register_fla_module_aliases()
            # MegatronAdaptor must patch MCore before mcore-bridge or any TE
            # wrapper caches the original callables.
            import megatron_adaptor  # F401
        except ModuleNotFoundError as exc:
            if exc.name == 'megatron_adaptor':
                raise ImportError('Megatron on Ascend NPU requires MegatronAdaptor. Install the local '
                                  'MegatronAdaptor checkout before importing swift.megatron.') from exc
            raise
    # Preserve Swift's initialization import order before loading model patches.
    from .init import init_megatron_env
    if is_torch_npu_available():
        from swift.model.npu_patch.megatron_gdn import patch_megatron_gdn
        from swift.model.npu_patch.megatron_mhc import patch_megatron_mhc
        from swift.model.npu_patch.megatron_moe import patch_megatron_moe
        from swift.model.npu_patch.megatron_norm import patch_megatron_norm
        from swift.model.npu_patch.megatron_optimizer import patch_megatron_optimizer

        patch_megatron_gdn()
        patch_megatron_optimizer()
        patch_megatron_moe()
        patch_megatron_norm()
        patch_megatron_mhc()
        from swift.utils import get_logger
        get_logger().info('Installed Swift Megatron NPU optimizer, normalization and permutation performance patches.')
    init_megatron_env()
except Exception:
    # allows lint pass.
    raise

if TYPE_CHECKING:
    from .arguments import (MegatronArguments, MegatronExportArguments, MegatronPretrainArguments,
                            MegatronRLHFArguments, MegatronSftArguments)
    from .convert import convert_hf2mcore, convert_mcore2hf
    from .model import get_mcore_model
    from .pipelines import megatron_export_main, megatron_pretrain_main, megatron_rlhf_main, megatron_sft_main
    from .trainers import MegatronDPOTrainer, MegatronTrainer
    from .utils import initialize_megatron, prepare_mcore_model
else:
    from swift.utils.import_utils import _LazyModule

    _import_structure = {
        'pipelines': ['megatron_sft_main', 'megatron_pretrain_main', 'megatron_rlhf_main', 'megatron_export_main'],
        'convert': ['convert_hf2mcore', 'convert_mcore2hf'],
        'utils': ['prepare_mcore_model', 'initialize_megatron'],
        'arguments': [
            'MegatronSftArguments', 'MegatronPretrainArguments', 'MegatronRLHFArguments', 'MegatronExportArguments',
            'MegatronArguments'
        ],
        'model': ['get_mcore_model'],
        'trainers': ['MegatronTrainer', 'MegatronDPOTrainer'],
    }

    sys.modules[__name__] = _LazyModule(
        __name__,
        globals()['__file__'],
        _import_structure,
        module_spec=__spec__,
        extra_objects={},
    )
