# Copyright (c) ModelScope Contributors. All rights reserved.
from peft import PeftModel
from transformers.integrations import is_deepspeed_zero3_enabled

from swift.model.models._qwen4_ple import maybe_offload, parse_cpu_offload
from swift.utils import get_logger

logger = get_logger()


def prepare_qwen4_ple_model(args, model):
    if args.model_type not in {'qwen4_exp', 'qwen4_moe'}:
        return model
    if is_deepspeed_zero3_enabled():
        logger.warning('The PLE n-gram table cannot be offloaded under DeepSpeed: `zero.Init()` flattens it '
                       'before it can be moved to host memory. Use `--fsdp fsdp2` to train this model with '
                       'the table offloaded.')
    elif args.tuner_type == 'full' and parse_cpu_offload():
        logger.warning('The PLE n-gram table is offloaded to host memory and frozen. '
                       'Set NGRAM_EMBEDDING_CPU_OFFLOAD=0 to train it on the accelerator.')
    base_model = model.model if isinstance(model, PeftModel) else model
    maybe_offload(base_model)
    return model
