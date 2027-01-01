# Copyright (c) ModelScope Contributors. All rights reserved.
from peft import PeftModel
from transformers.integrations import is_deepspeed_zero3_enabled

from swift.model.models._qwen4_ple import attach_host_tables, maybe_offload, parse_cpu_offload
from swift.utils import get_logger

logger = get_logger()


def prepare_qwen4_ple_model(args, model):
    if args.model_type not in {'qwen4_exp', 'qwen4_moe'}:
        return model
    base_model = model.model if isinstance(model, PeftModel) else model
    if is_deepspeed_zero3_enabled():
        # B-001: zero.Init was deferred during load (Qwen4ExpLoader.get_model), so the PLE n-gram table
        # is materialized 2-D rather than flattened to 1-D. Materialize any deferred meta table straight
        # from the checkpoint, then offload to host before prepare_model partitions. Mirrors the v5
        # prepare_model_for_training path; the host table is invisible to the partitioner.
        if parse_cpu_offload():
            attach_host_tables(base_model, args.model_dir)
    elif args.tuner_type == 'full' and parse_cpu_offload():
        logger.warning('The PLE n-gram table is offloaded to host memory and frozen. '
                       'Set NGRAM_EMBEDDING_CPU_OFFLOAD=0 to train it on the accelerator.')
    maybe_offload(base_model)
    return model
