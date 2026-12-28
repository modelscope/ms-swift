# Copyright (c) ModelScope Contributors. All rights reserved.
import os

from swift.arguments import ExportArguments
from swift.model import save_checkpoint
from swift.model.decision_head import get_scoring_head
from swift.tuners import Swift
from swift.utils import HfConfigFactory, get_logger
from ..utils import prepare_model_template

logger = get_logger()


def check_tie_word_embeddings(model):
    config = model.config
    try:
        from peft.utils import ModulesToSaveWrapper
        if not HfConfigFactory.get_config_attr(config, 'tie_word_embeddings'):
            return
        for module in [model.get_input_embeddings(), model.get_output_embeddings()]:
            if not isinstance(module, ModulesToSaveWrapper):
                return
        HfConfigFactory.set_config_attr(config, 'tie_word_embeddings', False)
    except Exception:
        pass


def backfill_ignored_base_weights(model, output_dir: str) -> None:
    """Carry over base weights the model class refuses to own, so the export is not lossy.

    A class may declare ``_keys_to_ignore_on_load_unexpected`` (Qwen3_5ForConditionalGeneration
    ignores ``^mtp.*``): those tensors are never instantiated, so saving the materialized model
    silently drops them even though the saved config still describes them. Only keys matching the
    class's own patterns AND absent from the output are copied, so owned weights are never touched.
    """
    import json
    import re
    from safetensors import safe_open
    from safetensors.torch import save_file

    patterns = getattr(model, '_keys_to_ignore_on_load_unexpected', None) or []
    base_dir = getattr(model, 'model_dir', None)
    if not patterns or not base_dir:
        return
    index_name = 'model.safetensors.index.json'
    base_index_path = os.path.join(base_dir, index_name)
    out_index_path = os.path.join(output_dir, index_name)
    if not os.path.exists(base_index_path) or not os.path.exists(out_index_path):
        return
    with open(base_index_path, encoding='utf-8') as handle:
        base_map = json.load(handle)['weight_map']
    with open(out_index_path, encoding='utf-8') as handle:
        out_index = json.load(handle)
    compiled = [re.compile(pattern) for pattern in patterns]
    missing = [
        key for key in base_map
        if key not in out_index['weight_map'] and any(pattern.search(key) for pattern in compiled)
    ]
    if not missing:
        return
    shard_name = 'ignored_base_weights.safetensors'
    tensors = {}
    for key in sorted(missing):
        with safe_open(os.path.join(base_dir, base_map[key]), framework='pt') as handle:
            tensors[key] = handle.get_tensor(key)
    save_file(tensors, os.path.join(output_dir, shard_name), metadata={'format': 'pt'})
    for key in tensors:
        out_index['weight_map'][key] = shard_name
    metadata = out_index.get('metadata')
    if isinstance(metadata, dict) and 'total_size' in metadata:
        metadata['total_size'] += sum(t.numel() * t.element_size() for t in tensors.values())
    with open(out_index_path, 'w', encoding='utf-8') as handle:
        json.dump(out_index, handle, indent=2)
    logger.info(f'Carried over {len(tensors)} base weights the model class ignores on load '
                f'(e.g. {sorted(tensors)[:3]}); the merged export would otherwise drop them.')


def merge_lora(args: ExportArguments, device_map=None, replace_if_exists=False) -> None:
    if replace_if_exists:
        logger.info(f'replace_if_exists: {replace_if_exists}')
    output_dir = getattr(args, 'output_dir', None) or f'{args.adapters[0]}-merged'
    if os.path.exists(output_dir) and not replace_if_exists:
        logger.info(f'The weight directory for the merged LoRA already exists in {output_dir}, '
                    'skipping the saving process.')
    else:
        # If the model is quantized, perform the merge on the original (unquantized) model.
        # https://github.com/huggingface/peft/issues/2321
        origin_quant_method = args.quant_method
        origin_device_map = args.device_map
        args.quant_method = None
        args.device_map = device_map or args.device_map
        try:
            logger.info(f'merge_device_map: {device_map}')
            model, template = prepare_model_template(args)
            logger.info('Merge LoRA...')
            check_tie_word_embeddings(model)
            Swift.merge_and_unload(model)
            model = model.model
            logger.info('Saving merged weights...')
            head = get_scoring_head(model) if getattr(args, 'task_type', None) == 'decision' else None
            state_dict = None
            if head is not None:
                # Backbone loaders do not know scoring_head. Save its trained weights separately,
                # using the shared head checkpoint format for all decision model families.
                state_dict = {k: v for k, v in model.state_dict().items() if not k.startswith('scoring_head.')}

            save_checkpoint(
                model,
                template.processor,
                output_dir,
                safe_serialization=args.safe_serialization,
                model_dirs=args.adapters,
                max_shard_size=args.max_shard_size,
                additional_saved_files=model.model_meta.additional_saved_files,
                state_dict=state_dict)
            backfill_ignored_base_weights(model, output_dir)
            if head is not None:
                head.save_pretrained(output_dir)
                # vLLM scans all top-level *.safetensors, including non-backbone files.
                head_dir = os.path.join(output_dir, head.HEAD_EXPORT_SUBDIR)
                os.makedirs(head_dir, exist_ok=True)
                os.replace(
                    os.path.join(output_dir, head.HEAD_WEIGHTS_NAME), os.path.join(head_dir, head.HEAD_WEIGHTS_NAME))
                head.save_native_config(model.model_dir, output_dir)
                logger.info(f'decision: saved scoring_head weights and meta to {output_dir}.')
            logger.info(f'Successfully merged LoRA and saved in `{output_dir}`.')
        finally:
            args.quant_method = origin_quant_method
            args.device_map = origin_device_map

    args.model = output_dir
    args.model_dir = output_dir
    args.adapters = []
