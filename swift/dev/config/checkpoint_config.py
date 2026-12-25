# Copyright (c) ModelScope Contributors. All rights reserved.
from dataclasses import dataclass
from typing import Any, Dict, Literal, Optional

from .base import Config


@dataclass
class CheckpointConfig(Config):
    """Model saving, resumption, and checkpoint management settings."""

    # === Save Strategy ===
    output_dir: str = 'output'
    save_strategy: Literal['steps', 'epoch', 'no', 'best'] = 'steps'
    # Integer interval, or a ratio in (0, 1) resolved against total optimizer steps in plan_steps.
    save_steps: float = 500.0
    save_total_limit: Optional[int] = None
    safe_serialization: bool = True
    max_shard_size: str = '5GB'
    save_only_model: bool = False

    # === Resume ===
    resume_from_checkpoint: Optional[str] = None
    resume_only_model: bool = False
    ignore_data_skip: bool = False

    # === Hub ===
    # The single home for hub credentials and target repo, so training and export push the same way.
    push_to_hub: bool = False
    hub_model_id: Optional[str] = None
    hub_private_repo: bool = False
    # Only 'end' changes behaviour (upload once at the end); 'every_save'/'checkpoint'/
    # 'all_checkpoints' are legacy spellings of the default per-save cadence.
    hub_strategy: Literal['end', 'every_save', 'checkpoint', 'all_checkpoints'] = 'every_save'
    hub_revision: Optional[str] = None
    # Off by default so uploading does not stall training; on to notice a dropped push.
    hub_always_push: bool = False

    # === Save/load selectivity ===
    # no_save_optim folds into save_optimizer on both backends; the rng/load trio is megatron-only.
    no_save_optim: bool = False
    no_save_rng: bool = False
    no_load_optim: bool = False
    no_load_rng: bool = False

    # === Save mechanics ===
    # Background write after a frozen CPU staging snapshot; completion markers land post-write.
    # Incompatible with save_total_limit.
    async_save: bool = False

    # === Object storage (oss:// / s3:// model, output_dir, resume_from_checkpoint, dataset) ===
    # S3 bucket region; overrides FSSPEC_S3 / AWS_DEFAULT_REGION. Needed for buckets outside us-east-1
    # when the environment does not configure one.
    storage_region: Optional[str] = None
    # Extra fsspec filesystem options as JSON, e.g. '{"client_kwargs": {"endpoint_url": "http://minio:9000"}}'
    # (S3-compatible stores). client_kwargs merge with FSSPEC_S3; storage_region wins.
    storage_options: Optional[Dict[str, Any]] = None
    # Remote output_dir only: 'sync' uploads inside the save (training waits); 'background' writes the
    # checkpoint locally, returns to training, and uploads in the background (sealed at the next save);
    # 'memory' is 'background' staged in RAM (tmpfs, TWINKLE_MEMORY_STAGING_DIR) so nothing touches disk
    # (a synchronous upload always stages on disk).
    upload_mode: Literal['sync', 'background', 'memory'] = 'sync'
    # The runtime always emits HF-format safetensors on both backends; False is rejected.
    save_safetensors: bool = True

    # === Misc ===
    add_version: bool = True
    # Restore model/template/quantization metadata from a checkpoint args.json (training default
    # off; inference and artifact CLIs enable it unless explicitly set).
    load_args: bool = False
    load_data_args: bool = False  # with load_args, also restore DatasetConfig fields
    # Import the `external_plugins` a checkpoint's args.json declares. Off by default: importing a
    # hub checkpoint's plugin file is arbitrary code execution. Also enabled by SWIFT_TRUST_REMOTE_PLUGINS=1.
    trust_remote_plugins: bool = False


# === Checkpoint args.json contract ===
# Keys shared with the writer (recipe/utils.py::write_ckpt_args_json); applied regardless of the
# reader's current value. Entry: field name, or (json_key, field_name) for a historical spelling.
CHECKPOINT_FORCE_LOAD_FIELDS = {
    'model_config': ('task_type', ),
    'quantize_config': ('bnb_4bit_quant_type', 'bnb_4bit_use_double_quant'),
    # freeze_* also steer a full-parameter run's tower freeze; restoring them keeps a resumed run
    # frozen the way the checkpoint was trained.
    'tuner_config': (('tuner_type', 'tuner'), 'freeze_llm', 'freeze_vit', 'freeze_aligner'),
    'rl_config': (
        'rl_type',
        'teacher_model',
        'teacher_adapters',
        'teacher_model_type',
        'teacher_model_revision',
        'teacher_backend',
        'teacher_deepspeed',
        'offload_teacher_model',
        'teacher_model_parallel_spec',
        'teacher_sampler_parallel_spec',
        'teacher_tags',
        'teacher_tag_key',
        'gkd_logits_topk',
        'lmbda',
        'sft_alpha',
        '_teacher_dynamic_self',
        '_teacher_use_disable_adapter',
    ),
}
# DatasetConfig fields restored only under --load_data_args (the reader writes them onto its
# DatasetConfig directly).
CHECKPOINT_DATA_FIELDS = ('dataset', 'val_dataset', 'cached_dataset', 'cached_val_dataset', 'split_dataset_ratio',
                          'data_seed', 'dataset_num_proc', 'load_from_cache_file', 'dataset_shuffle',
                          'val_dataset_shuffle', 'streaming', 'interleave_prob', 'stopping_strategy',
                          'shuffle_buffer_size', 'download_mode', 'columns', 'strict', 'remove_unused_columns',
                          'disable_auto_column_mapping', 'model_name', 'model_author', 'custom_dataset_info')
# Keys applied only when the reader's own value is None/empty, indexed by _config_mapping's
# '<prefix>_config' names.
CHECKPOINT_LOAD_FIELDS = {
    'model_config': ('model', 'model_type', 'model_revision', 'torch_dtype', 'attn_impl', 'experts_impl',
                     'new_special_tokens', 'num_labels', 'problem_type', 'rope_scaling', 'max_model_len'),
    'plugin_config': (
        # `external_plugins` is deliberately absent: restoring it would execute attacker-chosen code.
        # See CheckpointConfig.trust_remote_plugins and cli/parser.py::_restore_checkpoint_args.
    ),
    'quantize_config': ('quant_method', 'quant_bits', 'hqq_axis', 'bnb_4bit_compute_dtype', 'bnb_4bit_quant_storage'),
    'template_config': ('template', 'system', 'truncation_strategy', 'use_chat_template', 'response_prefix'),
    'generation_config': ('temperature', ),
}
