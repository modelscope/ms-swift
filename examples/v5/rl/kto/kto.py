# Copyright (c) ModelScope Contributors. All rights reserved.

import math

from swift.dev.builder.optimizer import resolve_max_grad_norm
from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, LoggingConfig, ModelConfig,
                              QuantizeConfig, RewardConfig, RLConfig, TemplateConfig, TrainConfig, TunerConfig)
from swift.dev.recipe.batching import grouped_training_batches
from swift.dev.recipe.configs import RecipeConfigs
from swift.dev.recipe.rlhf.assembly import build_preference_objects
from swift.dev.recipe.rlhf.encoder import PreferenceBatchEncoder
from swift.dev.recipe.utils import Checkpointer, StepState, write_ckpt_args_json


def build_configs() -> dict:
    """The run as typed Config objects -- the same knob values as kto.sh."""
    return {
        # attn_impl pinned to flash_attention_2: the default SDPA path lands on a cuDNN attention
        # kernel whose bf16 backward returns NaN on longer rows (measured on this box).
        'model_config':
        ModelConfig(model='Qwen/Qwen3.5-4B', torch_dtype='bfloat16', attn_impl='flash_attention_2'),
        'template_config':
        TemplateConfig(max_length=2048),
        # UNPAIRED feedback: each row carries one response + a binary desirable/undesirable label.
        'dataset_config':
        DatasetConfig(dataset=['AI-ModelScope/ultrafeedback-binarized-preferences-cleaned-kto#10000']),
        'train_config':
        TrainConfig(
            num_train_epochs=1,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            learning_rate=1e-4,
            warmup_ratio=0.05,
            gradient_checkpointing=True),
        'distributed_config':
        DistributedConfig(mode='ray', parallel_spec='dp2'),
        'checkpoint_config':
        CheckpointConfig(output_dir='output', save_steps=100, save_total_limit=2),
        'logging_config':
        LoggingConfig(report_to=['tensorboard'], logging_steps=5),
        'tuner_config':
        TunerConfig(tuner='lora', lora_rank=8, lora_alpha=32, target_modules=['all-linear']),
        # THE ALGORITHM KNOBS: beta = KL strength; desirable/undesirable_weight scale the two
        # feedback sides (raise desirable_weight when positive rows are scarce).
        'rl_config':
        RLConfig(rl_type='kto', beta=0.1, desirable_weight=1.0, undesirable_weight=1.0),
        'quantize_config':
        QuantizeConfig(),
    }


def main() -> None:
    cfg = build_configs()
    model_config, template_config = cfg['model_config'], cfg['template_config']
    dataset_config, train_config = cfg['dataset_config'], cfg['train_config']
    distributed_config, checkpoint_config = cfg['distributed_config'], cfg['checkpoint_config']
    tuner_config, logging_config = cfg['tuner_config'], cfg['logging_config']
    rl_config, quantize_config = cfg['rl_config'], cfg['quantize_config']
    output_dir = checkpoint_config.output_dir

    # ASSEMBLY: SFT cluster + the KTO loss and cluster.reference (with LoRA: the policy with the
    # adapter disabled), against which the z_KL point is measured.
    cluster, reference = build_preference_objects(
        RecipeConfigs(
            model=model_config,
            template=template_config,
            dataset=dataset_config,
            train=train_config,
            distributed=distributed_config,
            checkpoint=checkpoint_config,
            rl=rl_config,
            reward=RewardConfig(),
            tuner=tuner_config,
            logging=logging_config,
            quantize=quantize_config,
            megatron=None,
            moe=None,
        ),
        recipe='run_dpo',
        output_dir=output_dir)
    model, dataloader = cluster.model, cluster.dataloader
    ga = train_config.gradient_accumulation_steps

    # KTO ENCODER: rotates unpaired rows into completion features + a mismatched KL batch, forwards
    # the reference for ref_logps and a detached z_KL; calculate_KL=False anchors z_KL at 0.
    encoder = PreferenceBatchEncoder(
        model,
        cluster.template,
        rl_type=rl_config.rl_type,
        reference=reference,
        calculate_kl=bool(rl_config.calculate_KL is not False),
        data_parallel_size=(model.device_mesh.data_world_size if distributed_config.mode == 'ray' else 1))

    # STEP CADENCE + CHECKPOINT components: identical to the SFT example (see train/lora/train.py
    # for the per-line commentary); the preference loop differs only in the encoder seam above.
    state = StepState(
        model,
        train_config,
        gradient_accumulation_steps=ga,
        max_steps=cluster.total_opt_steps,
        max_grad_norm=resolve_max_grad_norm(train_config),
        logging_config=logging_config,
        output_dir=output_dir,
        save_steps=checkpoint_config.save_steps)
    ckpts = Checkpointer(
        model,
        state,
        checkpoint_config,
        dataset_config,
        distributed_config,
        tuner_config,
        output_dir=output_dir,
        dataloader=dataloader)
    ckpts.snapshot_initial_adapter()
    state.publish_state()
    state.handler.on_train_begin()

    # THE TRAINING LOOP: ga dataloader batches per optimizer update; each group's record count must
    # divide the DP size (the encoder enforces this and doubles the micro-batch count).
    epochs = math.ceil(train_config.num_train_epochs) if state.max_steps <= 0 else 10**9
    for epoch in range(epochs):
        if state.reached_max() or state.should_stop():
            break
        state.epoch = epoch
        if hasattr(dataloader, 'set_epoch'):
            dataloader.set_epoch(epoch)
        for group, batch_count in grouped_training_batches(dataloader, ga):
            state.begin_step(batch_count)
            # FORWARD + BACKWARD under the KTO loss: per-row logistic surplus/deficit against the
            # z_KL reference point, weighted by the desirable/undesirable side.
            model.forward_backward(**encoder(group, micro_batch_size=train_config.per_device_train_batch_size))
            state.before_optimizer_step()
            # OPTIMIZER STEP: gradient clip + parameter update + LR schedule advance.
            model.clip_grad_and_step(max_grad_norm=state.max_grad_norm, gradient_accumulation_steps=1)
            state.end_step(save=ckpts.save)
            if state.reached_max() or state.should_stop():
                break

    state.handler.on_train_end()
    ckpt_dir = ckpts.final()
    write_ckpt_args_json(
        ckpt_dir,
        cluster.processor,
        model_config,
        template_config,
        tuner_config,
        quantize_config,
        dataset_config=dataset_config,
        task_type=cluster.task_type)
    state.finish_metrics(status='loop_completed')
    state.tracker.close()
    print(f'KTO finished: {state.global_step} optimizer steps; checkpoint at {ckpt_dir}')


if __name__ == '__main__':
    main()
