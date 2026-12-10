# Copyright (c) ModelScope Contributors. All rights reserved.
# InfoNCE in-batch negatives: per_device_train_batch_size IS the negative count -- do not shrink it to 1.

import math

from swift.dev.builder.optimizer import resolve_max_grad_norm
from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, LoggingConfig, ModelConfig,
                              QuantizeConfig, TemplateConfig, TrainConfig, TunerConfig)
from swift.dev.loss import configure_embedding_loss, configure_embedding_metric
from swift.dev.recipe.batching import grouped_training_batches
from swift.dev.recipe.configs import RecipeConfigs
from swift.dev.recipe.offline import build_offline_objects
from swift.dev.recipe.utils import Checkpointer, StepState, write_ckpt_args_json


def build_configs() -> dict:
    """The run as typed Config objects -- the same knob values as train.sh."""
    return {
        # attn_impl pinned to flash_attention_2: SDPA cuDNN bf16 backward NaNs on longer rows.
        'model_config':
        ModelConfig(
            model='Qwen/Qwen3.5-4B', task_type='embedding', attn_impl='flash_attention_2'),
        'template_config':
        TemplateConfig(max_length=512),
        # stsb positive pairs; batch 8 = 7 in-batch negatives per anchor.
        'dataset_config':
        DatasetConfig(dataset=['stsb:positive#2000']),
        'train_config':
        TrainConfig(
            num_train_epochs=3,
            per_device_train_batch_size=8,
            learning_rate=5e-5,
            warmup_ratio=0.05,
            loss='infonce'),
        # ray mode (the default): training runs on Ray actors, this process is the driver. parallel_spec
        # pins the run to ONE card; left unset, the trainer takes every visible card, one rank per
        # card (train.sh spells the same with CUDA_VISIBLE_DEVICES=0).
        'distributed_config':
        DistributedConfig(parallel_spec='dp1'),
        'checkpoint_config':
        CheckpointConfig(output_dir='output', save_steps=100, save_total_limit=2),
        'logging_config':
        LoggingConfig(logging_steps=1),
        'tuner_config':
        TunerConfig(),
        'quantize_config':
        QuantizeConfig(),
    }


def main() -> None:
    cfg = build_configs()
    model_config, template_config = cfg['model_config'], cfg['template_config']
    dataset_config, train_config = cfg['dataset_config'], cfg['train_config']
    distributed_config, checkpoint_config = cfg['distributed_config'], cfg['checkpoint_config']
    tuner_config, logging_config = cfg['tuner_config'], cfg['logging_config']
    quantize_config = cfg['quantize_config']
    output_dir = checkpoint_config.output_dir

    # InfoNCE over in-batch negatives; configure_embedding_loss also wires the Matryoshka mrl_dims.
    # The pos_sim/neg_sim metric registers via configure_metric AFTER the optimizer.
    def objective(model):
        configure_embedding_loss(model, loss_type=train_config.loss or 'infonce', mrl_dims=train_config.mrl_dims)

    # ASSEMBLY: configs -> objects in the recipe's locked order (twinkle initialize -> model ->
    # tuner -> loss -> optimizer -> dataset/dataloader); validation runs inside.
    cluster = build_offline_objects(
        RecipeConfigs(
            model=model_config,
            template=template_config,
            dataset=dataset_config,
            train=train_config,
            distributed=distributed_config,
            checkpoint=checkpoint_config,
            tuner=tuner_config,
            logging=logging_config,
            quantize=quantize_config,
        ),
        recipe='run_embedding',
        configure_loss=objective,
        output_dir=output_dir,
        configure_metric=configure_embedding_metric)
    model, dataloader = cluster.model, cluster.dataloader
    ga = train_config.gradient_accumulation_steps

    # STEP CADENCE: counters + per-step metric record (loss/grad_norm/lr) + periodic-save tail.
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

    # THE TRAINING LOOP -- one optimizer update per yielded group of ga dataloader batches.
    epochs = math.ceil(train_config.num_train_epochs) if state.max_steps <= 0 else 10**9
    for epoch in range(epochs):
        if state.reached_max() or state.should_stop():
            break
        state.epoch = epoch
        # Reshuffle per epoch: twinkle's EpochSampler derives the order from the epoch number.
        if hasattr(dataloader, 'set_epoch'):
            dataloader.set_epoch(epoch)
        for group, batch_count in grouped_training_batches(dataloader, ga):
            state.begin_step(batch_count)
            # WHOLE-BATCH forward: embedding input_ids are built INSIDE forward, so the group must
            # be submitted as one call (no micro_batch_size).
            model.forward_backward(inputs=group, task=cluster.forward_task, gradient_accumulation_steps=1)
            state.before_optimizer_step()
            # OPTIMIZER STEP: clip gradients to max_grad_norm, then apply the update + LR schedule.
            model.clip_grad_and_step(max_grad_norm=state.max_grad_norm, gradient_accumulation_steps=1)
            state.end_step(save=ckpts.save)
            if state.reached_max() or state.should_stop():
                break

    state.handler.on_train_end()
    # FINAL CHECKPOINT + args.json (model/template/tuner recorded so `swift infer --adapters` can
    # rebuild the run without flags).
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
    print(f'Embedding training finished: {state.global_step} optimizer steps; checkpoint at {ckpt_dir}')


if __name__ == '__main__':
    main()
