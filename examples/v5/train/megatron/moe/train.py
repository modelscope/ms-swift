# Copyright (c) ModelScope Contributors. All rights reserved.
import math

from swift.dev.builder.optimizer import resolve_max_grad_norm
from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, LoggingConfig, MegatronConfig,
                              ModelConfig, MoEConfig, QuantizeConfig, TemplateConfig, TrainConfig, TunerConfig)
from swift.dev.loss import configure_loss
from swift.dev.recipe.batching import grouped_training_batches
from swift.dev.recipe.configs import RecipeConfigs
from swift.dev.recipe.offline import build_offline_objects
from swift.dev.recipe.utils import Checkpointer, StepState, write_ckpt_args_json


def build_configs() -> dict:
    """The run as typed Config objects -- the same knob values as train.sh."""
    return {
        # attention_backend flash -> attn_impl='flash' (the megatron attention selector).
        'model_config':
        ModelConfig(model='Qwen/Qwen3-30B-A3B', torch_dtype='bfloat16', attn_impl='flash'),
        'template_config':
        TemplateConfig(max_length=2048),
        'dataset_config':
        DatasetConfig(dataset=['swift/self-cognition#600']),
        'train_config':
        TrainConfig(
            num_train_epochs=3,
            per_device_train_batch_size=1,
            global_batch_size=8,
            learning_rate=1e-4,
            min_lr=1e-5,
            warmup_ratio=0.05),
        # THE MoE PARALLEL PLAN: EP=4 across 4 ranks + full recompute (dp4ep4: 4 ranks, 4-way expert
        # parallel, each rank holding one expert shard).
        'distributed_config':
        DistributedConfig(
            mode='ray',
            parallel_spec='dp4ep4',
            backend='megatron',
            recompute_granularity='full',
            recompute_method='uniform',
            recompute_num_layers=1),
        # THE MoE ROUTING KNOBS: dispatcher / grouped GEMM / permute fusion / aux-loss weight.
        'moe_config':
        MoEConfig(
            moe_token_dispatcher_type='alltoall',
            moe_grouped_gemm=True,
            moe_permute_fusion=True,
            moe_aux_loss_coeff=1e-3),
        'megatron_config':
        MegatronConfig(cross_entropy_loss_fusion=True),
        'checkpoint_config':
        CheckpointConfig(output_dir='output', save_steps=100, save_safetensors=True, resume_only_model=True),
        'logging_config':
        LoggingConfig(report_to=['tensorboard'], logging_steps=5),
        'tuner_config':
        TunerConfig(tuner='lora', lora_rank=8, lora_alpha=32, target_modules=['all-linear']),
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
    megatron_config, moe_config = cfg['megatron_config'], cfg['moe_config']
    output_dir = checkpoint_config.output_dir

    # THE OBJECTIVE: cross-entropy over the response tokens (plain SFT). Swap loss_type here to
    # train a different objective on the same loop (see run_sft.sft_loss for the full knob set).
    def objective(model):
        configure_loss(model, loss_type=train_config.loss or 'cross_entropy')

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
            megatron=megatron_config,
            moe=moe_config,
        ),
        recipe='run_sft',
        configure_loss=objective,
        output_dir=output_dir)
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
            # FORWARD + BACKWARD: the whole group is one call; the backend splits it into per-rank
            # micro-batches of per_device_train_batch_size and accumulates gradients across them.
            model.forward_backward(
                inputs=group,
                task=cluster.forward_task,
                gradient_accumulation_steps=1,
                micro_batch_size=train_config.per_device_train_batch_size)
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
    print(f'Megatron MoE SFT finished: {state.global_step} optimizer steps; checkpoint at {ckpt_dir}')


if __name__ == '__main__':
    main()
