# Copyright (c) ModelScope Contributors. All rights reserved.
import math

from swift.dev.builder.optimizer import resolve_max_grad_norm
from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, LoggingConfig, ModelConfig,
                              QuantizeConfig, TemplateConfig, TrainConfig, TunerConfig)
from swift.dev.loss import configure_loss
from swift.dev.recipe.batching import grouped_training_batches
from swift.dev.recipe.configs import RecipeConfigs
from swift.dev.recipe.offline import build_offline_objects
from swift.dev.recipe.utils import Checkpointer, StepState, write_ckpt_args_json


def build_configs() -> dict:
    """The run as typed Config objects -- the same knob values as train.sh."""
    return {
        # The checkpoint to fine-tune; swift resolves the model family/template from this id.
        'model_config':
        ModelConfig(
            attn_impl='flash_attention_2', model='Qwen/Qwen3.5-4B', task_type='causal_lm', torch_dtype='bfloat16'),
        # Encoding contract: max_length caps each encoded row; split_dataset_ratio carves a val split.
        'template_config':
        TemplateConfig(max_length=2048),
        'dataset_config':
        DatasetConfig(dataset=['swift/self-cognition#600'], split_dataset_ratio=0.01),
        # Optimization knobs: lr/schedule/warmup configure the optimizer inside the assembly;
        # per_device_train_batch_size x gradient_accumulation_steps x dp = one optimizer update.
        'train_config':
        TrainConfig(
            num_train_epochs=3,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            learning_rate=1e-4,
            lr_scheduler='cosine',
            warmup_ratio=0.05),
        # mode='ray': training runs on Ray actors, this process is the driver. parallel_spec is the
        # number of training ranks (GPUs) -- REQUIRED in ray mode, never read from the environment.
        'distributed_config':
        DistributedConfig(mode='ray', parallel_spec='dp1'),
        'checkpoint_config':
        CheckpointConfig(output_dir='output', save_steps=100, save_total_limit=2),
        'logging_config':
        LoggingConfig(report_to=['tensorboard'], logging_steps=5),
        # LoRA: train a low-rank adapter instead of all weights. tuner='full' switches to
        # full-parameter SFT; lora_rank/lora_alpha/target_modules shape the adapter.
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
    output_dir = checkpoint_config.output_dir

    # THE OBJECTIVE: attach the loss to the built model; cross_entropy over response tokens is
    # plain SFT. Change loss_type here (see run_sft.sft_loss) to train a different objective.
    def sft_loss(model):
        configure_loss(model, loss_type=train_config.loss or 'cross_entropy')

    # ASSEMBLY: configs -> objects in the recipe's locked order; returns the model/dataloader
    # handle bundle. Validation runs inside -- no separate call.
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
        recipe='run_sft',
        configure_loss=sft_loss,
        output_dir=output_dir)
    model, dataloader = cluster.model, cluster.dataloader
    ga = train_config.gradient_accumulation_steps

    # STEP CADENCE: counters + per-step metric record (console/tensorboard) + periodic-save tail
    # (the recipe's shared StepState).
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

    # THE TRAINING LOOP -- one optimizer update per yielded group of ga dataloader batches
    # (per_device_train_batch_size rows each).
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
            # FORWARD + BACKWARD: the backend splits the group into per-rank micro-batches;
            # accumulation already happened at the dataloader level, hence steps=1 here.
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
    # FINAL CHECKPOINT (synchronous) + args.json: the latter records model/template/tuner so
    # `swift infer --adapters <ckpt>` can rebuild the run without any flags.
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
    print(f'SFT finished: {state.global_step} optimizer steps; checkpoint at {ckpt_dir}')


if __name__ == '__main__':
    main()
