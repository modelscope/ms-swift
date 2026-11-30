# Copyright (c) ModelScope Contributors. All rights reserved.
# STATUS: SMOKE-VERIFIED (bounded shrink: self-cognition#32, 1 epoch -> 4 optimizer steps,
# checkpoint saved; clean local Ray cluster).
# v5 LoRA SFT at the COMPONENT level -- the code twin of train.sh, with the training process exposed.
#
# train.sh spells the run as CLI flags and `swift sft` hides the loop inside run_sft/run_supervised.
# This file builds the SAME objects from typed Configs and writes the training loop HERE, so every
# algorithmic step is visible and editable:
#   * the OBJECTIVE      -> the sft_loss closure below (swap configure_loss arguments to change it);
#   * the UPDATE         -> model.forward_backward + model.clip_grad_and_step inside the batch loop;
#   * the DATA CADENCE   -> grouped_training_batches (gradient accumulation grouping);
#   * the CHECKPOINT     -> the save closure + save_final_checkpoint at the end.
#
# RAY MODE: DistributedConfig(mode='ray') places the model on a Ray worker; this driver process
# orchestrates and holds no GPU. nproc_per_node=1 mirrors train.sh's single card -- raise it (and
# CUDA_VISIBLE_DEVICES) for data parallelism; per_device_train_batch_size stays a PER-RANK value.
#
# SIMPLIFIED vs the recipe: no resume / periodic eval / best-model tracking / generative eval /
# perf profiling / manual-GC tuning. Those are engineering scaffolding, not the algorithm; the full
# versions live in swift/dev/recipe/supervised.py::run_supervised (what train.sh runs).
#
# Run: CUDA_VISIBLE_DEVICES=<free card> /usr/local/bin/python examples/v5/train/lora/train.py
# Convergence signal: the console/tensorboard loss falling (self-cognition is new knowledge for the
# model, so the descent is clearly visible -- see train.sh's dataset note).

import math

from swift.dev.builder.optimizer import resolve_max_grad_norm
from swift.dev.config import (
    CheckpointConfig,
    DatasetConfig,
    DistributedConfig,
    LoggingConfig,
    ModelConfig,
    QuantizeConfig,
    TemplateConfig,
    TrainConfig,
    TunerConfig,
)
from swift.dev.loss import configure_loss
from swift.dev.recipe.configs import RecipeConfigs
from swift.dev.recipe.offline import build_offline_objects
from swift.dev.recipe.utils import (
    StepState,
    build_save_knobs,
    grouped_training_batches,
    save_final_checkpoint,
    save_training_step,
    snapshot_initial_adapter,
    write_ckpt_args_json,
)
# MEASURED: peak VRAM ~3 GiB/card (Qwen3.5-0.8B, 4-step smoke, 1 card(s), 2026-11-24)


def build_configs() -> dict:
    """The run as typed Config objects -- the same knob values as train.sh."""
    return {
        # The checkpoint to fine-tune; swift resolves the model family/template from this id.
        'model_config': ModelConfig(attn_impl='flash_attention_2', model='Qwen/Qwen3.5-4B', task_type='causal_lm',
                                    torch_dtype='bfloat16'),
        # Encoding contract: max_length caps each encoded row; split_dataset_ratio carves a val split.
        'template_config': TemplateConfig(max_length=2048),
        'dataset_config': DatasetConfig(dataset=['swift/self-cognition#600'], split_dataset_ratio=0.01),
        # Optimization knobs: lr/schedule/warmup configure the optimizer inside the assembly;
        # per_device_train_batch_size x gradient_accumulation_steps x dp = one optimizer update.
        'train_config': TrainConfig(
            num_train_epochs=3, per_device_train_batch_size=1, gradient_accumulation_steps=8,
            learning_rate=1e-4, lr_scheduler='cosine', warmup_ratio=0.05),
        # mode='ray': training runs on Ray actors, this process is the driver. nproc_per_node is the
        # number of training ranks (GPUs) -- REQUIRED in ray mode, never read from the environment.
        'distributed_config': DistributedConfig(mode='ray', nproc_per_node=1),
        'checkpoint_config': CheckpointConfig(output_dir='output', save_steps=100, save_total_limit=2),
        'logging_config': LoggingConfig(report_to=['tensorboard'], logging_steps=5),
        # LoRA: train a low-rank adapter instead of all weights. tuner='full' switches to
        # full-parameter SFT; lora_rank/lora_alpha/target_modules shape the adapter.
        'tuner_config': TunerConfig(tuner='lora', lora_rank=8, lora_alpha=32, target_modules=['all-linear']),
        'quantize_config': QuantizeConfig(),
    }


def main() -> None:
    cfg = build_configs()
    model_config, template_config = cfg['model_config'], cfg['template_config']
    dataset_config, train_config = cfg['dataset_config'], cfg['train_config']
    distributed_config, checkpoint_config = cfg['distributed_config'], cfg['checkpoint_config']
    tuner_config, logging_config = cfg['tuner_config'], cfg['logging_config']
    quantize_config = cfg['quantize_config']
    output_dir = checkpoint_config.output_dir

    # THE OBJECTIVE (the one thing the recipe truly owns): attach the loss to the built model.
    # configure_loss wires a twinkle Loss instance onto the model's forward; cross_entropy over the
    # response tokens is plain SFT. Change loss_type here (or pass label_smoothing etc. -- see
    # run_sft.sft_loss) to train a different objective on the same loop.
    def sft_loss(model):
        configure_loss(model, loss_type=train_config.loss or 'cross_entropy')

    # ASSEMBLY: configs -> objects, in the recipe's locked order (twinkle initialize -> model ->
    # tuner -> loss -> optimizer -> dataset/dataloader). Returns the handle bundle the loop drives:
    # model (a Ray proxy under mode='ray'), dataloader, template, processor, and the optimizer-step
    # budget the LR scheduler was configured against. Validation runs inside -- no separate call.
    cluster = build_offline_objects(
        RecipeConfigs(
            model=model_config, template=template_config, dataset=dataset_config,
            train=train_config, distributed=distributed_config, checkpoint=checkpoint_config,
            tuner=tuner_config, logging=logging_config, quantize=quantize_config,
        ),
        recipe='run_sft', configure_loss=sft_loss, output_dir=output_dir),
    model, dataloader = cluster.model, cluster.dataloader
    ga = train_config.gradient_accumulation_steps

    # STEP CADENCE component: counters, the per-step metric record (model.calculate_metric ->
    # console + tensorboard), and the periodic-save tail. This is the recipe's shared StepState --
    # reused, not reimplemented; the LOOP below is what this example exposes.
    state = StepState(
        model, train_config, gradient_accumulation_steps=ga, max_steps=cluster.total_opt_steps,
        max_grad_norm=resolve_max_grad_norm(train_config), logging_config=logging_config,
        output_dir=output_dir, save_steps=checkpoint_config.save_steps)

    # CHECKPOINT knobs + closure: save_training_step writes the twinkle-native checkpoint (adapter
    # weights for LoRA), the converted portable adapter, and the data position for a later resume.
    save_knobs = build_save_knobs(checkpoint_config, dataset_config, distributed_config, tuner_config,
                                  output_dir=output_dir)

    def save(name: str, is_final: bool = False) -> str:
        state.publish_state()
        # Under ray the dataloader is a proxy: its position is only readable via the remote call.
        get_state = getattr(dataloader, 'get_state', None)
        dataloader_state = get_state() if get_state is not None else {}
        return save_training_step(
            model, state.handler, name, save_knobs,
            consumed_train_samples=int(dataloader_state.get('consumed_train_samples', 0)),
            component_states={'dataloader': dataloader_state}, is_final=is_final)

    # A base-modifying LoRA init (pissa...) needs its initial snapshot before the first step.
    snapshot_initial_adapter(model, save_knobs.initial_adapter_dir)
    state.publish_state()
    state.handler.on_train_begin()

    # THE TRAINING LOOP -- one optimizer update per yielded group:
    # dataloader batches (per_device rows each) are concatenated ga-at-a-time, so one group is
    # exactly gradient_accumulation_steps dataloader batches = one full update's worth of data.
    epochs = math.ceil(train_config.num_train_epochs) if state.max_steps <= 0 else 10**9
    for epoch in range(epochs):
        if state.reached_max() or state.should_stop():
            break
        state.epoch = epoch
        # Reshuffle per epoch: twinkle's EpochSampler derives the order from the epoch number.
        if hasattr(dataloader, 'set_epoch'):
            dataloader.set_epoch(epoch)
        for group, batch_count in grouped_training_batches(dataloader, ga):
            state.micro_step += batch_count
            state.publish_state()
            state.handler.on_step_begin()
            # FORWARD + BACKWARD: the whole group is submitted as one call; the backend splits it
            # into per-rank micro-batches of per_device_train_batch_size internally and accumulates
            # gradients across them (gradient_accumulation_steps=1: accumulation already happened
            # at the dataloader level above). 'task' selects the forward head (causal_lm here).
            model.forward_backward(
                inputs=group, task=cluster.forward_task, gradient_accumulation_steps=1,
                micro_batch_size=train_config.per_device_train_batch_size)
            state.handler.on_pre_optimizer_step()
            # OPTIMIZER STEP: clip gradients to max_grad_norm, then apply the update + LR schedule.
            model.clip_grad_and_step(max_grad_norm=state.max_grad_norm, gradient_accumulation_steps=1)
            state.handler.on_optimizer_step()
            # Record one step: reads model.calculate_metric (loss/grad_norm/lr), logs it, counts up.
            state.record()
            # Step tail: periodic save at save_steps boundaries + on_step_end callbacks.
            state.step_tail(save=save)
            if state.reached_max() or state.should_stop():
                break

    state.handler.on_train_end()
    # FINAL CHECKPOINT (synchronous) + args.json: the latter records model/template/tuner so
    # `swift infer --adapters <ckpt>` can rebuild the run without any flags.
    ckpt_dir = save_final_checkpoint(model, save, enabled=True)
    write_ckpt_args_json(ckpt_dir, cluster.processor, model_config, template_config, tuner_config,
                         quantize_config, dataset_config=dataset_config, task_type=cluster.task_type)
    state.finish_metrics(status='loop_completed')
    state.tracker.close()
    print(f'SFT finished: {state.global_step} optimizer steps; checkpoint at {ckpt_dir}')


if __name__ == '__main__':
    main()
