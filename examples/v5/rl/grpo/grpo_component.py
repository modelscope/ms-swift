# Copyright (c) ModelScope Contributors. All rights reserved.
# STATUS: IMPORT-VERIFIED (the configs pass validate_configs under mode='ray' and mode='remote';
# not yet run on GPUs).
# LoRA GRPO at the COMPONENT level: the code twin of grpo.sh with the rollout -> score ->
# advantage -> update loop written out, so each algorithmic step is visible and editable:
#   * the LOSS        -> model.set_loss (a registered twinkle loss name + constructor kwargs);
#   * the ADVANTAGE   -> resources.advantage (a twinkle Advantage estimator instance);
#   * the REWARD      -> RewardConfig(orm=[...]) (rule names, RewardRule subclasses, reward models);
#   * the UPDATE      -> model.forward_backward + model.clip_grad_and_step inside the batch loop;
#   * the PLACEMENT   -> RolloutConfig.sampler_mode + DistributedConfig.mode.
#
# SIMPLIFIED vs the recipe: no DP load balancing, dynamic sampling, trajectory filter, periodic
# logging / save / resume. Those live in swift/dev/recipe/policy/run_policy.py (what grpo.sh runs).
#
# Run (online RL runs on Ray):  CUDA_VISIBLE_DEVICES=0,1 python examples/v5/rl/grpo/grpo_component.py
# Remote server: mode='remote' + server_base_url (+ server_api_key), and sampler_mode='disaggregated'
# (the served sampler owns its own devices). Nothing else in this file changes.

import math

from twinkle.advantage import GRPOAdvantage

from swift.dev.builder import build_prompt_dataloader, resolve_rl_dp_size
from swift.dev.builder.optimizer import resolve_max_grad_norm
from swift.dev.builder.streaming import CONTROL_GROUP
from swift.dev.config import (
    CheckpointConfig,
    DatasetConfig,
    DistributedConfig,
    GenerationConfig,
    LoggingConfig,
    ModelConfig,
    RewardConfig,
    RLConfig,
    RolloutConfig,
    TemplateConfig,
    TrainConfig,
    TunerConfig,
)
from swift.dev.config.process import policy_replay_count
from swift.dev.recipe.configs import RecipeConfigs
from swift.dev.recipe.online import publish_policy, reclaim_training_devices
from swift.dev.recipe.policy.assembly import build_policy_driver, build_policy_objects, policy_group_requests
from swift.dev.recipe.utils import (
    effective_colocate,
    initialize_rl_devices,
    optimizer_batch_slices,
    prompt_rows_from_dataset,
    resolve_generation_batch_size,
    stream_batch_size,
)
from swift.dev.utils.naming import register_loss
from swift.dev.utils.scoring import copy_inputs

OUTPUT_DIR = 'output/grpo-component'


# CUSTOM LOSS (optional): a twinkle Loss reads one row's Trajectory + ModelOutput and returns a
# LossOutput (loss, num_tokens). Subclass a registered loss and register the class by NAME so every
# transport (in-process, Ray worker, remote server) resolves the same class; `set_loss` below selects it.
# from twinkle.loss import GRPOLoss
# @register_loss('my_grpo')
# class MyGRPOLoss(GRPOLoss):
#     ...  # override the aggregation / clipping; constructor kwargs arrive via set_loss

# CUSTOM ADVANTAGE (optional): estimators are plain subclasses; `_per_sequence` is the group
# baseline, so overriding it changes how each sample's advantage is computed.
# class MyAdvantage(GRPOAdvantage):
#     def _per_sequence(self, rewards, num_generations=1, scale='group', **kwargs):
#         ...


def build_configs() -> RecipeConfigs:
    """The run as typed Config objects: the same knob values as grpo.sh."""
    return RecipeConfigs(
        model=ModelConfig(model='Qwen/Qwen3.5-4B', task_type='causal_lm', torch_dtype='bfloat16', attn_impl='flash_attention_2'),
        template=TemplateConfig(
            template='qwen3_5', max_length=3072,
            system='You are a helpful math assistant. Please reason step by step, and put your final answer within \\boxed{}.',
        ),
        dataset=DatasetConfig(dataset=['AI-MO/NuminaMath-TIR#5000']),
        # per_device_train_batch_size x gradient_accumulation_steps x dp = rows per optimizer update.
        # max_steps > 0 is required here: the LR schedule and the loop below both read it.
        train=TrainConfig(
            num_train_epochs=1, per_device_train_batch_size=2, gradient_accumulation_steps=4, learning_rate=1e-4,
            warmup_ratio=0.05, max_steps=20, gradient_checkpointing=True,
        ),
        # THE ONLY SWITCH between execution modes: 'ray' (this machine: trainer and sampler are Ray
        # actors) or 'remote' (a twinkle-server holds both; add server_base_url / server_api_key).
        # Online RL does not run in mode='local'.
        distributed=DistributedConfig(mode='ray', backend='hf', nproc_per_node=2),
        checkpoint=CheckpointConfig(output_dir=OUTPUT_DIR, add_version=False, save_steps=100, save_total_limit=2),
        tuner=TunerConfig(tuner='lora', lora_rank=8, lora_alpha=32, target_modules=['all-linear']),
        logging=LoggingConfig(report_to=['tensorboard'], logging_steps=1),
        # Algorithm knobs: one group = num_generations samples per prompt; beta is the KL weight
        # against the reference model; epsilon is the PPO-style clip range of the GRPO loss.
        rl=RLConfig(
            rl_type='grpo', num_generations=8, advantage_estimator='grpo', epsilon=0.2, beta=0.04,
            max_completion_length=2048,
        ),
        # Reward rules by registered name, a RewardRule subclass, or a reward-model id.
        reward=RewardConfig(orm=['accuracy']),
        # colocate: trainer and sampler share the GPUs and switch by phase; disaggregated: separate
        # GPUs. mode='remote' requires disaggregated (or leaving this unset).
        rollout=RolloutConfig(sampler_mode='colocate', vllm_gpu_memory_utilization=0.5),
        generation=GenerationConfig(temperature=1.0),
    )


def main() -> None:
    configs = build_configs()
    train, rl, rollout = configs.train, configs.rl, configs.rollout
    max_grad_norm = resolve_max_grad_norm(train)

    # DATA: the prompt rows of the dataset (the assistant turn stripped) plus the label columns
    # the reward rules read (here: `solution`).
    prompt_rows, prompts, extras = prompt_rows_from_dataset(configs.dataset, system=configs.template.system)

    # DEVICES: start the runtime, estimate the placement of the trainer, the sampler and the
    # reference model, and build the template. No GPU work happens in this process under 'ray'.
    template, resource_plan, meshes = initialize_rl_devices(
        configs,
        output_dir=OUTPUT_DIR,
        prompt_rows=prompt_rows,
        group_requests=lambda: policy_group_requests(configs),
    )

    # BATCH SHAPE: dp from the placement; one delivery batch = enough rows for whole optimizer updates.
    dp = resolve_rl_dp_size(configs.distributed, configs.template.sequence_parallel_size)
    train_batch_size, ga = train.per_device_train_batch_size * dp, train.gradient_accumulation_steps
    repeats = policy_replay_count(rl)
    generation_batch_size = resolve_generation_batch_size(
        rollout.generation_batch_size,
        num_prompts=len(prompts), num_generations=rl.num_generations, num_iterations=repeats,
        train_batch_size=train_batch_size, gradient_accumulation_steps=ga,
    )
    batch_size = stream_batch_size(
        colocate=effective_colocate(rollout, resource_plan),
        generation_batch_size=generation_batch_size, num_generations=rl.num_generations,
        train_batch_size=train_batch_size, gradient_accumulation_steps=ga,
    )
    steps_per_batch = max(1, batch_size * repeats // (train_batch_size * ga))

    # COMPONENTS: trainer (loss, optimizer, LR schedule attached), sampler, rollout, weight-sync
    # engine, reference model, reward scorers and the advantage estimator -- all from the configs.
    resources = build_policy_objects(
        configs, template, max_steps=train.max_steps, batch_size=batch_size,
        resource_plan=resource_plan, auxiliary_meshes=meshes,
    )
    model, sampler, reference, advantage = resources.model, resources.sampler, resources.reference, resources.advantage
    colocate = resources.colocate

    # CUSTOM LOSS: replace the loss build_policy_objects attached from RLConfig. Pass the
    # registered name plus constructor kwargs; it reaches the worker however the model is placed.
    # model.set_loss('my_grpo', epsilon=rl.epsilon, beta=rl.beta)
    # model.set_loss('GRPOLoss', epsilon=rl.epsilon, beta=rl.beta, loss_type='bnpo')  # a twinkle variant

    # CUSTOM ADVANTAGE: replace the estimator built from advantage_estimator. The estimator runs in
    # the control worker under Ray, hence the remote group.
    # advantage = MyAdvantage(num_generations=rl.num_generations, scale_rewards='group', beta=rl.beta,
    #                          remote_group=CONTROL_GROUP)
    # advantage = GRPOAdvantage(num_generations=rl.num_generations, scale_rewards='none', remote_group=CONTROL_GROUP)

    # STREAM: prompt dataloader -> streaming driver. Each iteration of the driver samples one
    # batch of trajectories with `orm` scoring applied and returns (rows, facts).
    dataloader = build_prompt_dataloader(
        prompts, extras, seed=configs.dataset.data_seed, shuffle=configs.dataset.train_dataloader_shuffle,
        batch_size=generation_batch_size,
    )
    driver = build_policy_driver(
        resources, configs, prompt_dataloader=dataloader, batch_size=batch_size,
        num_train_epochs=math.ceil(train.num_train_epochs), max_steps=math.ceil(train.max_steps / steps_per_batch),
    )

    temperature = float(resources.sampling_params.get('temperature', 1.0))
    micro_batch_size = train.per_device_train_batch_size
    global_step = 0
    publish_policy(resources.engine, rollout, colocate=colocate)  # seed the sampler with the initial weights
    try:
        for rows, facts in driver:
            if colocate:
                # Shared GPUs: hand the memory back from the sampler to the trainer before forward.
                reclaim_training_devices(model, sampler, rollout)
            # REFERENCE logps: the KL term in the loss reads them. With LoRA and no separate
            # ref_model the reference is the trainer itself with the adapter disabled.
            ref_out = None
            if reference is not None:
                ref_out = reference.forward_only(
                    inputs=copy_inputs(rows), output_frame='response', output_fields=('logps',),
                    temperature=temperature, micro_batch_size=micro_batch_size,
                    **({'disable_lora': True} if reference is model else {}),
                )
            # ADVANTAGE: scores -> per-sample advantages, written onto copies of the rows.
            targets, summary = advantage(rows, ref_out=ref_out, scores=facts['scores'], global_step=global_step)
            # UPDATE: whole optimizer-update windows of train_batch_size x ga rows.
            for lo, hi in optimizer_batch_slices(len(targets), train_batch_size, ga):
                model.forward_backward(
                    inputs=copy_inputs(targets[lo:hi]), gradient_accumulation_steps=ga,
                    micro_batch_size=micro_batch_size, temperature=temperature,
                )
                model.clip_grad_and_step(max_grad_norm=max_grad_norm, gradient_accumulation_steps=ga)
                global_step += 1
                if train.max_steps > 0 and global_step >= train.max_steps:
                    break
            # SYNC: push the updated weights into the sampler before the next rollout.
            publish_policy(resources.engine, rollout, colocate=colocate)
            print(f'step {global_step}: {summary}')
            if train.max_steps > 0 and global_step >= train.max_steps:
                break
        ckpt_dir = model.save('checkpoint-final', output_dir=OUTPUT_DIR)
    finally:
        driver.close()
    print(f'GRPO finished: {global_step} optimizer steps; checkpoint at {ckpt_dir}')


if __name__ == '__main__':
    main()
