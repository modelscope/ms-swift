# Copyright (c) ModelScope Contributors. All rights reserved.
# RFT (Rejection-sampling Fine-Tuning) with the whole process written out. Each round
# (rft_iterations): publish the policy -> generate rft_num_samples completions per prompt over the
# WHOLE prompt set and score them with the ORM -> SELECT the kept completions per prompt
# (rft_select='best_of_n' keeps the best one) -> SFT the kept set (plain cross-entropy: the rejection
# filter IS the learning signal) -> a checkpoint at the round boundary.
# Convergence signal: train/total_reward climbing at ROUND boundaries (the SFT loss is not).
# Run (online RL runs on Ray):  CUDA_VISIBLE_DEVICES=0,1 python examples/v5/rl/rft/rft.py
import torch

from swift.dev.builder import build_prompt_dataloader, resolve_rl_dp_size
from swift.dev.builder.optimizer import resolve_max_grad_norm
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
from swift.dev.recipe.batching import optimizer_batch_slices
from swift.dev.recipe.configs import RecipeConfigs
from swift.dev.recipe.online import publish_policy, reclaim_training_devices
from swift.dev.recipe.rft.assembly import build_rft_driver, initialize_rft_cluster, rft_group_requests
from swift.dev.recipe.rft.run_rft import RFTSelector, rft_kept_per_prompt
from swift.dev.recipe.utils import (
    Checkpointer,
    StepState,
    close_driver_preserving_error,
    finalize_rl_resources,
    initialize_rl_devices,
    prompt_rows_from_dataset,
    resolve_generation_batch_size,
    resolve_rollout_max_steps,
    rollout_step_budget,
)
from swift.dev.utils.logger import get_logger
from swift.dev.utils.scoring import copy_inputs, weighted_rewards

OUTPUT_DIR = 'output/rft'
logger = get_logger()


def build_configs() -> RecipeConfigs:
    """The run as typed Config objects: the same knob values as rft.sh."""
    return RecipeConfigs(
        model=ModelConfig(model='Qwen/Qwen3.5-4B', task_type='causal_lm', torch_dtype='bfloat16', attn_impl='flash_attention_2'),
        template=TemplateConfig(
            template='qwen3_5', max_length=3072,
            system='You are a helpful math assistant. Solve the problem step by step and put your '
                   'final answer within \\boxed{}.',
        ),
        dataset=DatasetConfig(dataset=['AI-MO/NuminaMath-TIR#2000']),
        train=TrainConfig(
            num_train_epochs=1, per_device_train_batch_size=2, gradient_accumulation_steps=1,
            learning_rate=1e-4, warmup_ratio=0.05, gradient_checkpointing=True,
        ),
        distributed=DistributedConfig(mode='ray', backend='hf', nproc_per_node=2),
        checkpoint=CheckpointConfig(output_dir=OUTPUT_DIR, add_version=False, save_total_limit=2),
        tuner=TunerConfig(tuner='lora', lora_rank=8, lora_alpha=32, target_modules=['all-linear']),
        logging=LoggingConfig(report_to=['tensorboard'], logging_steps=1),
        generation=GenerationConfig(temperature=1.0),
        # Algorithm knobs: rft_num_samples = completions per prompt per round; rft_select = the
        # rejection rule; rft_iterations = rounds. No beta / epsilon: no KL term, no clipping.
        rl=RLConfig(
            rl_type='rft', rft_num_samples=8, rft_select='best_of_n', rft_iterations=3,
            max_completion_length=2048,
        ),
        # Each round publishes once at its start: the whole prompt set is generated under ONE policy.
        rollout=RolloutConfig(sampler_mode='colocate', rollout_sampler='vllm', vllm_gpu_memory_utilization=0.5),
        reward=RewardConfig(orm=['accuracy']),
    )


def main() -> None:
    configs = build_configs()
    train, rollout, rl = configs.train, configs.rollout, configs.rl
    ga = train.gradient_accumulation_steps
    num_samples = rl.rft_num_samples or rl.num_generations
    kept_per_prompt = rft_kept_per_prompt(rl, num_samples)  # best_of_n keeps 1; top_k / threshold more

    prompt_rows, prompts, extras = prompt_rows_from_dataset(configs.dataset, system=configs.template.system)
    template, resource_plan, _ = initialize_rl_devices(
        configs, output_dir=OUTPUT_DIR, prompt_rows=prompt_rows,
        group_requests=lambda: rft_group_requests(configs.reward),
    )

    # BATCH SHAPE + STEP BUDGET: each round SFTs the kept set once; the budget sizes the rounds with
    # the per-prompt KEPT count as the effective num_generations and no replay.
    dp = resolve_rl_dp_size(configs.distributed, configs.template.sequence_parallel_size)
    train_batch_size = train.per_device_train_batch_size * dp
    generation_batch_size = resolve_generation_batch_size(
        rollout.generation_batch_size, num_prompts=len(prompts), num_generations=num_samples,
        num_iterations=1, train_batch_size=train_batch_size, gradient_accumulation_steps=ga)
    max_steps = resolve_rollout_max_steps(
        train.max_steps,
        rollout_step_budget(
            num_prompts=len(prompts), num_generations=kept_per_prompt, train_batch_size=train_batch_size,
            gradient_accumulation_steps=ga, num_train_epochs=rl.rft_iterations, num_iterations=1,
            generation_batch_size=generation_batch_size),
        recipe='rft-example')

    # COMPONENTS: policy + weight-syncable sampler + ORM scorers. NO reference (no KL term) and NO
    # critic (no value baseline): rejection sampling needs neither.
    cluster = initialize_rft_cluster(
        configs, template=template, max_steps=max_steps, resource_plan=resource_plan,
        inflight=generation_batch_size * num_samples)

    # Every round reads the whole prompt set in order. The selector owns the rejection rule AND the
    # round-level reward metric (train/total_reward: one value per round).
    dataloader = build_prompt_dataloader(
        prompts, extras, seed=configs.dataset.data_seed, shuffle=False, batch_size=generation_batch_size)
    selector = RFTSelector(
        num_generations=num_samples, rft_select=rl.rft_select,
        rft_threshold=rl.rft_threshold, rft_top_k=rl.rft_top_k,
        rft_max_samples_per_prompt=rl.rft_max_samples_per_prompt,
        reward_scorer_names=cluster.orm_scorer_names, reward_weights=configs.reward.orm_weights)
    state = StepState(
        cluster.model, train, padding_free=configs.template.padding_free, gradient_accumulation_steps=ga,
        max_steps=max_steps, max_grad_norm=resolve_max_grad_norm(train), logging_config=configs.logging,
        output_dir=OUTPUT_DIR, extra_metrics_fn=selector.step_telemetry)
    ckpts = Checkpointer(
        cluster.model, state, configs.checkpoint, configs.dataset, configs.distributed, configs.tuner,
        output_dir=OUTPUT_DIR, component_states=lambda: {})
    ckpts.snapshot_initial_adapter()

    state.handler.on_train_begin()
    try:
        for round_index in range(rl.rft_iterations):
            if state.reached_max():
                break
            # PUBLISH, GENERATE + SCORE, SELECT: one publication (colocated, it hands the GPUs to the
            # sampler), one StreamingDriver over the whole prompt set, then the rejection rule over
            # the weighted rewards. Only the kept trajectories are materialised.
            publish_policy(cluster.engine, rollout, colocate=cluster.colocate)
            driver = build_rft_driver(
                configs, cluster=cluster, prompt_dataloader=dataloader, num_samples=num_samples,
                window=generation_batch_size)
            try:
                trajs, orm_rows, lengths = [], [], []
                for batch, batch_facts in driver:
                    trajs.extend(batch)
                    for score in batch_facts.get('scores') or ():
                        orm_rows.append(list(((score.get('rewards') or {}).get('orm') or {}).values()))
                    lengths.extend(batch_facts.get('response_lengths') or ())
                if not trajs:
                    raise RuntimeError('the RFT round produced no scored group (every episode failed).')
                # An unparseable judge verdict (None) rides as nan through the metric fold and the
                # weighted sum alike.
                rewards_matrix = torch.tensor(
                    [[float('nan') if value is None or value != value else float(value) for value in (row or ())]
                     or [float('nan')]
                     for row in orm_rows],
                    dtype=torch.float32)
                # The WHOLE rollout (before rejection) feeds the reward metric: train/total_reward
                # tracks sample quality, not just the kept winners.
                selector.accumulate_metric(rewards_matrix, lengths)
                rewards = weighted_rewards(rewards_matrix, configs.reward.orm_weights).tolist()
                kept = selector.select(len(trajs), rewards)
                # Re-own the kept payloads in THIS process BEFORE the driver close (the close kills the
                # borrowing actor, and Ray's reference counting can erase the rollout owner's entry
                # before the trainer's borrow propagates).
                from twinkle.infra._ray.ray_helper import RayHelper
                kept_trajs = RayHelper.reown([trajs[i] for i in kept])
            finally:
                close_driver_preserving_error(driver)
                if cluster.colocate:
                    reclaim_training_devices(cluster.model, cluster.sampler, rollout)
            print(f'[rft] round {round_index}: kept {len(kept_trajs)} completions')

            # SFT THE KEPT SET: plain cross-entropy over whole optimizer batches; the tail is dropped.
            update_batch_size = train_batch_size * ga
            dropped = len(kept_trajs) % update_batch_size
            if dropped:
                logger.warning(f'Dropping {dropped} RFT samples that cannot fill an optimizer batch of {update_batch_size}.')
            micro_batch_size = train_batch_size // cluster.model.device_mesh.data_world_size
            for start, end in optimizer_batch_slices(len(kept_trajs), train_batch_size, ga):
                if state.reached_max():
                    break
                state.begin_step((end - start) // train_batch_size)
                cluster.model.forward_backward(
                    inputs=copy_inputs(kept_trajs[start:end]), gradient_accumulation_steps=1,
                    micro_batch_size=micro_batch_size)
                state.before_optimizer_step()
                cluster.model.clip_grad_and_step(max_grad_norm=state.max_grad_norm, gradient_accumulation_steps=1)
                state.end_step()
                if state.reached_max():
                    break
            ckpts.save(f'checkpoint-{state.global_step}')  # ROUND-BOUNDARY CHECKPOINT
            if state.reached_max() or state.should_stop():
                break
        if state.global_step == 0:
            raise RuntimeError(
                f'RFT took 0 optimizer steps across {rl.rft_iterations} round(s); no round kept enough '
                f'completions to fill a train_batch_size={train_batch_size} mini-batch.')
        state.handler.on_train_end()
        ckpts.final()
    finally:
        finalize_rl_resources(state, resources=cluster, remote_run=False, recipe='RFT-example')
    print(f'RFT finished: {state.global_step} optimizer steps over {rl.rft_iterations} rounds')


if __name__ == '__main__':
    main()
