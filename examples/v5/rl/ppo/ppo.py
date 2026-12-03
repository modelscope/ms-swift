# Copyright (c) ModelScope Contributors. All rights reserved.
# PPO with the whole training process written out: rollout -> reward-model scores -> critic values +
# reference logps -> GAE -> policy step + critic step -> weight publication, with the recipe's step
# metrics and checkpointing attached.
# PPO trains TWO models: the POLICY (clipped surrogate over per-token advantages) and the CRITIC (a
# trainable value head over the reward model's base, clipped value loss). GAE (gamma / lam) turns the
# critic's pre-update values into advantages; kl_coef is the per-token KL penalty against the frozen
# reference; num_ppo_epochs replays each batch.
# Run (online RL runs on Ray; the critic gets its own single-card DeviceGroup):
#   CUDA_VISIBLE_DEVICES=0,1,2 python examples/v5/rl/ppo/ppo.py
# Convergence signal: train/total_reward climbing and the critic's explained_variance rising.
import math

from swift.dev.builder import build_prompt_dataloader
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
from swift.dev.config.process import normalize_rl_type, policy_replay_count
from swift.dev.recipe.batching import micro_batch_config_from, optimizer_batch_slices
from swift.dev.recipe.configs import RecipeConfigs
from swift.dev.recipe.online import publish_policy, reclaim_training_devices
from swift.dev.recipe.policy.assembly import build_policy_driver, build_policy_objects, policy_group_requests
from swift.dev.recipe.policy.run_policy import PolicyMetrics, save_value_checkpoint
from swift.dev.recipe.utils import (
    Checkpointer,
    RolloutStepState,
    close_driver_preserving_error,
    finalize_rl_resources,
    initialize_rl_devices,
    prompt_rows_from_dataset,
    rollout_batch_geometry,
)
from swift.dev.utils.scoring import copy_inputs

OUTPUT_DIR = 'output/ppo'


def build_configs() -> RecipeConfigs:
    """The run as typed Config objects: the same knob values as ppo.sh."""
    return RecipeConfigs(
        model=ModelConfig(model='Qwen/Qwen3.5-4B', task_type='causal_lm', torch_dtype='bfloat16', attn_impl='flash_attention_2'),
        template=TemplateConfig(max_length=2048),
        dataset=DatasetConfig(dataset=['AI-ModelScope/alpaca-gpt4-data-zh#20000']),
        train=TrainConfig(
            num_train_epochs=1, per_device_train_batch_size=1, gradient_accumulation_steps=8,
            learning_rate=1e-5, warmup_ratio=0.05, max_steps=20, gradient_checkpointing=True,
        ),
        distributed=DistributedConfig(mode='ray', backend='hf', nproc_per_node=2),
        checkpoint=CheckpointConfig(output_dir=OUTPUT_DIR, add_version=False, save_steps=10, save_total_limit=2),
        tuner=TunerConfig(tuner='lora', lora_rank=8, lora_alpha=32, target_modules=['all-linear']),
        logging=LoggingConfig(report_to=['tensorboard'], logging_steps=1),
        generation=GenerationConfig(temperature=0.7),
        # Algorithm knobs: num_generations = samples per prompt (PPO has no group contract);
        # num_ppo_epochs = batch replays; cliprange / cliprange_value = the policy / value clipping;
        # gamma / lam = GAE discount / trace; kl_coef = the per-token KL penalty (beta is unused).
        rl=RLConfig(
            rl_type='ppo', num_generations=2, num_ppo_epochs=4,
            cliprange=0.2, cliprange_value=0.2, gamma=1.0, lam=0.95, kl_coef=0.05,
            max_completion_length=512,
        ),
        # The policy shares its cards with the sampler under colocate, hence the lower memory share;
        # the critic plans its own single-card group (critic_parallel_spec sizes it).
        rollout=RolloutConfig(sampler_mode='colocate', rollout_sampler='vllm', vllm_gpu_memory_utilization=0.4),
        # A reward MODEL id (not a rule): a frozen scorer on its own GPU group; the critic's value
        # head is initialized from this same base.
        reward=RewardConfig(orm=['Qwen/Qwen3.5-4B']),
    )


def main() -> None:
    configs = build_configs()
    train, rollout, rl = configs.train, configs.rollout, configs.rl
    normalize_rl_type(rl)  # the estimator default: ppo -> gae, which is what builds the critic
    ga, repeats = train.gradient_accumulation_steps, policy_replay_count(rl)

    prompt_rows, prompts, extras = prompt_rows_from_dataset(configs.dataset, system=configs.template.system)
    template, resource_plan, meshes = initialize_rl_devices(
        configs, output_dir=OUTPUT_DIR, prompt_rows=prompt_rows,
        group_requests=lambda: policy_group_requests(configs),
    )
    geometry = rollout_batch_geometry(
        configs, resource_plan=resource_plan, num_prompts=len(prompts),
        num_generations=rl.num_generations, num_iterations=repeats, recipe='ppo-example',
    )
    train_batch_size = geometry.train_batch_size

    # COMPONENTS: model = the policy; critic = the trainable value head (built by the gae estimator);
    # reference = the frozen initial policy for the KL penalty; orm_scorers = the reward model;
    # advantage = the GAE estimator; engine = weight publication.
    resources = build_policy_objects(
        configs, template, max_steps=geometry.max_steps, batch_size=geometry.batch_size,
        resource_plan=resource_plan, auxiliary_meshes=meshes,
    )
    model, reference, critic = resources.model, resources.reference, resources.critic
    assert critic is not None, 'the gae estimator builds the critic'

    dataloader = build_prompt_dataloader(
        prompts, extras, seed=configs.dataset.data_seed, shuffle=configs.dataset.train_dataloader_shuffle,
        batch_size=geometry.generation_batch_size,
    )
    driver = build_policy_driver(
        resources, configs, prompt_dataloader=dataloader, batch_size=geometry.batch_size,
        num_train_epochs=geometry.epochs, max_steps=math.ceil(geometry.max_steps / geometry.steps_per_batch),
    )

    # STEP METRICS + CHECKPOINTS: the step cadence plus the critic's value_loss / value_grad_norm
    # records; every checkpoint carries the critic in a step-aligned value_model dir.
    metrics = PolicyMetrics(critic, driver)
    state = RolloutStepState(
        model, train, padding_free=configs.template.padding_free, gradient_accumulation_steps=ga,
        max_steps=geometry.max_steps, max_grad_norm=resolve_max_grad_norm(train),
        logging_config=configs.logging, output_dir=OUTPUT_DIR, save_steps=configs.checkpoint.save_steps,
        extra_metrics_fn=metrics.extra_metrics,
    )
    ckpts = Checkpointer(
        model, state, configs.checkpoint, configs.dataset, configs.distributed, configs.tuner,
        output_dir=OUTPUT_DIR, component_states=lambda: {'training': {'micro_step': state.micro_step}},
    )

    def save(name: str, is_final: bool = False) -> str:
        path = ckpts.save(name, is_final=is_final)
        save_value_checkpoint(critic, path, configs.checkpoint, state.global_step,
                              async_save=configs.checkpoint.async_save and not is_final)
        return path

    ckpts.snapshot_initial_adapter()

    temperature = float(resources.sampling_params.get('temperature', 1.0))
    batching = micro_batch_config_from(train)  # micro_batch_size + the dynamic-batching fields
    companions = ()  # the critic has its own GPU group: nothing on the trainer cards rides the handover
    lent = False

    def mark_lent() -> None:
        nonlocal lent
        lent = True

    def sync() -> None:
        # WEIGHT PUBLICATION: push the policy weights to the sampler; under colocate the sampler
        # then takes the policy's GPUs until reclaim(). The critic keeps its own cards throughout.
        publish_policy(resources.engine, rollout, colocate=resources.colocate, companion_models=companions, on_lend=mark_lent)

    def reclaim() -> None:
        # COLOCATE HANDOVER: sleep the sampler, reload the policy.
        nonlocal lent
        if lent:
            reclaim_training_devices(model, resources.sampler, rollout, companion_models=companions)
            lent = False

    state.handler.on_train_begin()
    try:
        try:
            sync()  # INITIAL PUBLICATION: the sampler must start from the policy's weights.
            for rows, facts in driver:
                reclaim()
                # NONEMPTY-RESPONSE RULE: drop rows without response tokens.
                scores = facts['scores']
                if resources.traj_filter is not None:
                    rows, kept = resources.traj_filter.select(rows, where=lambda row: bool(row.get('response_token_ids')))
                    if not rows:
                        raise RuntimeError('the pulled batch has no response tokens to train on.')
                    state.record_rollout_training(kept['indices'])
                    scores = [scores[index] for index in kept['indices']]
                    facts = dict(facts, **kept)
                # CRITIC VALUES + REFERENCE LOGPS: two whole-batch response-framed forwards. The
                # reference logps are taken at the SAMPLING temperature (the ratio math compares
                # T-scaled logps); the LoRA reference IS the policy, read with its adapter disabled.
                values = critic.forward_only(
                    inputs=rows, output_frame='response', output_fields=('values',),
                    task='value', micro_batch_size=batching['micro_batch_size'], compute_loss=False)
                ref = None
                if reference is not None:
                    ref = reference.forward_only(
                        inputs=rows, output_frame='response', output_fields=('logps',),
                        temperature=temperature, **batching,
                        **({'disable_lora': True} if reference is model else {}),
                    )
                # GAE (the heart of PPO): token rewards = score on the last token minus kl_coef * KL
                # against ref_logps, generalized over the pre-update values; the rows come back
                # carrying advantages / returns / old_logps / old_values.
                targets, summary = resources.advantage(
                    rows, ref_out=ref, value_out=values, scores=scores, global_step=state.global_step)
                metrics.fold(summary, facts, facts.get('version_spans') or ())
                # TRAIN BOTH MODELS: ``repeats`` (num_ppo_epochs) replays of the batch as whole
                # optimizer updates; each update steps the policy THEN the critic (task='value').
                for lo, hi in optimizer_batch_slices(len(targets) * max(1, repeats), train_batch_size, ga):
                    if state.reached_max() or state.should_stop():
                        break
                    indices = [index % len(targets) for index in range(lo, hi)]
                    update = [targets[index] for index in indices]
                    state.begin_step((hi - lo) // train_batch_size)
                    model.forward_backward(
                        inputs=copy_inputs(update), gradient_accumulation_steps=1,
                        temperature=temperature, **batching)
                    state.before_optimizer_step()
                    model.clip_grad_and_step(max_grad_norm=state.max_grad_norm, gradient_accumulation_steps=1)
                    critic.forward_backward(
                        inputs=copy_inputs(update), gradient_accumulation_steps=1, task='value',
                        micro_batch_size=batching['micro_batch_size'])
                    critic.clip_grad_and_step(max_grad_norm=state.max_grad_norm, gradient_accumulation_steps=1)
                    state.end_step(save=save)
                sync()  # the next rollouts come from the updated policy
                print(f'step {state.global_step}: reward={summary.get("reward_totals")}')
                if state.reached_max() or state.should_stop():
                    break
        finally:
            # TEARDOWN in fixed order: close the driver and return the lent devices first (a cleanup
            # error must not mask a training exception), then close the tracker, save the final
            # checkpoint and release every actor the cluster owns.
            state.stream_stats = close_driver_preserving_error(driver)
            reclaim()
        state.handler.on_train_end()
        critic.wait_async_saves()
        final_path = ckpts.final()
        if final_path is not None:
            save_value_checkpoint(critic, final_path, configs.checkpoint, state.global_step, async_save=False)
    finally:
        finalize_rl_resources(
            state, resources=resources, remote_run=False, driver=driver, recipe='PPO-example', value_model=critic)
    print(f'PPO finished: {state.global_step} optimizer steps; checkpoints under {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
