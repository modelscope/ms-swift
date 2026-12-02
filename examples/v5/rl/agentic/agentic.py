# Copyright (c) ModelScope Contributors. All rights reserved.
# AGENTIC GRPO: the algorithm is GRPO (see ../grpo/grpo.py); what this example adds is the
# MULTI-TURN TOOL LOOP inside each rollout:
#   * tools=['sandbox'] binds the built-in sandbox tool plugin: the model may call run_command /
#     write_file / read_file inside a per-episode LocalEnv workspace;
#   * max_turns caps the tool-call rounds per episode, max_trajectory_tokens the whole trajectory,
#     sandbox_num_envs the concurrent environments;
#   * the ORM ('accuracy') still scores the FINAL answer -- the sandbox executes code but gives no
#     reward itself.
# The driver streams multi-turn episodes like single-turn ones (the turn loop lives inside the
# rollout), so the training loop below is IDENTICAL to ../grpo/grpo.py. log_completions=True appends
# every trained batch's trajectories to output/agentic/completions.jsonl.
# Run (online RL runs on Ray):  CUDA_VISIBLE_DEVICES=0,1 python examples/v5/rl/agentic/agentic.py
import math
import os

from twinkle.advantage import GRPOAdvantage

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
from swift.dev.metric import CompletionLog
from swift.dev.builder.streaming import CONTROL_GROUP
from swift.dev.recipe.batching import micro_batch_config_from, optimizer_batch_slices
from swift.dev.recipe.configs import RecipeConfigs
from swift.dev.recipe.online import publish_policy, reclaim_training_devices
from swift.dev.recipe.policy.assembly import build_policy_driver, build_policy_objects, policy_group_requests
from swift.dev.recipe.policy.run_policy import PolicyMetrics, record_reward_metric
from swift.dev.recipe.utils import (
    Checkpointer,
    RolloutStepState,
    close_driver_preserving_error,
    finalize_rl_resources,
    initialize_rl_devices,
    prompt_rows_from_dataset,
    rollout_batch_geometry,
)
from swift.dev.utils.naming import register_loss
from swift.dev.utils.scoring import copy_inputs

OUTPUT_DIR = 'output/agentic'


# CUSTOM LOSS (optional): subclass a registered twinkle loss and register the class by NAME so every
# transport (Ray worker, remote server) resolves the same class; `model.set_loss` below selects it.
# @register_loss('my_grpo')
# class MyGRPOLoss(GRPOLoss):
#     ...  # override the aggregation / clipping; constructor kwargs arrive via set_loss

# CUSTOM ADVANTAGE (optional): estimators are plain subclasses; `_per_sequence` is the group baseline.
# class MyAdvantage(GRPOAdvantage):
#     def _per_sequence(self, rewards, num_generations=1, scale='group', **kwargs):
#         ...


def build_configs() -> RecipeConfigs:
    """The run as typed Config objects: the same knob values as agentic.sh."""
    return RecipeConfigs(
        model=ModelConfig(model='Qwen/Qwen3.5-4B', task_type='causal_lm', torch_dtype='bfloat16', attn_impl='flash_attention_2'),
        template=TemplateConfig(
            template='qwen3_5', max_length=4096,
            system='You are a helpful math assistant. You may run Python in a sandbox to verify '
                   'computations. Put your final answer within \\boxed{}.',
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
        checkpoint=CheckpointConfig(output_dir=OUTPUT_DIR, add_version=False, save_steps=10, save_total_limit=2),
        tuner=TunerConfig(tuner='lora', lora_rank=8, lora_alpha=32, target_modules=['all-linear']),
        logging=LoggingConfig(report_to=['tensorboard'], logging_steps=1),
        # Algorithm knobs: one group = num_generations samples per prompt; beta is the KL weight
        # against the reference model; epsilon is the PPO-style clip range of the GRPO loss.
        rl=RLConfig(
            rl_type='grpo', num_generations=8, advantage_estimator='grpo', epsilon=0.2, beta=0.04,
            max_completion_length=1024, log_completions=True,
        ),
        # Reward rules by registered name, a RewardRule subclass, or a reward-model id.
        reward=RewardConfig(orm=['accuracy']),
        # colocate: trainer and sampler share the GPUs and switch by phase; disaggregated: separate
        # GPUs. mode='remote' requires disaggregated (or leaving this unset).
        # The multi-turn sandbox face: tools binds the env's tools; max_turns caps tool rounds per
        # episode; max_trajectory_tokens caps the whole trajectory; sandbox_num_envs leases concurrent
        # envs; the timeout / memory limit bound each command. sandbox_kind='openenv' +
        # sandbox_env_name plug a custom environment package (see agentic_openenv.sh next to this file).
        rollout=RolloutConfig(
            sampler_mode='colocate', vllm_gpu_memory_utilization=0.5,
            tools=['sandbox'], max_turns=3, max_trajectory_tokens=3072,
            sandbox_num_envs=2, sandbox_command_timeout=60, sandbox_memory_limit_gb=2.0),
        generation=GenerationConfig(temperature=1.0),
    )


def main() -> None:
    configs = build_configs()
    train, rollout, rl = configs.train, configs.rollout, configs.rl
    normalize_rl_type(rl)
    ga, repeats = train.gradient_accumulation_steps, policy_replay_count(rl)

    # DATA: the prompt rows of the dataset (the assistant turn stripped) plus the label columns
    # the reward rules read (here: `solution`).
    prompt_rows, prompts, extras = prompt_rows_from_dataset(configs.dataset, system=configs.template.system)

    # DEVICES: start the runtime, plan the placement of the trainer, the sampler and the reference
    # model, and build the template. No GPU work happens in this process under 'ray'.
    template, resource_plan, meshes = initialize_rl_devices(
        configs, output_dir=OUTPUT_DIR, prompt_rows=prompt_rows,
        group_requests=lambda: policy_group_requests(configs),
    )

    # BATCH SHAPE: one optimizer update = train_batch_size (= per_device x dp) x ga rows; one
    # delivery batch fills whole updates; max_steps derives from the prompts x group size.
    geometry = rollout_batch_geometry(
        configs, resource_plan=resource_plan, num_prompts=len(prompts),
        num_generations=rl.num_generations, num_iterations=repeats, recipe='agentic-example',
    )
    train_batch_size = geometry.train_batch_size

    # COMPONENTS: trainer (loss, optimizer, LR schedule attached), sampler, rollout, weight-sync
    # engine, reference model, reward scorers and the advantage estimator -- all from the configs.
    resources = build_policy_objects(
        configs, template, max_steps=geometry.max_steps, batch_size=geometry.batch_size,
        resource_plan=resource_plan, auxiliary_meshes=meshes,
    )
    model, reference, advantage = resources.model, resources.reference, resources.advantage
    # model.set_loss('my_grpo', epsilon=rl.epsilon, beta=rl.beta)
    # advantage = MyAdvantage(num_generations=rl.num_generations, scale_rewards='group', remote_group=<the control group>)

    # STREAM: prompt dataloader -> streaming driver. Each iteration samples one batch of
    # trajectories with `orm` scoring applied and returns (rows, facts).
    dataloader = build_prompt_dataloader(
        prompts, extras, seed=configs.dataset.data_seed, shuffle=configs.dataset.train_dataloader_shuffle,
        batch_size=geometry.generation_batch_size,
    )
    driver = build_policy_driver(
        resources, configs, prompt_dataloader=dataloader, batch_size=geometry.batch_size,
        num_train_epochs=geometry.epochs, max_steps=math.ceil(geometry.max_steps / geometry.steps_per_batch),
    )

    # STEP METRICS + CHECKPOINTS: the recipe's step cadence (loss / lr records to the logging
    # backend, a checkpoint every save_steps and at the end) plus the rollout-level reward records.
    metrics = PolicyMetrics(None, driver)
    state = RolloutStepState(
        model, train, padding_free=configs.template.padding_free, gradient_accumulation_steps=ga,
        max_steps=geometry.max_steps, max_grad_norm=resolve_max_grad_norm(train),
        logging_config=configs.logging, output_dir=OUTPUT_DIR, save_steps=configs.checkpoint.save_steps,
        extra_metrics_fn=metrics.extra_metrics, extra_metrics_granularity='iteration',
    )
    ckpts = Checkpointer(
        model, state, configs.checkpoint, configs.dataset, configs.distributed, configs.tuner,
        output_dir=OUTPUT_DIR, component_states=lambda: {'training': {'micro_step': state.micro_step}},
    )
    ckpts.snapshot_initial_adapter()

    temperature = float(resources.sampling_params.get('temperature', 1.0))
    batching = micro_batch_config_from(train)  # micro_batch_size + the dynamic-batching fields
    # COMPLETION LOG: each trained batch's trajectories (prompt, completion, rewards) appended to
    # completions.jsonl; the trajectories stay where they live, only the text comes back.
    completion_log = CompletionLog(remote_group=CONTROL_GROUP) if rl.log_completions else None
    completions_path = os.path.join(OUTPUT_DIR, 'completions.jsonl')
    lent = False

    def mark_lent() -> None:
        nonlocal lent
        lent = True

    def sync() -> None:
        # WEIGHT PUBLICATION: push the policy weights to the sampler. Under colocate the publication
        # wakes the sampler and it takes the GPUs; the trainer stays offloaded until reclaim().
        publish_policy(resources.engine, rollout, colocate=resources.colocate, on_lend=mark_lent)

    def reclaim() -> None:
        # COLOCATE HANDOVER: sleep the sampler and reload the trainer for the update.
        nonlocal lent
        if lent:
            reclaim_training_devices(model, resources.sampler, rollout)
            lent = False

    state.handler.on_train_begin()
    try:
        try:
            sync()  # INITIAL PUBLICATION: the sampler must start from the policy's weights.
            for rows, facts in driver:
                reclaim()
                if completion_log is not None:
                    completion_log(rows, step=state.global_step + 1, scores=facts.get('scores'), path=completions_path)
                # REWARD METRIC: fold this batch's ORM scores into the reward aggregate.
                record_reward_metric(facts, orm_weights=configs.reward.orm_weights, reward_metric=metrics.reward_metric)
                # REFERENCE LOGPS: the KL term reads them. With LoRA and no separate ref_model the
                # reference is the trainer itself with the adapter disabled.
                ref = None
                if reference is not None:
                    ref = reference.forward_only(
                        inputs=copy_inputs(rows), output_frame='response', output_fields=('logps',),
                        temperature=temperature, **batching,
                        **({'disable_lora': True} if reference is model else {}),
                    )
                # ADVANTAGE: scores -> per-sample advantages, written onto copies of the rows.
                targets, summary = advantage(rows, ref_out=ref, scores=facts['scores'], global_step=state.global_step)
                metrics.fold(summary, facts, facts.get('version_spans') or ())
                # UPDATE: whole optimizer-update windows of train_batch_size x ga rows (``repeats`` replays
                # of the batch; the tail that cannot fill one update is dropped).
                for lo, hi in optimizer_batch_slices(len(targets) * max(1, repeats), train_batch_size, ga):
                    if state.reached_max() or state.should_stop():
                        break
                    indices = [index % len(targets) for index in range(lo, hi)]
                    state.begin_step((hi - lo) // train_batch_size)
                    model.forward_backward(
                        inputs=copy_inputs([targets[index] for index in indices]),
                        gradient_accumulation_steps=1, temperature=temperature, **batching,
                    )
                    state.before_optimizer_step()
                    model.clip_grad_and_step(max_grad_norm=state.max_grad_norm, gradient_accumulation_steps=1)
                    state.record_rollout_training(indices)
                    state.rollout_memory_metrics()
                    state.end_step(save=ckpts.save)
                sync()  # the next rollouts come from the updated policy
                print(f'step {state.global_step}: reward={summary}')
                if state.reached_max() or state.should_stop():
                    break
        finally:
            # TEARDOWN in fixed order: close the driver and return the lent devices first (a cleanup
            # error must not mask a training exception), then close the tracker, save the final
            # checkpoint and release every actor the cluster owns.
            state.stream_stats = close_driver_preserving_error(driver)
            reclaim()
        state.handler.on_train_end()
        ckpts.final()
    finally:
        finalize_rl_resources(state, resources=resources, remote_run=False, driver=driver, recipe='AGENTIC-example')
    print(f'Agentic GRPO finished: {state.global_step} optimizer steps; checkpoints under {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
