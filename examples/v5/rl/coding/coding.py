# Copyright (c) ModelScope Contributors. All rights reserved.

import math
import os
from pathlib import Path
from twinkle.advantage import GRPOAdvantage

from swift.dev.builder import build_prompt_dataloader
from swift.dev.builder.optimizer import resolve_max_grad_norm
from swift.dev.builder.streaming import CONTROL_GROUP
from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, GenerationConfig, LoggingConfig,
                              ModelConfig, RewardConfig, RLConfig, RolloutConfig, TemplateConfig, TrainConfig,
                              TunerConfig)
from swift.dev.config.process import normalize_rl_type, policy_replay_count
from swift.dev.metric import CompletionLog
from swift.dev.recipe.batching import micro_batch_config_from, optimizer_batch_slices
from swift.dev.recipe.configs import RecipeConfigs
from swift.dev.recipe.online import publish_policy, reclaim_training_devices
from swift.dev.recipe.policy.assembly import build_policy_driver, build_policy_objects, policy_group_requests
from swift.dev.recipe.policy.run_policy import PolicyMetrics, record_reward_metric
from swift.dev.recipe.utils import (Checkpointer, RolloutStepState, close_driver_preserving_error,
                                    finalize_rl_resources, initialize_rl_devices, load_prompt_rows,
                                    rollout_batch_geometry)
from swift.dev.utils.naming import register_loss
from swift.dev.utils.plugin import PluginRegistry
from swift.dev.utils.scoring import copy_inputs

OUTPUT_DIR = 'output/coding'
# The reward model the sandbox scores against: its base model and its seq_cls adapter (a hub id, a
# local checkpoint directory, or a twinkle:// URI on the training server).
RM_MODEL = os.environ.get('RM_MODEL', 'Qwen/Qwen3.5-4B')
RM_ADAPTER = os.environ.get('RM_ADAPTER', 'output/rm/checkpoint-final')

# CUSTOM LOSS (optional): register a twinkle loss subclass by NAME (@register_loss('my_grpo')) so
# every transport resolves the same class; `model.set_loss` below selects it.

# CUSTOM ADVANTAGE (optional): subclass GRPOAdvantage; `_per_sequence` is the group baseline.


def build_configs() -> RecipeConfigs:
    """The run as typed Config objects: the same knob values as coding.sh."""
    return RecipeConfigs(
        model=ModelConfig(model='Qwen/Qwen3.5-4B', attn_impl='flash_attention_2'),
        template=TemplateConfig(
            template='qwen3_5',
            max_length=8192,
            enable_thinking=False,
            system='You are a front-end engineer. Write the page the user asks for to index.html with your '
            'file tools, then open it in a browser to check it.',
        ),
        dataset=DatasetConfig(dataset=[os.path.join(os.path.dirname(os.path.abspath(__file__)), 'prompts.jsonl')]),
        # per_device_train_batch_size x gradient_accumulation_steps x dp = rows per optimizer update.
        # max_steps > 0 is required here: the LR schedule and the loop below both read it.
        train=TrainConfig(
            num_train_epochs=1,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            learning_rate=1e-4,
            warmup_ratio=0.05,
            max_steps=20,
        ),
        # Execution mode: 'ray' (local actors) or 'remote' (twinkle-server; add server_base_url/api_key).
        # Online RL does not run in mode='local'.
        # One card: parallel_spec pins the trainer to a single data-parallel rank. Left unset, the
        # trainer takes every visible card, one rank per card (the .sh spells this with
        # CUDA_VISIBLE_DEVICES=0).
        distributed=DistributedConfig(parallel_spec='dp1'),
        checkpoint=CheckpointConfig(output_dir=OUTPUT_DIR, add_version=False, save_steps=10, save_total_limit=2),
        tuner=TunerConfig(),
        logging=LoggingConfig(logging_steps=1),
        # Algorithm knobs: max_completion_length caps each generation. num_generations (8), beta (0.04) and
        # epsilon (0.2) keep their defaults. 8192 completion tokens are needed for an episode to reach
        # score_page: at 1024 every trajectory is cut off and no row gets a score (see coding.sh).
        rl=RLConfig(
            rl_type='grpo',
            max_completion_length=8192,
            log_completions=True,
        ),
        # A reward model (not a rule): sandbox_rewards below hands it to the rollout, which serves it to
        # the sandbox over its endpoint; the driver then scores nothing itself. Its score is an env
        # reward (weighted by env_reward_weight), so it gets no orm weight.
        reward=RewardConfig(orm=[RM_MODEL], orm_adapters=[RM_ADAPTER], orm_task_type=['seq_cls']),
        # colocate shares GPUs by phase; standalone gives each its own GPUs (mode='remote' requires it).
        # tools/max_turns/max_trajectory_tokens/sandbox_* bound the multi-turn sandbox rollout. When an
        # episode ends, the 'score_page' plugin (score_page.py: a screenshot of the page, scored by the
        # reward model through the rollout's endpoint) runs in the sandbox. Chromium needs more address
        # space than the default 2 GB cap, so the per-script cap is off here.
        rollout=RolloutConfig(
            sampler_mode='colocate',
            vllm_gpu_memory_utilization=0.5,
            tools=['sandbox'],
            max_turns=8,
            # The trajectory cap must leave room for the tool output on top of a full completion.
            max_trajectory_tokens=16384,
            sandbox_rewards=True,
            episode_end='score_page',
            sandbox_num_envs=2,
            sandbox_command_timeout=120,
            sandbox_memory_limit_gb=None),
        generation=GenerationConfig(),
    )


def main() -> None:
    configs = build_configs()
    train, rollout, rl = configs.train, configs.rollout, configs.rl
    normalize_rl_type(rl)
    ga, repeats = train.gradient_accumulation_steps, policy_replay_count(rl)

    # PLUGIN LOAD (the CLI's --external_plugins equivalent): score_page.py registers 'score_page', the
    # 'episode_end' plugin RolloutConfig selects above.
    PluginRegistry.load_external([str(Path(__file__).resolve().parent / 'score_page.py')])

    # DATA: the prompt rows of the dataset (the assistant turn stripped) plus the label columns
    # the reward rules read (here: `solution`).
    prompt_rows = load_prompt_rows(configs.dataset)

    # DEVICES: start the runtime, plan the placement of the trainer, the sampler and the reference
    # model, and build the template. No GPU work happens in this process under 'ray'.
    template, resource_plan, meshes = initialize_rl_devices(
        configs,
        output_dir=OUTPUT_DIR,
        prompt_rows=prompt_rows,
        group_requests=lambda: policy_group_requests(configs),
    )

    # BATCH SHAPE: one optimizer update = train_batch_size (= per_device x dp) x ga rows; one
    # delivery batch fills whole updates; max_steps derives from the prompts x group size.
    geometry = rollout_batch_geometry(
        configs,
        resource_plan=resource_plan,
        num_prompts=len(prompt_rows),
        num_generations=rl.num_generations,
        num_iterations=repeats,
        recipe='coding-example',
    )
    train_batch_size = geometry.train_batch_size

    # COMPONENTS: trainer (loss, optimizer, LR schedule attached), sampler, rollout, weight-sync
    # engine, reference model, reward scorers and the advantage estimator -- all from the configs.
    resources = build_policy_objects(
        configs,
        template,
        max_steps=geometry.max_steps,
        batch_size=geometry.batch_size,
        resource_plan=resource_plan,
        auxiliary_meshes=meshes,
    )
    model, reference, advantage = resources.model, resources.reference, resources.advantage
    # model.set_loss('my_grpo', epsilon=rl.epsilon, beta=rl.beta)
    # advantage = MyAdvantage(num_generations=rl.num_generations, scale_rewards='group',
    #                         remote_group=<the control group>)

    # STREAM: prompt dataloader -> streaming driver. Each iteration samples one batch of
    # trajectories with `orm` scoring applied and returns (rows, facts).
    dataloader = build_prompt_dataloader(
        prompt_rows,
        system=configs.template.system,
        seed=configs.dataset.data_seed,
        shuffle=configs.dataset.train_dataloader_shuffle,
        batch_size=geometry.generation_batch_size,
    )
    driver = build_policy_driver(
        resources,
        configs,
        prompt_dataloader=dataloader,
        batch_size=geometry.batch_size,
        num_train_epochs=geometry.epochs,
        max_steps=math.ceil(geometry.max_steps / geometry.steps_per_batch),
    )

    # STEP METRICS + CHECKPOINTS: the recipe's step cadence (loss / lr records to the logging
    # backend, a checkpoint every save_steps and at the end) plus the rollout-level reward records.
    metrics = PolicyMetrics(None, driver)
    state = RolloutStepState(
        model,
        train,
        padding_free=configs.template.padding_free,
        gradient_accumulation_steps=ga,
        max_steps=geometry.max_steps,
        max_grad_norm=resolve_max_grad_norm(train),
        logging_config=configs.logging,
        output_dir=OUTPUT_DIR,
        save_steps=configs.checkpoint.save_steps,
        extra_metrics_fn=metrics.extra_metrics,
        extra_metrics_granularity='iteration',
    )
    ckpts = Checkpointer(
        model,
        state,
        configs.checkpoint,
        configs.dataset,
        configs.distributed,
        configs.tuner,
        output_dir=OUTPUT_DIR,
        component_states=lambda: {'training': {
            'micro_step': state.micro_step
        }},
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
        publish_policy(
            resources.engine, rollout, model, resources.sampler, colocate=resources.colocate, on_lend=mark_lent)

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
                        inputs=copy_inputs(rows),
                        output_frame='response',
                        output_fields=('logps', ),
                        temperature=temperature,
                        **batching,
                        **({
                            'disable_lora': True
                        } if reference is model else {}),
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
                        gradient_accumulation_steps=1,
                        temperature=temperature,
                        **batching,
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
            # TEARDOWN order: close the driver and return lent devices first so a cleanup error
            # cannot mask a training exception; then tracker, final checkpoint, actor release.
            state.stream_stats = close_driver_preserving_error(driver)
            reclaim()
        state.handler.on_train_end()
        ckpts.final()
    finally:
        finalize_rl_resources(state, resources=resources, remote_run=False, driver=driver, recipe='CODING-example')
    print(f'Coding GRPO finished: {state.global_step} optimizer steps; checkpoints under {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
