# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class RlCliCompatConfig:
    """Deprecated RLHF aliases retained for command-line compatibility.

    ``response_length`` owning its spelling here suppresses the parser-level alias fold, so
    ``_apply_rl_compat`` folds it manually; ``--seq_kd`` is refused by ``reject_legacy_only_flags``.
    """

    response_length: Optional[int] = None


def _apply_rl_compat(passed, generation_config, rl_config, rlhf_compat) -> None:
    if "max_new_tokens" in passed and generation_config.max_new_tokens is not None:
        rl_config.max_completion_length = generation_config.max_new_tokens
    if rlhf_compat.response_length is not None:
        rl_config.max_completion_length = rlhf_compat.response_length


def parse_rl_configs(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    from swift.dev.cli._megatron_compat import configure_megatron, is_megatron_argv
    from swift.dev.cli.parser import flag_names, parse_configs_strict, resolve_argv, select_tuner
    from swift.dev.config import (
        ONLINE_RL_TYPES,
        PREFERENCE_RL_TYPES,
        CheckpointConfig,
        DatasetConfig,
        DistributedConfig,
        GenerationConfig,
        LoggingConfig,
        MegatronConfig,
        ModelConfig,
        MoEConfig,
        PluginConfig,
        QuantizeConfig,
        RewardConfig,
        RLConfig,
        RolloutConfig,
        TemplateConfig,
        TrainConfig,
        TunerConfig,
    )

    effective_argv = resolve_argv(argv)
    megatron = is_megatron_argv(effective_argv)
    from swift.dev.cli.legacy_coverage import reject_legacy_only_flags

    reject_legacy_only_flags("megatron_rl" if megatron else "rl", effective_argv)
    passed = flag_names(effective_argv)
    classes = [
        ModelConfig,
        PluginConfig,
        TemplateConfig,
        DatasetConfig,
        TrainConfig,
        DistributedConfig,
        CheckpointConfig,
        LoggingConfig,
        TunerConfig,
        GenerationConfig,
        RolloutConfig,
        RLConfig,
        RewardConfig,
        QuantizeConfig,
        MegatronConfig,
        MoEConfig,
    ]
    classes.append(RlCliCompatConfig)
    # Every field name is unique across these Configs (``distill_temperature`` is the RL objective's,
    # ``max_new_tokens``/``temperature`` only on GenerationConfig), so no owner disambiguation is needed.
    configs = parse_configs_strict(classes, effective_argv, command="swift rl")
    common = configs[: len(classes) - 1]
    (
        model_config,
        plugin_config,
        template_config,
        dataset_config,
        train_config,
        distributed_config,
        checkpoint_config,
        logging_config,
        tuner_config,
        generation_config,
        rollout_config,
        rl_config,
        reward_config,
        quantize_config,
        megatron_config,
        moe_config,
    ) = common
    rlhf_compat = configs[-1]
    if megatron:
        tuner_config = configure_megatron(model_config, train_config, distributed_config, tuner_config)
    else:
        tuner_config = select_tuner(tuner_config)

    _apply_rl_compat(passed, generation_config, rl_config, rlhf_compat)
    # mode='remote' stays remote for every rl_type (same loop over twinkle_client; validate refuses
    # unported knobs). Must precede the mode='ray' overrides, which would turn remote into local Ray.
    if distributed_config.mode != "remote":
        # The online family rolls out on a separate vLLM/SGLang sampler over Ray with weight sync;
        # default DISAGGREGATED (sampler owns its GPUs); --sampler_mode colocate folds it onto the trainer.
        if rl_config.rl_type in ONLINE_RL_TYPES:
            rollout_config.sampler_mode = rollout_config.sampler_mode or "disaggregated"
            distributed_config.mode = "ray"
        # The offline RLHF family runs mode='ray' with the policy and a full-param frozen
        # reference as separate actors; it rolls out nothing, so only the mode is forced.
        elif rl_config.rl_type in PREFERENCE_RL_TYPES:
            distributed_config.mode = "ray"
        else:
            # Fail loudly: these sets are hand-kept in sync with RLConfig.rl_type's Literal; a missing
            # value would fall back to mode='local'. Remote is exempt (its recipes dispatch by rl_type).
            raise ValueError(
                f"--rl_type {rl_config.rl_type!r} is not classified in parse_rl_configs. Every rl_type must "
                f"force distributed_config.mode='ray' (RL has no mode='local' path): add it to the online family "
                f"(rolls out on a separate vLLM sampler) or the offline RLHF family (mode only) above."
            )

    return {
        "model_config": model_config,
        "plugin_config": plugin_config,
        "template_config": template_config,
        "dataset_config": dataset_config,
        "train_config": train_config,
        "distributed_config": distributed_config,
        "checkpoint_config": checkpoint_config,
        "logging_config": logging_config,
        "tuner_config": tuner_config,
        "generation_config": generation_config,
        "rollout_config": rollout_config,
        "rl_config": rl_config,
        "reward_config": reward_config,
        "quantize_config": quantize_config,
        "megatron_config": megatron_config,
        "moe_config": moe_config,
    }


def run_rl_configs(configs: Dict[str, Any]) -> List[dict]:
    """Process, validate, bootstrap, and execute an already parsed RLHF Config set."""
    from swift.dev.config import DISTILL_RL_TYPES, POLICY_RL_TYPES, PREFERENCE_RL_TYPES, process_and_validate_configs

    rl_type = configs["rl_config"].rl_type

    def infer_dataset_self_teacher():
        if rl_type in POLICY_RL_TYPES and not configs["rl_config"].teacher_model:
            from swift.dev.recipe.utils import load_prompt_rows

            prompt_rows = load_prompt_rows(configs["dataset_config"])
            columns = set(getattr(prompt_rows, 'column_names', ()) or ())
            if {'teacher_prompt', 'teacher_images'}.intersection(columns):
                configs["rl_config"]._teacher_dynamic_self = True

    process_and_validate_configs(configs, before_validate=infer_dataset_self_teacher)
    # One entry per family; GRPO/PPO/REAL share run_policy.
    if rl_type in POLICY_RL_TYPES:
        from swift.dev.recipe.configs import RecipeConfigs
        from swift.dev.recipe.policy import run_policy

        return run_policy(
            RecipeConfigs(
                model=configs["model_config"],
                template=configs["template_config"],
                dataset=configs["dataset_config"],
                train=configs["train_config"],
                distributed=configs["distributed_config"],
                checkpoint=configs["checkpoint_config"],
                tuner=configs["tuner_config"],
                logging=configs["logging_config"],
                quantize=configs["quantize_config"],
                megatron=configs["megatron_config"],
                moe=configs["moe_config"],
                rl=configs["rl_config"],
                reward=configs["reward_config"],
                rollout=configs["rollout_config"],
                generation=configs["generation_config"],
            ),
            output_dir=configs["checkpoint_config"].output_dir,
        )
    if rl_type in DISTILL_RL_TYPES:
        from swift.dev.recipe.distill import run_distill as run
    elif rl_type == "rft":
        from swift.dev.recipe.rft import run_rft as run
    elif rl_type in PREFERENCE_RL_TYPES:
        # The offline RLHF family takes no rollout/generation configs.
        from swift.dev.recipe.rlhf import run_dpo as run

        return run(
            configs["model_config"],
            configs["template_config"],
            configs["dataset_config"],
            configs["train_config"],
            configs["distributed_config"],
            configs["checkpoint_config"],
            configs["rl_config"],
            reward_config=configs["reward_config"],
            tuner_config=configs["tuner_config"],
            logging_config=configs["logging_config"],
            quantize_config=configs["quantize_config"],
            megatron_config=configs["megatron_config"],
            moe_config=configs["moe_config"],
            output_dir=configs["checkpoint_config"].output_dir,
        )
    else:
        raise ValueError(
            f"--rl_type {rl_type!r} has no recipe. Supported: grpo / ppo / real, rft, the "
            "distillation family gkd, and the offline RLHF family "
            "dpo / kto / cpo / orpo / simpo / rm."
        )
    # The online family entries (distill / rft) share one positional shape.
    return run(
        configs["model_config"],
        configs["template_config"],
        configs["dataset_config"],
        configs["train_config"],
        configs["distributed_config"],
        configs["checkpoint_config"],
        configs["rollout_config"],
        configs["rl_config"],
        reward_config=configs["reward_config"],
        tuner_config=configs["tuner_config"],
        generation_config=configs["generation_config"],
        logging_config=configs["logging_config"],
        quantize_config=configs["quantize_config"],
        megatron_config=configs["megatron_config"],
        moe_config=configs["moe_config"],
        output_dir=configs["checkpoint_config"].output_dir,
    )


def rl_main(argv: Optional[List[str]] = None) -> List[dict]:
    return run_rl_configs(parse_rl_configs(argv))


if __name__ == "__main__":
    rl_main()
