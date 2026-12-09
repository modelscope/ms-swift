# Copyright (c) ModelScope Contributors. All rights reserved.
from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, GenerationConfig, LoggingConfig,
                              ModelConfig, RewardConfig, RLConfig, RolloutConfig, TemplateConfig, TrainConfig,
                              TunerConfig)
from swift.dev.recipe.configs import RecipeConfigs
from swift.dev.recipe.distill import run_gkd

OUTPUT_DIR = 'output/gkd'


def build_configs() -> RecipeConfigs:
    """Full-vocab GKD with a separate frozen model teacher."""
    return RecipeConfigs(
        model=ModelConfig(
            model='Qwen/Qwen3.5-4B', task_type='causal_lm', torch_dtype='bfloat16', attn_impl='flash_attention_2'),
        template=TemplateConfig(template='qwen3_5', max_length=8192),
        dataset=DatasetConfig(dataset=['AI-ModelScope/alpaca-gpt4-data-zh#5000']),
        train=TrainConfig(
            num_train_epochs=1,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=1,
            learning_rate=2e-5,
            warmup_ratio=0.05,
            gradient_checkpointing=True,
        ),
        distributed=DistributedConfig(mode='ray', backend='hf', parallel_spec='dp2'),
        checkpoint=CheckpointConfig(
            output_dir=OUTPUT_DIR, add_version=False, save_steps=10, save_total_limit=2, save_only_model=True),
        tuner=TunerConfig(tuner='lora', lora_rank=8, lora_alpha=32, target_modules=['all-linear']),
        logging=LoggingConfig(report_to=['tensorboard'], logging_steps=1),
        rl=RLConfig(
            rl_type='gkd',
            teacher_model=['Qwen/Qwen3.5-9B'],
            teacher_backend='model',
            lmbda=0.5,
            beta=0.5,
            num_generations=1,
            max_completion_length=2048,
        ),
        generation=GenerationConfig(temperature=1.0),
        rollout=RolloutConfig(sampler_mode='colocate', rollout_sampler='vllm', vllm_gpu_memory_utilization=0.5),
        reward=RewardConfig(),
    )


def main() -> None:
    configs = build_configs()
    run_gkd(
        configs.model,
        configs.template,
        configs.dataset,
        configs.train,
        configs.distributed,
        configs.checkpoint,
        configs.rollout,
        configs.rl,
        reward_config=configs.reward,
        tuner_config=configs.tuner,
        generation_config=configs.generation,
        logging_config=configs.logging,
        output_dir=OUTPUT_DIR,
    )


if __name__ == '__main__':
    main()
