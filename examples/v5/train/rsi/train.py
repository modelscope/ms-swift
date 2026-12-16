# Copyright (c) ModelScope Contributors. All rights reserved.
"""The RSI loop as typed Config objects -- the same knob values as train.sh.

Unlike the sft example there is no training loop to hand-write: the loop IS the recipe, and
``run_rsi`` composes the existing recipes in-process -- ``run_infer`` to propose problems and to
score the frozen dev set, ``run_sft`` to train each round's verified problems into the next
candidate checkpoint."""
from pathlib import Path

from swift.dev.config import (CheckpointConfig, DistributedConfig, LoggingConfig, ModelConfig, QuantizeConfig,
                              TemplateConfig, TrainConfig)
from swift.dev.recipe.rsi import RsiConfig
from swift.dev.recipe.rsi.run_rsi import run_rsi

# Anchor the frozen held-out sets to this file: the loop resolves dataset paths relative to the
# process cwd, so a run launched from anywhere else would otherwise not find dev/test_math.jsonl.
_HERE = Path(__file__).resolve().parent


def build_configs() -> dict:
    """The run as typed Config objects -- the same knob values as train.sh."""
    return {
        # The checkpoint the loop starts from; round 0 scores it on the frozen dev set.
        'model_config':
        ModelConfig(attn_impl='flash_attention_2', model='Qwen/Qwen3.5-4B'),
        # Encoding contract: max_length caps each encoded row (proposals, training and eval alike);
        # enable_thinking=False keeps thinking-first checkpoints inside the generation budgets.
        'template_config':
        TemplateConfig(enable_thinking=False, max_length=2048),
        # Deliberately absent: run_rsi takes no dataset Config. Training data is authored each
        # round and kept only after the execution-based verifier recomputes every claim in it;
        # dev is scored every round for adoption, test only once at the end.
        # Optimization knobs threaded into the per-round run_sft; full-parameter training.
        'train_config':
        TrainConfig(num_train_epochs=2, gradient_accumulation_steps=2, learning_rate=1e-5),
        # ray mode (the default): run_rsi composes run_infer/run_sft, whose actors run on Ray.
        # parallel_spec pins every stage to ONE card (train.sh spells the same with
        # CUDA_VISIBLE_DEVICES=0).
        'distributed_config':
        DistributedConfig(parallel_spec='dp1'),
        'checkpoint_config':
        CheckpointConfig(output_dir='output'),
        'logging_config':
        LoggingConfig(),
        'quantize_config':
        QuantizeConfig(),
        # Loop knobs: 32 authored problems per round (8 per prompt at proposal temperature 0.9),
        # the frozen dev set that adoption must defend, an independent test set scored once after
        # the last round, and the ledger under output/rounds.jsonl.
        'rsi_config':
        RsiConfig(
            rsi_rounds=3,
            rsi_proposals=32,
            rsi_problems_per_prompt=8,
            rsi_proposal_temperature=0.9,
            rsi_dev_dataset=[str(_HERE / 'dev_math.jsonl')],
            rsi_test_dataset=[str(_HERE / 'test_math.jsonl')],
        ),
    }


def main() -> None:
    cfg = build_configs()
    summaries = run_rsi(
        cfg['model_config'],
        cfg['template_config'],
        cfg['train_config'],
        cfg['distributed_config'],
        cfg['checkpoint_config'],
        cfg['rsi_config'],
        logging_config=cfg['logging_config'],
        quantize_config=cfg['quantize_config'],
        output_dir=cfg['checkpoint_config'].output_dir,
    )
    for summary in summaries:
        print(f"round {summary['round']}: adopted={summary['adopted']} ({summary.get('reason', '')})")


if __name__ == '__main__':
    main()
