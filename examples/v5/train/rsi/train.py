# Copyright (c) ModelScope Contributors. All rights reserved.
"""The RSI research loop as typed Config objects -- the same knob values as train.sh.

Unlike the sft example there is no training loop to hand-write: the recipe IS an agentic
research loop. The active checkpoint is the researcher -- it reads the run's contracts
(swift/dev/recipe/rsi/contracts.txt), writes audit scripts / review / plan / spec JSON into
the run workspace, submits harness plans (analysis -> review -> prepare -> SFT -> one
independent-dev eval per saved candidate -> select -> adopt), and the loop adopts only what
three receipts re-verify. After each adoption the controller scores the adopted checkpoint
on the frozen test set (the panel) and the engine restarts on the new weights.

The harness ships on twinkle's #443 branch, so a checkout of that branch's src must be named
via RSI_HARNESS_TWINKLE_ROOT -- see train.sh. Resume: rerun the same command; the committed
lineage (selections/) is authoritative, so the run continues from the adopted checkpoint, and
a STOP_REQUESTED file in the output dir ends the run cleanly between turns.
"""
from pathlib import Path

from swift.dev.config import (CheckpointConfig, DistributedConfig, LoggingConfig, ModelConfig, QuantizeConfig,
                              TemplateConfig, TrainConfig)
from swift.dev.recipe.rsi import RsiConfig
from swift.dev.recipe.rsi.run_rsi import run_rsi

# Anchor the frozen pool and held-out sets to this file: the loop resolves dataset paths
# relative to the process cwd, so a run launched from anywhere else would otherwise not find
# train_pool.jsonl / dev_mixed.jsonl / test_mixed.jsonl.
_HERE = Path(__file__).resolve().parent


def build_configs() -> dict:
    """The run as typed Config objects -- the same knob values as train.sh."""
    return {
        # The checkpoint the loop starts from; generation 0's researcher reads the contracts
        # and audits before anything trains.
        'model_config':
        ModelConfig(attn_impl='flash_attention_2', model='Qwen/Qwen3.5-4B'),
        # Encoding contract: max_length caps each encoded row (training and eval alike);
        # enable_thinking=False keeps thinking-first checkpoints inside the generation budgets.
        'template_config':
        TemplateConfig(enable_thinking=False, max_length=2048),
        # Deliberately absent: run_rsi takes no dataset Config. Training data comes from the
        # frozen pool the researcher's prepare step reshapes; dev scores every candidate for
        # selection, test is only the controller's post-adoption panel.
        # Optimization knobs threaded into the researcher's SFT spec; full-parameter training.
        'train_config':
        TrainConfig(num_train_epochs=2, gradient_accumulation_steps=2, learning_rate=1e-5),
        # ray mode (the default): the loop's GPU steps run run_sft/run_infer, whose actors run
        # on Ray. rsi_gpu_slots is the accelerator budget every GPU step claims whole -- the
        # plan's GPU steps sit on one dependency chain and never share cards. The research
        # engine's cards are separate (rsi_cuda_visible_devices); on a one-card box leave it
        # unset and lower rsi_gpu_memory_utilization so the engine and the steps can share.
        'distributed_config':
        DistributedConfig(parallel_spec='dp1'),
        'checkpoint_config':
        CheckpointConfig(output_dir='output'),
        'logging_config':
        LoggingConfig(),
        'quantize_config':
        QuantizeConfig(),
        # Loop knobs: the frozen training pool ({"messages", "source"} rows), the held-out sets
        # ({"capability", "question", "answer"} rows), the ceilings, and one accelerator per
        # GPU step. dev/test mix three capabilities so a pool action that helps one cannot
        # hide a regression in another.
        # The prepare stage's inner harness is pluggable: without rsi_cockpit the researcher
        # scripts the pool itself (this example). rsi_cockpit='agent' hands the stage to the
        # cockpit launcher: 'api'-mode tasks author rows through an OpenAI-compatible endpoint
        # (pair rsi_data_api_base/model and export RSI_DATA_API_KEY -- the key lives only in
        # the environment, never in any run file), while 'self'-mode tasks re-stamp rows
        # prepared beforehand and need no API. A dotted 'pkg.mod:func' points at a custom
        # run_cockpit(task, run_root) implementation -- the extension point for shapes the
        # builtin does not model, e.g. offering the agent a list of candidate data sources.
        'rsi_config':
        RsiConfig(
            rsi_max_generations=3,
            rsi_max_turns=200,
            rsi_train_pool=[str(_HERE / 'train_pool.jsonl')],
            rsi_dev_dataset=[str(_HERE / 'dev_mixed.jsonl')],
            rsi_test_dataset=[str(_HERE / 'test_mixed.jsonl')],
            rsi_gpu_slots=1,
            rsi_test_every_generation=True,
        ),
    }


def main() -> None:
    cfg = build_configs()
    lineage = run_rsi(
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
    for entry in lineage:
        print(f"generation {entry['parent'][:24]}.. -> {entry['checkpoint'][:24]}.. "
              f"({entry['optimizer_updates']} optimizer updates)")
    if not lineage:
        print('no adoption recorded: the run stopped before a candidate was selected')


if __name__ == '__main__':
    main()
