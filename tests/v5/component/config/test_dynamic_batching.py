# Copyright (c) ModelScope Contributors. All rights reserved.

"""GRPO dynamic batching keeps its settings in TrainConfig and refuses unconnected paths."""

import pytest

from swift.dev.config import RLConfig, TrainConfig
from swift.dev.config.validate import _check_dynamic_batching


def test_grpo_dynamic_batching_cli_parameters():
    from swift.dev.cli.rl import parse_rl_configs

    configs = parse_rl_configs(
        [
            "--model",
            "unused",
            "--load_args",
            "false",
            "--dataset",
            "unused",
            "--rl_type",
            "grpo",
            "--dynamic_batching",
            "true",
            "--max_tokens_per_micro_batch",
            "4096",
            "--packing_algorithm",
            "kk",
        ]
    )
    config = configs["train_config"]
    assert config.dynamic_batching is True
    assert config.max_tokens_per_micro_batch == 4096 and config.packing_algorithm == "kk"
    _check_dynamic_batching(config, configs["rl_config"], False)


@pytest.mark.parametrize("budget", [None, 0, -1])
def test_dynamic_batching_requires_a_token_budget(budget):
    with pytest.raises(ValueError, match="max_tokens_per_micro_batch must be positive"):
        _check_dynamic_batching(
            TrainConfig(dynamic_batching=True, max_tokens_per_micro_batch=budget), RLConfig(rl_type="grpo"), False
        )


@pytest.mark.parametrize("rl_type", [None, "dpo", "gkd"])
def test_other_recipes_do_not_silently_accept_dynamic_batching(rl_type):
    # 7ba131edd unified grpo/ppo/real onto the shared policy update path; everything else is refused.
    with pytest.raises(ValueError, match="requires the shared policy update path"):
        _check_dynamic_batching(
            TrainConfig(dynamic_batching=True, max_tokens_per_micro_batch=4096),
            RLConfig(rl_type=rl_type) if rl_type else None,
            False,
        )


@pytest.mark.parametrize("rl_type", ["ppo", "real"])
def test_policy_recipes_accept_dynamic_batching(rl_type):
    # 7ba131edd: ppo joined grpo on the shared policy update path, so this gate now accepts it
    # (it used to raise "only to the GRPO recipe"). REAL passes this gate too; its fixed-micro-batch
    # group rule is enforced separately by _check_real_groups.
    _check_dynamic_batching(
        TrainConfig(dynamic_batching=True, max_tokens_per_micro_batch=4096), RLConfig(rl_type=rl_type), False
    )


def test_megatron_dynamic_batching_is_rejected():
    with pytest.raises(ValueError, match="Megatron uses a fixed micro-batch schedule"):
        _check_dynamic_batching(
            TrainConfig(dynamic_batching=True, max_tokens_per_micro_batch=4096), RLConfig(rl_type="grpo"), True
        )
