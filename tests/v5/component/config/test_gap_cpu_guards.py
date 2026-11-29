# Copyright (c) ModelScope Contributors. All rights reserved.
"""The CPU guards of ``swift5-regression-exps/gap_20261129/scripts`` as PR-tier cases.

They used to run only when someone remembered ``run_cpu_guards.sh``; here they run with every PR:
the import / rename guard, the RL CLI family routing + score-centering gates, the RL examples parse, and
the stale-reference scan over ``tests/v5``.
"""
import importlib
import re
import shlex
from pathlib import Path

import pytest

from swift.dev.cli.rl import parse_rl_configs
from swift.dev.config import (DISTILL_RL_TYPES, POLICY_RL_TYPES, PREFERENCE_RL_TYPES, RLConfig, RolloutConfig,
                              TrainConfig)

ROOT = Path(__file__).resolve().parents[4]

REQUIRED_MODULES = (
    'swift.dev.cli.rl',
    'swift.dev.recipe.policy.run_policy',
    'swift.dev.recipe.policy.assembly',
    'swift.dev.recipe.offline',
    'swift.dev.recipe.online',
    'swift.dev.recipe.configs',
    'swift.dev.recipe.resources',
    'swift.dev.recipe.preparation',
)
REMOVED_MODULES = ('swift.dev.recipe.grpo', 'swift.dev.recipe.ppo', 'swift.dev.recipe.sft.assembly')
OLD_PACKAGES = ('swift.dev.builders', 'swift.dev.rewards', 'swift.dev.metrics', 'swift.dev.weight_sync')


def test_recipe_modules_after_the_rename():
    """import_guard: the post-refactor entry points import, the renamed-away modules do not come back, and no
    module under ``swift/dev`` references the pre-rename package names.

    Kills: a removed module resurrected (two entry points for one recipe); a required one broken at import.
    Reverse: create ``swift/dev/recipe/grpo/__init__.py`` -> red.
    """
    broken = []
    for name in REQUIRED_MODULES:
        try:
            importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 -- the import error is the finding
            broken.append(f'{name}: {type(exc).__name__}: {exc}')
    assert not broken, broken
    for name in REMOVED_MODULES:
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(name)
    stale = []
    for path in (ROOT / 'swift' / 'dev').rglob('*.py'):
        text = path.read_text(encoding='utf-8', errors='replace')
        stale += [f'{path.relative_to(ROOT)}: {package}' for package in OLD_PACKAGES if package in text]
    assert not stale, stale


@pytest.mark.parametrize(
    'rl_type', sorted(POLICY_RL_TYPES | DISTILL_RL_TYPES | PREFERENCE_RL_TYPES | {'rft'}))
def test_every_rl_type_routes_to_its_family(rl_type):
    """cli_family_guard: ``--rl_type X`` parses to an ``rl_config`` of that type on every registered family
    member; an unrouted type would fall into the generic branch and die inside a recipe.

    Kills: a family member missing from ``parse_rl_configs``'s classification. Reverse: drop ``real`` from
    ``POLICY_RL_TYPES`` -> the ``real`` row routes nowhere.
    """
    configs = parse_rl_configs(['--rlhf_type', rl_type, '--model', 'm', '--load_args', 'false'])
    assert configs['rl_config'].rl_type == rl_type


@pytest.mark.parametrize(
    ('rl', 'train', 'rollout', 'refused'),
    [
        (RLConfig(), None, None, None),
        (RLConfig(score_centering=True, loss_type=['gpg']), None, None, None),
        (RLConfig(score_centering=True, loss_type=['grpo']), None, None, 'requires loss_type=gpg'),
        (RLConfig(score_centering=True, loss_type=['gpg'], rollout_importance_sampling_mode='token_mask'),
         None, None, 'rollout importance sampling'),
        (RLConfig(score_centering=True, loss_type=['gpg'], score_centering_top_k=0), None, None, 'score_centering_top_k'),
        (RLConfig(score_centering=True, loss_type=['gpg'], score_centering_top_k=21), None, None, 'score_centering_top_k'),
        (RLConfig(score_centering=True, loss_type=['gpg']), None, RolloutConfig(rollout_sampler='sglang'), 'requires the vLLM sampler'),
        (RLConfig(score_centering=True, loss_type=['gpg']), TrainConfig(use_liger_kernel=True), None, 'use_liger_kernel'),
    ],
)
def test_score_centering_gates(rl, train, rollout, refused):
    """P07: ``_check_score_centering`` refuses every combination the score-centering loss cannot run on (the
    matrix is the one ``cli_family_guard.py`` carried), each refusal naming ITS gate.

    Kills: a gate dropped (a run starts and fails inside the loss), the default / legal rows refused, or a
    row refused by the wrong gate (the ``match`` is the gate's own text).
    """
    from swift.dev.config.validate import _check_score_centering

    if refused:
        with pytest.raises(ValueError, match=refused):
            _check_score_centering(rl, train or TrainConfig(), rollout or RolloutConfig())
    else:
        _check_score_centering(rl, train or TrainConfig(), rollout or RolloutConfig())


def test_every_rl_example_parses_through_the_cli():
    """cli_surface_guard: every ``swift rl`` line in ``examples/v5/rl/**/*.sh`` parses with the current CLI. A
    removed or renamed flag makes the example die at argv parsing, before any training logic.

    Kills: an example carrying a flag the parser refuses. Reverse: add ``--use_vllm true`` to grpo.sh -> red.
    ``--load_args false`` is appended where absent so the parse never reaches the hub.
    """
    failures, parsed = [], 0
    for script in sorted((ROOT / 'examples' / 'v5' / 'rl').rglob('*.sh')):
        for line in script.read_text(encoding='utf-8').replace('\\\n', ' ').split('\n'):
            stripped = line.strip()
            if 'swift rl ' not in stripped or stripped.startswith('#'):
                continue
            argv = shlex.split(stripped[stripped.index('swift rl '):].replace('\\', ' '))
            argv = argv[argv.index('rl') + 1:]
            if '--load_args' not in argv:
                argv += ['--load_args', 'false']
            try:
                configs = parse_rl_configs(argv)
                assert configs['rl_config'] is not None, 'no rl_config'
                parsed += 1
            except Exception as exc:  # noqa: BLE001 -- the parser error is the finding
                failures.append(f'{script.relative_to(ROOT)}: {type(exc).__name__}: {str(exc)[:160]}')
    assert parsed >= 17, parsed  # the guard lost its subject if the examples went away
    assert not failures, failures


#: tests/v5 must name recipes by their current entry points only.
STALE_REFERENCE = re.compile(
    r'swift\.dev\.recipe\.(?:grpo|ppo)\.(?:assembly|run_grpo|run_ppo)|swift\.dev\.recipe\.sft\.assembly'
    r'|recipe\.(?:grpo|ppo)\b|run_grpo\b|run_ppo\b|sft\.assembly\b')


def test_tests_reference_no_removed_recipe_entry():
    """ut_reference_guard: a test importing a renamed-away recipe module errors at collection -- a whole file
    goes dark while the suite stays green on whatever still imports.

    Kills: a stale ``swift.dev.recipe.grpo.*`` / ``run_grpo`` reference reintroduced into ``tests/v5``.
    """
    stale = []
    for path in (ROOT / 'tests' / 'v5').rglob('*.py'):
        if path == Path(__file__).resolve():
            continue  # this file names the stale spellings in its own pattern
        for lineno, line in enumerate(path.read_text(encoding='utf-8', errors='replace').split('\n'), 1):
            if STALE_REFERENCE.search(line):
                stale.append(f'{path.relative_to(ROOT)}:{lineno}')
    assert not stale, stale
