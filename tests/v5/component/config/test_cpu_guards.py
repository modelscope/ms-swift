# Copyright (c) ModelScope Contributors. All rights reserved.
"""CPU guards as PR-tier cases: the import/rename guard, the RL CLI family routing +
score-centering gates, the RL examples parse, and the stale-reference scan over ``tests/v5``.
"""
import importlib
import pytest
import re
import shlex
from pathlib import Path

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
    """The post-refactor entry points import, the renamed-away modules do not come back, and no
    module under ``swift/dev`` references the pre-rename package names."""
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


@pytest.mark.parametrize('rl_type', sorted(POLICY_RL_TYPES | DISTILL_RL_TYPES | PREFERENCE_RL_TYPES | {'rft'}))
def test_every_rl_type_routes_to_its_family(rl_type):
    """``--rl_type X`` parses to an ``rl_config`` of that type for every registered family member;
    an unrouted type would fall into the generic branch and die inside a recipe."""
    configs = parse_rl_configs(['--rlhf_type', rl_type, '--model', 'm', '--load_args', 'false'])
    assert configs['rl_config'].rl_type == rl_type


@pytest.mark.parametrize(
    ('rl', 'train', 'rollout', 'refused'),
    [
        (RLConfig(), None, None, None),
        (RLConfig(score_centering=True, loss_type=['gpg']), None, None, None),
        (RLConfig(score_centering=True, loss_type=['grpo']), None, None, 'requires loss_type=gpg'),
        (RLConfig(score_centering=True, loss_type=['gpg'],
                  rollout_importance_sampling_mode='token_mask'), None, None, 'rollout importance sampling'),
        (RLConfig(score_centering=True, loss_type=['gpg'],
                  score_centering_top_k=0), None, None, 'score_centering_top_k'),
        (RLConfig(score_centering=True, loss_type=['gpg'],
                  score_centering_top_k=21), None, None, 'score_centering_top_k'),
        (RLConfig(score_centering=True, loss_type=['gpg']), None, RolloutConfig(rollout_sampler='sglang'), None),
        (RLConfig(score_centering=True, loss_type=['gpg'
                                                   ]), TrainConfig(use_liger_kernel=True), None, 'use_liger_kernel'),
    ],
)
def test_score_centering_gates(rl, train, rollout, refused):
    """``_check_score_centering`` refuses every combination the score-centering loss cannot run
    on, each refusal naming ITS gate (the ``match`` is the gate's own text)."""
    from swift.dev.config.validate import _check_score_centering

    if refused:
        with pytest.raises(ValueError, match=refused):
            _check_score_centering(rl, train or TrainConfig(), rollout or RolloutConfig())
    else:
        _check_score_centering(rl, train or TrainConfig(), rollout or RolloutConfig())


def test_every_rl_example_parses_through_the_cli():
    """Every ``swift rl`` line in ``examples/v5/rl/**/*.sh`` parses with the current CLI;
    ``--load_args false`` is appended where absent so the parse never reaches the hub."""
    failures, parsed = [], 0
    for script in sorted((ROOT / 'examples' / 'v5' / 'rl').rglob('*.sh')):
        text = script.read_text(encoding='utf-8')
        # A configurable example passes a shell variable (e.g. --harness_timeout "$HARNESS_TIMEOUT")
        # or a command substitution (e.g. --sandbox_rewards "$(basename "$RM_ADAPTER")"); expand the
        # declared default and stand in a literal for runtime substitutions so the CLI parse sees values.
        defaults = dict(re.findall(r'(\w+)=\$\{\1:-([^}]*)\}', text))
        defaults = {name: ('placeholder' if '$(' in value else value) for name, value in defaults.items()}
        for line in text.replace('\\\n', ' ').split('\n'):
            stripped = line.strip()
            if 'swift rl ' not in stripped or stripped.startswith('#'):
                continue
            stripped = re.sub(r'\$\([^)]*\)', 'placeholder', stripped)
            for name, value in defaults.items():
                stripped = stripped.replace(f'${{{name}}}', value).replace(f'${name}', value)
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
    """No stale renamed-away recipe references in ``tests/v5``: such an import errors at
    collection, going dark while the suite stays green on whatever still imports."""
    stale = []
    for path in (ROOT / 'tests' / 'v5').rglob('*.py'):
        if path == Path(__file__).resolve():
            continue  # this file names the stale spellings in its own pattern
        for lineno, line in enumerate(path.read_text(encoding='utf-8', errors='replace').split('\n'), 1):
            if STALE_REFERENCE.search(line):
                stale.append(f'{path.relative_to(ROOT)}:{lineno}')
    assert not stale, stale
