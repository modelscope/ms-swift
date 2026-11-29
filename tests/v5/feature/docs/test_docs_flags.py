# Copyright (c) ModelScope Contributors. All rights reserved.
"""D01-1 / D01-2: the v5 docs and the usage skill teach flags that exist, and name what replaced the retired ones.

A doc that shows a removed flag is a command the reader pastes and gets refused for -- or worse, one that is
accepted and ignored. The full ``--flag``-to-Config-field audit over every ``docs/v5`` page is a fastcheck
entry; here are the two cheap halves: no retired spelling outside an explicit "this was removed" sentence,
and the documented replacements really exist in the code.
"""
import dataclasses
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]

#: Retired spellings. A line may still carry one when it says the flag was removed.
RETIRED = ('--enable_npu_model_patch', 'build_supervised_objects', '--use_vllm', '--vllm_mode')
_REMOVAL_NOTE = re.compile(r'已移除|[Rr]emoved|[Rr]etired|no longer|there is no')


#: Pages still carrying a v4 command block; each is rewritten together with its fastcheck entry (the AMD
#: page's `megatron rlhf` block needs a Megatron RL run to pin the v5 spelling against).
_KNOWN_V4_BLOCKS = ('platforms/amd-support.mdx', )


def _pages():  # skip migration.mdx: it lists the old names next to their replacements by design
    pages = [
        p for p in (ROOT / 'docs' / 'v5').rglob('*.mdx')
        if p.name != 'migration.mdx' and not p.relative_to(ROOT / 'docs' / 'v5').as_posix().endswith(_KNOWN_V4_BLOCKS)
    ]
    return pages + sorted((ROOT / 'skills' / 'swift-usage').glob('*.md'))


def test_v5_docs_do_not_teach_retired_flags():
    """D01-1: ``npu-support.mdx`` taught ``--enable_npu_model_patch`` (the patch is platform-detected now),
    ``mp-separation.mdx`` built its example on the deleted ``build_supervised_objects``, ``ray-infra.md``
    required ``--use_vllm true --vllm_mode colocate`` (now ``--rollout_sampler`` / ``--sampler_mode``).

    Kills: a retired spelling shown as a live flag or API. Reverse: put ``--use_vllm true`` back into
    ``ray-infra.md`` -> red.
    """
    offenders = []
    for page in _pages():
        for lineno, line in enumerate(page.read_text(encoding='utf-8').splitlines(), 1):
            if _REMOVAL_NOTE.search(line):
                continue
            for retired in RETIRED:
                if retired in line:
                    offenders.append(f'{page.relative_to(ROOT)}:{lineno}: {retired}')
    assert not offenders, offenders


def test_documented_replacements_exist_in_the_code():
    """D01-1 / D01-2: the names the docs now tell the reader to use must be real Config fields / recipe
    entry points, so the docs and the code cannot drift in the other direction either.

    Kills: a documented replacement renamed away. Reverse: rename ``rollout_sampler`` -> red.
    """
    from swift.dev.config import RLConfig, RolloutConfig
    from swift.dev.recipe.configs import RecipeConfigs  # noqa: F401
    from swift.dev.recipe.offline import build_offline_objects  # noqa: F401

    rl_fields = {f.name for f in dataclasses.fields(RLConfig)}
    rollout_fields = {f.name: f.default for f in dataclasses.fields(RolloutConfig)}
    assert 'distill_temperature' in rl_fields
    assert rollout_fields['rollout_sampler'] == 'vllm'
    # ray-infra.md says the default placement is disaggregated: the field is unset (None) and the applied
    # placement follows it -- pin both halves of that sentence
    assert rollout_fields['sampler_mode'] is None
    from swift.dev.builder.streaming import effective_colocate

    assert effective_colocate(RolloutConfig(), None) is False
    assert effective_colocate(RolloutConfig(sampler_mode='colocate'), None) is True

    ray_infra = (ROOT / 'skills' / 'swift-usage' / 'ray-infra.md').read_text(encoding='utf-8')
    assert '--rollout_sampler' in ray_infra and '--sampler_mode disaggregated' in ray_infra
