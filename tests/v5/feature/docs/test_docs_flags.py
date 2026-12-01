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
_REMOVAL_NOTE = re.compile(
    r'已移除|被移除|已退役|退役|已删除|被删除|不再支持|不再提供|已废弃|废弃'
    r'|[Rr]emoved|[Rr]etired|[Dd]eprecated|no longer|there is no')
#: A migration note names the old spelling as a quoted token (``` `--use_vllm true` ```), never as a
#: bare command-line argument. Only the quoted mentions are exempt; a bare flag on the same line is
#: still being taught and must be reported.
_QUOTED = re.compile(r'`[^`]*`')


def _offenders_in_line(line: str):
    """Retired spellings this line TEACHES (as opposed to names in a removal note)."""
    if _REMOVAL_NOTE.search(line):
        line = _QUOTED.sub('', line)
    return [retired for retired in RETIRED if retired in line]


def _pages():  # skip migration.mdx: it lists the old names next to their replacements by design
    pages = [p for p in (ROOT / 'docs' / 'v5').rglob('*.mdx') if p.name != 'migration.mdx']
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
            for retired in _offenders_in_line(line):
                offenders.append(f'{page.relative_to(ROOT)}:{lineno}: {retired}')
    assert not offenders, offenders


def test_removal_note_vocabulary_does_not_hide_a_taught_flag():
    """The note vocabulary must cover the Chinese phrasings real migration notes use, AND a note must
    not become a blanket exemption for the whole line.

    Kills: (a) a legitimate note worded 「被移除」/「已退役」/「已删除」/「不再支持」 reported as an
    offender; (b) the opposite failure -- a line that says something was removed while ALSO teaching a
    live v4 flag slipping through because the note exempted the entire line.
    Reverse: drop a synonym from ``_REMOVAL_NOTE`` -> (a) red; exempt the whole line again -> (b) red.
    """
    for note in ('已移除', '被移除', '已退役', '已删除', '不再支持', '已废弃', 'removed', 'retired', 'no longer'):
        line = f'> 迁移说明：`--use_vllm true`→`--rollout_sampler vllm`，`--vllm_mode` {note}。'
        assert not _offenders_in_line(line), (note, line)

    # Same note, but a BARE retired flag is still being taught on that line.
    taught = '> `--vllm_mode` 已移除；示例：swift rollout --use_vllm true'
    assert _offenders_in_line(taught) == ['--use_vllm'], taught
    # And with no note at all, both bare flags are reported.
    assert _offenders_in_line('swift rollout --use_vllm true --vllm_mode colocate') == ['--use_vllm', '--vllm_mode']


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
