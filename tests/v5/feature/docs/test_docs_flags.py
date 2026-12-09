# Copyright (c) ModelScope Contributors. All rights reserved.
import dataclasses
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]

#: Retired spellings. A line may still carry one when it says the flag was removed.
RETIRED = ('--enable_npu_model_patch', 'build_supervised_objects', '--use_vllm', '--vllm_mode',
           '--distill_temperature', '--sampling_temperature')
_REMOVAL_NOTE = re.compile(
    r'已移除|被移除|已退役|退役|已删除|被删除|不再支持|不再提供|已废弃|废弃'
    r'|[Rr]emoved|[Rr]etired|[Dd]eprecated|no longer|there is no')
#: In a removal note only quoted mentions of a retired spelling are exempt; a bare flag on the same
#: line is still being taught and must be reported.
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
    """No retired spelling may be shown as a live flag or API outside an explicit removal note."""
    offenders = []
    for page in _pages():
        for lineno, line in enumerate(page.read_text(encoding='utf-8').splitlines(), 1):
            for retired in _offenders_in_line(line):
                offenders.append(f'{page.relative_to(ROOT)}:{lineno}: {retired}')
    assert not offenders, offenders


def test_removal_note_vocabulary_does_not_hide_a_taught_flag():
    """The note vocabulary must cover real Chinese/English removal phrasings, and a note exempts only
    quoted tokens, never a bare taught flag on the same line."""
    for note in ('已移除', '被移除', '已退役', '已删除', '不再支持', '已废弃', 'removed', 'retired', 'no longer'):
        line = f'> 迁移说明：`--use_vllm true`→`--rollout_sampler vllm`，`--vllm_mode` {note}。'
        assert not _offenders_in_line(line), (note, line)

    # Same note, but a BARE retired flag is still being taught on that line.
    taught = '> `--vllm_mode` 已移除；示例：swift rollout --use_vllm true'
    assert _offenders_in_line(taught) == ['--use_vllm'], taught
    # And with no note at all, both bare flags are reported.
    assert _offenders_in_line('swift rollout --use_vllm true --vllm_mode colocate') == ['--use_vllm', '--vllm_mode']


def test_documented_replacements_exist_in_the_code():
    """Documented replacement names must be real Config fields / recipe entry points."""
    from swift.dev.config import GenerationConfig, RLConfig, RolloutConfig
    from swift.dev.recipe.configs import RecipeConfigs  # noqa: F401
    from swift.dev.recipe.offline import build_offline_objects  # noqa: F401

    rl_fields = {f.name for f in dataclasses.fields(RLConfig)}
    generation_fields = {f.name for f in dataclasses.fields(GenerationConfig)}
    rollout_fields = {f.name: f.default for f in dataclasses.fields(RolloutConfig)}
    assert 'distill_temperature' not in rl_fields and 'sampling_temperature' not in rl_fields
    assert 'temperature' in generation_fields
    assert rollout_fields['rollout_sampler'] == 'vllm'
    # ray-infra.md says the default placement is disaggregated: the field is unset (None) and the applied
    # placement follows it -- pin both halves of that sentence
    assert rollout_fields['sampler_mode'] is None
    from swift.dev.builder.streaming import effective_colocate

    assert effective_colocate(RolloutConfig(), None) is False
    assert effective_colocate(RolloutConfig(sampler_mode='colocate'), None) is True

    ray_infra = (ROOT / 'skills' / 'swift-usage' / 'ray-infra.md').read_text(encoding='utf-8')
    assert '--rollout_sampler' in ray_infra and '--sampler_mode disaggregated' in ray_infra
