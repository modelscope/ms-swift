# Copyright (c) ModelScope Contributors. All rights reserved.
"""Controlled vocabulary for model / dataset ``tags`` (labels only, no code branches on them).

New tags must be added to :data:`CONTROLLED_TAGS` (canonical, lower-case); registration validates
against it.
"""
from typing import Sequence

# Canonical lower-case spellings, grouped by theme so a new tag lands next to its kin.
CONTROLLED_TAGS = frozenset({
    # modality / capability
    'audio',
    'bert',
    'caption',
    'caption-grounding',
    'coding',
    'docqa',
    'embedding',
    'grounding',
    'math',
    'multi-modal',
    'ner',
    'nl2sql',
    'ocr',
    'ocr-vqa',
    'omni',
    'poetry',
    'rerank',
    'reranker',
    'science',
    'similarity',
    'sql',
    'text-generation',
    'tts',
    'video',
    'vision',
    'vqa',
    # task / training paradigm
    'agent',
    'bench',
    'classification',
    'cot',
    'decision',
    'distill',
    'dpo',
    'em',
    'grpo',
    'hfrl',
    'kto',
    'multi-agent',
    'multi-domain',
    'multi-round',
    'multi-task',
    'multilabel',
    'o1',
    'orpo',
    'pairwise',
    'pretrain',
    'qa',
    'r1',
    'rl',
    'rlhf',
    'rlvr',
    'sft',
    'thinking',
    # typed-decision (System-1) model families -- datasets filter by the family they distil
    'jev',
    'clef',
    'omnijev',
    'kev',
    'laya',
    'startlux',
    # language / region
    'en',
    'multilingual',
    'zh',
    'zhihu',
    # domain / topic
    'character-dialogue',
    'financial',
    'general',
    'law',
    'long',
    'long-sequence',
    'medical',
    'novel',
    'play-ground',
    'poison-management',
    'quality',
    'role-play',
    'self-cognition',
    # provenance / marker
    'awq',
    'chat',
    'common',
    'gpt4',
    'human-annotated',
    'youtube',
    '🔥',
})


def validate_tags(tags: Sequence[str], *, context: str) -> None:
    """Fail loudly on any tag outside :data:`CONTROLLED_TAGS`.

    ``context`` names the offending family / dataset so the error points at the registration site.
    """
    unknown = [tag for tag in tags if tag not in CONTROLLED_TAGS]
    if unknown:
        raise ValueError(f'{context}: unknown tag(s) {sorted(unknown)}. Tags must come from the controlled '
                         'vocabulary in swift/dev/tags.py -- add a genuinely new concept there (canonical, '
                         'lower-case) rather than coining a spelling at the registration site.')
