# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import pytest

from swift.dev.dataset.loader.base import get_dataset_loader


@pytest.mark.parametrize('name,expected', [('gsm8k', 1), ('stsb', 1), ('hc3', 2), ('hc3-zh', 7)])
def test_default_subsets_take_one_view_per_hub_subset(name, expected):
    cls = get_dataset_loader(name)
    subsets = [s.subset for s in cls.resolve_subsets([])]
    assert len(subsets) == expected, f'{name}: expected {expected} hub subsets, got {subsets}'
    assert len(set(subsets)) == len(subsets), f'{name}: duplicate hub subset concatenated: {subsets}'


def test_gsm8k_grpo_view_still_explicitly_selectable():
    # The grpo sibling reads the SAME hub subset 'main' but must remain nameable explicitly.
    cls = get_dataset_loader('gsm8k')
    selected = cls.resolve_subsets(['grpo'])
    assert len(selected) == 1
    assert selected[0].subset == 'main'
    assert selected[0].name == 'grpo'


def test_gsm8k_grpo_preprocessor_keeps_the_reference_answer(tmp_path):
    from datasets import Dataset
    from twinkle.data_format.trajectory import user_data_get

    from swift.dev.dataset.loader.llm import Gsm8kGRPOPreprocessor

    rows = [
        {
            'query': '1+1?',
            'answer': '#### 2'
        },
        {
            'query': '2+3?',
            'answer': '#### 5'
        },
        {
            'query': '10-4?',
            'answer': '#### 6'
        },
    ]
    raw = Dataset.from_list(rows)
    out = Gsm8kGRPOPreprocessor()(raw, num_proc=1, load_from_cache_file=False)
    assert len(out) == len(rows)
    for row in out:
        solution = user_data_get(row.get('user_data'), 'solution')
        assert solution is not None, "grpo row lost the reward reference 'solution'"
        assert row['messages'][-1]['role'] == 'assistant'
        assert row['messages'][-1]['content'].strip() == str(solution).strip()
