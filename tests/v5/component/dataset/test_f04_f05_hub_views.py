# Copyright (c) ModelScope Contributors. All rights reserved.
"""F04 (S15-2) + F05 (S15-1): default subsets take one view per hub subset; grpo keeps the solution.

F04: ``resolve_subsets([])`` must select the FIRST view of each hub subset (the primary one), not
concatenate every variant of the same rows. Expected deduped hub-subset counts: gsm8k 1, stsb 1,
hc3 2, hc3-zh 7. This is the pure-CPU contract; the real-hub consequence (gsm8k default row count ==
main view row count == 7473, not doubled; gsm8k:grpo still explicitly loadable) is measured against
the live hub in results/H/f_template_data/VERDICT.md.

F05: ``Gsm8kGRPOPreprocessor`` keeps the worked answer a second time as the reward reference in
``user_data['solution']``. The CPU fixture below (3 rows, recorded as a fixture) guards the contract;
the full real-hub run (modelscope/gsm8k:grpo, 7473 rows == independently counted source main rows,
every row carrying solution) is in VERDICT.md. Reverse control: restoring ``self.pick_response``
(nonexistent) drops every row -> 0 (measured).
"""

import json
import pytest

from swift.dev.dataset.loader.base import get_dataset_loader


@pytest.mark.parametrize("name,expected", [("gsm8k", 1), ("stsb", 1), ("hc3", 2), ("hc3-zh", 7)])
def test_default_subsets_take_one_view_per_hub_subset(name, expected):
    cls = get_dataset_loader(name)
    subsets = [s.subset for s in cls.resolve_subsets([])]
    assert len(subsets) == expected, f"{name}: expected {expected} hub subsets, got {subsets}"
    assert len(set(subsets)) == len(subsets), f"{name}: duplicate hub subset concatenated: {subsets}"


def test_gsm8k_grpo_view_still_explicitly_selectable():
    # The grpo sibling reads the SAME hub subset 'main' but must remain nameable explicitly.
    cls = get_dataset_loader("gsm8k")
    selected = cls.resolve_subsets(["grpo"])
    assert len(selected) == 1
    assert selected[0].subset == "main"
    assert selected[0].name == "grpo"


def test_gsm8k_grpo_preprocessor_keeps_the_reference_answer(tmp_path):
    from datasets import Dataset
    from twinkle.data_format.trajectory import user_data_get

    from swift.dev.dataset.loader.llm import Gsm8kGRPOPreprocessor

    rows = [
        {"query": "1+1?", "answer": "#### 2"},
        {"query": "2+3?", "answer": "#### 5"},
        {"query": "10-4?", "answer": "#### 6"},
    ]
    raw = Dataset.from_list(rows)
    out = Gsm8kGRPOPreprocessor()(raw, num_proc=1, load_from_cache_file=False)
    assert len(out) == len(rows)
    for row in out:
        solution = user_data_get(row.get("user_data"), "solution")
        assert solution is not None, "grpo row lost the reward reference 'solution'"
        assert row["messages"][-1]["role"] == "assistant"
        assert row["messages"][-1]["content"].strip() == str(solution).strip()
