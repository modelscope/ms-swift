# Copyright (c) ModelScope Contributors. All rights reserved.
"""Dataset one-string syntax: ``hf://org/name:sub#N`` and friends. Pure CPU, hand-computed
expectations; existing paths must win over the split characters.
"""
import os
import pytest

from swift.dev.dataset.loader.base import DatasetLoader


@pytest.mark.parametrize(
    'entry,expected',
    [
        ('hf://org/name:sub1/sub2#500', ('org/name', ['sub1', 'sub2'], 500, True, None)),
        ('hf://org/name@v1.0:sub1/sub2#500', ('org/name', ['sub1', 'sub2'], 500, True, 'v1.0')),
        ('ms://org/name@feature/v2#10', ('org/name', [], 10, False, 'feature/v2')),
        ('ms://org/name#10', ('org/name', [], 10, False, None)),
        ('HF://Org/Name', ('Org/Name', [], None, True, None)),
        ('org/name@master', ('org/name', [], None, None, 'master')),
        ('org/name@', ('org/name', [], None, None, None)),
        ('@v1', ('@v1', [], None, None, None)),
        ('org/name:sub', ('org/name', ['sub'], None, None, None)),
        ('org/name', ('org/name', [], None, None, None)),
        ('id:', ('id', [], None, None, None)),
        ('id#0', ('id', [], 0, None, None)),
        ('hf://org/name:sub#1e3', ('org/name', ['sub#1e3'], None, True, None)),  # not digits -> stays in subset
        ('id#-5', ('id#-5', [], None, None, None)),
        ('/nonexistent/user@corp/data.jsonl', ('/nonexistent/user@corp/data.jsonl', [], None, None, None)),
        ('s3://bucket/user@corp/data.jsonl#5', ('s3://bucket/user@corp/data.jsonl', [], 5, None, None)),
    ])
def test_parse_dataset_syntax_matrix(entry, expected):
    assert DatasetLoader.parse_dataset_syntax(entry) == expected


def test_parse_dataset_syntax_unknown_hub_prefix_is_refused():
    with pytest.raises(ValueError, match='Unknown hub prefix'):
        DatasetLoader.parse_dataset_syntax('ftp://x/y')


def test_parse_dataset_syntax_existing_path_wins_over_split_characters(tmp_path):
    p = tmp_path / 'weird@rev:name#3.jsonl'
    p.write_text('{}\n')
    assert DatasetLoader.parse_dataset_syntax(str(p)) == (str(p), [], None, None, None)


def test_parse_dataset_syntax_budget_then_path_recheck(tmp_path):
    p = tmp_path / 'user@corp.jsonl'
    p.write_text('{}\n')
    assert DatasetLoader.parse_dataset_syntax(f'{p}#5') == (str(p), [], 5, None, None)


@pytest.mark.parametrize(
    'entry,expected',
    [
        ('id#500', ('id', 500)),
        ('id#1e3', ('id#1e3', None)),
        ('id#-5', ('id#-5', None)),
        ('id#', ('id#', None)),
        ('id', ('id', None)),
        ('a#b#7', ('a#b', 7)),  # rpartition: only the last #N is the budget
    ])
def test_split_sample_count(entry, expected):
    assert DatasetLoader.split_sample_count(entry) == expected
