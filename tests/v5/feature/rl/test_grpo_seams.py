# Copyright (c) ModelScope Contributors. All rights reserved.
import importlib
import json
import pytest


def _chord_module():
    return importlib.import_module('swift.dev.recipe.chord')


class TestMessagesWithTokenIds:

    ENCODED = {'labels': [-100, 10, 11, -100, 12, 13, -100]}

    #: turn_token_spans unrolls the output-order labels -> trainable runs [10,11] and [12,13] ->
    #: response spans (0,2),(2,4) over the flat response ids.

    def test_spans_map_to_assistant_turns_newest_to_newest(self):
        """Each assistant turn's content becomes its exact sampled ids ({token_ids, loss_scale});
        the OLDEST turn gets the FIRST span; non-assistant messages pass through untouched."""
        from twinkle.processor.trajectory import _messages_with_token_ids

        messages = [
            {
                'role': 'user',
                'content': 'q1'
            },
            {
                'role': 'assistant',
                'content': 't1'
            },
            {
                'role': 'user',
                'content': 'q2'
            },
            {
                'role': 'assistant',
                'content': 't2'
            },
        ]
        out = _messages_with_token_ids(messages, [101, 102, 103, 104], self.ENCODED)
        assert out[0] == {'role': 'user', 'content': 'q1'}  # untouched
        assert out[2] == {'role': 'user', 'content': 'q2'}
        assert out[1]['content'] == {'token_ids': [101, 102], 'loss_scale': [1, 1]}  # oldest turn
        assert out[3]['content'] == {'token_ids': [103, 104], 'loss_scale': [1, 1]}  # newest turn

    def test_run_count_mismatch_is_a_hard_error(self):
        """More trainable token runs than assistant turns must raise, never silently mis-assign ids."""
        from twinkle.processor.trajectory import _messages_with_token_ids

        messages = [{'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': 'a'}]
        with pytest.raises(RuntimeError, match='trainable token runs'):
            _messages_with_token_ids(messages, [101, 102, 103, 104], self.ENCODED)  # 2 runs, 1 turn


class TestBuildChordLoader:

    def test_empty_chord_dataset_is_refused(self):
        """build_chord_loader refuses an empty expert set; the recipe guards the call on
        rl.chord_sft_dataset (run_policy: ``... if rl.chord_sft_dataset else None``), so no loader
        and no expert features are built when the knob is unset."""
        from swift.dev.config import DatasetConfig, RLConfig

        rl = RLConfig(rl_type='grpo')
        with pytest.raises(ValueError, match='chord_sft_dataset produced no rows'):
            _chord_module().build_chord_loader(DatasetConfig(dataset=['/tmp/x.jsonl']), rl, None)

    def test_chord_loader_encodes_rows_once(self, tmp_path):
        """Expert rows load through the REAL dataset path (load_prompt_only_rows ->
        swift.dev.dataset.load_dataset) and encode via the template at draw time."""
        from swift.dev.config import DatasetConfig, RLConfig

        path = tmp_path / 'chord.jsonl'
        path.write_text(json.dumps({'messages': [{'role': 'user', 'content': 'hi'}]}) + '\n', encoding='utf-8')

        class _StubTemplate:

            def encode(self, row, return_length=False):
                return {'input_ids': [1, 2], 'labels': [-100, 2]}

        rl = RLConfig(rl_type='grpo', chord_sft_dataset=[str(path)])
        loader = _chord_module().build_chord_loader(DatasetConfig(dataset=[str(path)]), rl, _StubTemplate())
        assert loader.next_batch(1) == [{'input_ids': [1, 2], 'labels': [-100, 2]}]
