# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import math
import pytest


def _row(completion, **extra):
    return {
        'messages': [{
            'role': 'user',
            'content': 'q'
        }, {
            'role': 'assistant',
            'content': completion
        }],
        **extra,
    }


THINK_OPEN, THINK_CLOSE = chr(60) + 'think' + chr(62), chr(60) + '/think' + chr(62)
#: The ReAct format the rule demands: a reasoning block, then ``Action:``, then ``Action Input:``.
REACT_GOOD = THINK_OPEN + 'reason here' + THINK_CLOSE + '\nAction: add\nAction Input: {"a": 1, "b": 2}'


class TestReActFormat:
    """The react-format rule rewards exactly the think-block + Action + Action Input shape."""

    def test_ground_truth_rows(self):
        from swift.dev.reward.rules import ReActFormat

        scores = ReActFormat()([
            _row(REACT_GOOD),
            _row('no tags, plain answer'),  # missing the whole structure
            _row(THINK_OPEN + 'only think' + THINK_CLOSE),  # think block but no Action
            _row('Action: add\nAction Input: {}'),  # Action without the think block
        ])
        assert scores == [1.0, 0.0, 0.0, 0.0]


class TestCosineReward:
    """Length-interpolated reward -- wrong answers rise from -0.5 (t=0) to 0 (t=T), correct
    answers from 0 to +0.5; the interpolation is the cosine curve, not linear."""

    def _args(self):
        from swift.dev.config import RewardConfig

        return RewardConfig(cosine_max_len=10)  # value knobs keep their defaults

    def test_wrong_answer_curve(self):
        from swift.dev.reward.rules import CosineReward

        rule = CosineReward(self._args())
        rows = [_row('x', response_token_ids=[1] * t) for t in (1, 5, 10)]  # no gold -> wrong
        oracle = [-0.5 + 0.5 * (1 - math.cos(t * math.pi / 10)) / 2 for t in (1, 5, 10)]
        assert rule(rows) == pytest.approx(oracle)  # [-0.4878, -0.25, 0.0]
        assert oracle[0] < -0.455  # the curve at t=1 sits BELOW linear (-0.45): cosine, not linear

    def test_correct_answer_curve_decays_from_one(self):
        """A correct answer starts at min_len_value_correct=1.0 (t=0) and decays to
        max_len_value_correct=0.5 at t=T -- short correct answers are worth more."""
        from swift.dev.reward.rules import CosineReward

        rule = CosineReward(self._args())
        rows = [_row('the answer is \\boxed{4}', solution='4', response_token_ids=[1] * t) for t in (1, 10)]
        oracle = [1.0 - 0.5 * (1 - math.cos(t * math.pi / 10)) / 2 for t in (1, 10)]
        assert rule(rows) == pytest.approx(oracle)  # [~0.9878, 0.5]

    def test_overlong_uses_configured_endpoint(self):
        from swift.dev.config import RewardConfig
        from swift.dev.reward.rules import CosineReward

        args = RewardConfig(cosine_max_len=10, cosine_max_len_value_wrong=-0.1, cosine_max_len_value_correct=0.2)
        rule = CosineReward(args)
        rows = [
            _row('wrong', response_token_ids=[1] * 15),
            _row('the answer is \\boxed{4}', solution='4', response_token_ids=[1] * 15),
        ]
        assert rule(rows) == pytest.approx([-0.1, 0.2])


class TestRepetitionPenalty:
    """Penalty = (1 - unique/total ngrams) * max_penalty, on lowercased words."""

    def test_ground_truth(self):
        from swift.dev.config import RewardConfig
        from swift.dev.reward.rules import RepetitionPenalty

        rule = RepetitionPenalty(RewardConfig())  # n=3, max_penalty=-1.0
        scores = rule([_row('a a a a'), _row('a b c d a b c d'), _row('a b c d e f g h i')])
        # 'a a a a': (1-1/2)*-1 = -0.5; 'a b c d a b c d': 6 ngrams, 4 unique -> -1/3; all-unique: 0.0.
        assert scores == pytest.approx([-0.5, -(1.0 / 3.0), 0.0])

    def test_short_completion_is_exempt(self):
        """Fewer words than the ngram size cannot repeat -- 0.0, not a division error."""
        from swift.dev.config import RewardConfig
        from swift.dev.reward.rules import RepetitionPenalty

        assert RepetitionPenalty(RewardConfig())([_row('a b')]) == [0.0]


class TestSoftOverlong:
    """-(len - (max - cache)) / cache, clamped to [-1, 0]."""

    def test_ground_truth(self):
        from swift.dev.config import RewardConfig
        from swift.dev.reward.rules import SoftOverlong

        rule = SoftOverlong(RewardConfig(soft_max_length=20, soft_cache_length=5))
        scores = rule([_row('x', response_token_ids=[1] * t) for t in (30, 25, 15, 5)])
        # Raw penalties -3 and -2 both saturate at -1; within budget: 0, 0.
        assert scores == pytest.approx([-1.0, -1.0, 0.0, 0.0])


class TestDirectTwinkleRules:
    """'format' and 'math' resolve DIRECTLY to twinkle's FormatReward/MathReward classes in the
    registry -- a no-arg construct must work and the native input contract must hold."""

    def test_format_rule_is_the_twinkle_class(self):
        from swift.dev.reward.reward import get_reward_funcs

        funcs, names = get_reward_funcs(['format'])
        assert names == ['FormatReward']
        assert type(funcs[0]._func).__module__.startswith('twinkle'), 'must be the twinkle class'

    def test_math_rule_reads_the_solution_column(self):
        from swift.dev.reward.reward import get_reward_funcs

        funcs, names = get_reward_funcs(['math'])
        assert names == ['MathReward']
        assert type(funcs[0]._func).__module__.startswith('twinkle')
        scores = funcs[0](
            [_row('the answer is \\boxed{4}', solution='4'),
             _row('the answer is \\boxed{5}', solution='4')])
        assert scores == pytest.approx([1.0, 0.0])


class TestMathAccuracy:
    """The 'accuracy' ORM reads the dataset's ``solution`` gold column."""

    def test_ground_truth(self):
        from swift.dev.reward.rules import MathAccuracy

        rule = MathAccuracy()
        assert rule.ground_truth_key == 'solution'
        scores = rule([_row('The answer is 4', solution='4'), _row('The answer is 5', solution='4')])
        assert scores == pytest.approx([1.0, 0.0])


class TestCodeExecutionReward:
    """The reward EXECUTES the generated program in a throwaway LocalEnv (workspace=None -> a
    temp dir per run, no docker) and scores the fraction of test cases it passes."""

    def _cases(self):
        return json.dumps({'inputs': ['hello', 'world'], 'outputs': ['hello', 'world']})

    def test_real_execution_pass_fraction(self):
        import asyncio

        from swift.dev.reward.code_reward import CodeExecutionReward

        reward = CodeExecutionReward()  # args=None -> python + LocalEnv
        correct = _row('```python\nimport sys\nprint(sys.stdin.read().strip())\n```', test_cases=self._cases())
        half = _row('```python\nprint("hello")\n```', test_cases=self._cases())  # passes 1 of 2
        scores = asyncio.run(reward([correct, half]))
        assert scores[0] == pytest.approx(1.0)
        assert scores[1] == pytest.approx(0.5)

    def test_missing_test_cases_rejected(self):
        """Guard: no test_cases column is a loud error -- the reward is meaningless without cases."""
        import asyncio

        from swift.dev.reward.code_reward import CodeExecutionReward

        with pytest.raises(ValueError, match='test_cases'):
            asyncio.run(CodeExecutionReward()([_row('```python\nprint(1)\n```')]))


class TestToolbenchReward:
    """ToolbenchReward scores JSON action inputs by exact dict F1 and plain-text inputs by ROUGE-L in [0, 1]."""

    def test_plain_text_action_inputs(self):
        from swift.dev.reward.rules import ToolbenchReward

        rule = ToolbenchReward()
        reference = 'Action: search\nAction Input: New York weather'
        predictions = [
            reference,
            'Action: search\nAction Input: New York weather today',
            'Action: search\nAction Input: unrelated words',
            'Action: other_tool\nAction Input: New York weather',
        ]
        expected = [1.0, 1.0, 0.0, 0.0]
        assert rule([_row(text, ground_truth=reference) for text in predictions]) == expected
        assert rule([_row(text, solution=reference) for text in predictions]) == expected

    @pytest.mark.parametrize(
        'score,expected',
        [(None, False), (0.0, False), (0.09, False), (0.1, False), (0.19, False), (0.2, True), (0.5, True),
         (1.0, True)],
    )
    def test_normalized_rouge_thresholds(self, monkeypatch, score, expected):
        from swift.dev.reward.rules import ToolbenchReward

        monkeypatch.setattr(ToolbenchReward, 'evaluate_rougel', staticmethod(lambda *_: score))
        assert ToolbenchReward.evaluate_action_reward(['search'], ['search'], ['query'], ['query']) is expected

    @pytest.mark.parametrize(
        'prediction,reference,expected',
        [
            ('{"city": "New York"}', '{"city": "New York"}', True),
            ('{"city": "New York"}', '{"city": "London"}', False),
            ('{"city": "New York", "unit": "C"}', '{"city": "New York"}', False),
            ('{}', '{}', True),
            ('{}', '{"city": "New York"}', False),
            ('New York', '{"city": "New York"}', False),
            ('[1, 2]', '[1, 2]', False),
            ('', '', False),
        ],
    )
    def test_json_and_invalid_input_controls(self, prediction, reference, expected):
        from swift.dev.reward.rules import ToolbenchReward

        assert ToolbenchReward.evaluate_action_reward(['search'], ['search'], [prediction], [reference]) is expected

    @pytest.mark.parametrize(
        'prediction,expected',
        [
            ('Action: weather\nAction Input: {"city": "Oslo"}\nObservation:', 1.0),
            ('Action: weather\nAction Input: {"city": "Oslo"}\nObservation:<|im_end|>', 1.0),
            ('Action: weather\nAction Input: {"city": "Oslo"}\nObservation:<|endoftext|>', 1.0),
            (
                'Thought: search\nAction: search\nAction Input: {"q": "Oslo"}\nObservation: found\n'
                'Thought: weather\nAction: weather\nAction Input: {"city": "Oslo"}\nObservation:',
                1.0,
            ),
            (
                'Thought: weather\nAction: weather\nAction Input: {"city": "Oslo"}\nObservation: ok\n'
                'Thought: done\nAction: finish\nAction Input: {"msg": "bye"}\nObservation:',
                0.0,
            ),
        ],
    )
    def test_multiturn_and_eos_trailing_observation(self, prediction, expected):
        from swift.dev.reward.rules import ToolbenchReward

        reference = 'Action: weather\nAction Input: {"city": "Oslo"}'
        assert ToolbenchReward()([_row(prediction, ground_truth=reference)]) == [expected]
