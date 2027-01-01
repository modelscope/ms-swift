# Copyright (c) ModelScope Contributors. All rights reserved.
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from swift.infer_engine import InferRequest
from swift.rewards.prm import ClientPRM, QwenMaxPRM


def _completion(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class TestPRMRewardParsing(unittest.TestCase):

    def test_extract_reward_variants(self):
        from swift.rewards.prm import _extract_reward

        cases = [
            ('**Reward: 0.8**', 0.8),
            ('Analysis...\n**Reward: -0.25**', -0.25),
            ('Reward: 0.8\nReason: because ...', 0.8),
            ('First mention Reward: reasoning, then **Reward: 0.6**', 0.6),
            ('Reward: .5', 0.5),
            ('Reward: 1e-1', 0.1),
            ('No reward here', 0.),
            (None, 0.),
            ('Reward: not-a-number', 0.),
            ('Reward: 0.8abc', 0.),
        ]
        for content, expected in cases:
            with self.subTest(content=content):
                self.assertAlmostEqual(_extract_reward(content), expected)

    def test_qwen_max_prm_uses_robust_parsing(self):
        contents = ['Thinking Reward: uncertain\n**Reward: 0.75**', 'Reward: 0.8\nExplanation follows', None]
        fake_openai = types.ModuleType('openai')
        fake_openai.OpenAI = MagicMock()
        fake_openai.OpenAI.return_value.chat.completions.create.side_effect = [_completion(c) for c in contents]
        with patch.dict(sys.modules, {'openai': fake_openai}):
            prm = QwenMaxPRM()
            requests = [
                InferRequest(messages=[{
                    'role': 'user',
                    'content': 'question'
                }, {
                    'role': 'assistant',
                    'content': 'answer'
                }]) for _ in contents
            ]
            rewards = prm(requests, ['ground truth'] * len(contents))
        self.assertEqual(rewards, [0.75, 0.8, 0.])

    def test_client_prm_uses_robust_parsing(self):
        contents = ['Thinking Reward: uncertain\n**Reward: -0.5**', 'Reward: 0.4\nExplanation follows', None]
        with patch('swift.rewards.prm.InferClient') as mock_client:
            mock_client.return_value.infer.return_value = [_completion(c) for c in contents]
            prm = ClientPRM()
            requests = [{
                'messages': [{
                    'role': 'user',
                    'content': 'question'
                }, {
                    'role': 'assistant',
                    'content': 'answer'
                }]
            } for _ in contents]
            rewards = prm(requests, ['ground truth'] * len(contents))
        self.assertEqual(rewards, [-0.5, 0.4, 0.])


if __name__ == '__main__':
    unittest.main()
