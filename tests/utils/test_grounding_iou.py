import unittest


class TestGroundingIoU(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from swift.rewards.orm import GroundingIoU
        cls.orm = GroundingIoU()

    def score(self, completion, solution):
        return self.orm([completion], [solution])[0]

    def test_registered_as_builtin_reward(self):
        from swift.rewards.orm import GroundingIoU, orms
        self.assertIs(orms['grounding_iou'], GroundingIoU)

    def test_exact_match_bbox_2d_list(self):
        completion = '[{"bbox_2d": [0, 0, 10, 10], "label": "cat"}]'
        self.assertEqual(self.score(completion, '[[0, 0, 10, 10]]'), 1.0)

    def test_exact_match_single_dict(self):
        self.assertEqual(self.score('{"bbox_2d": [0, 0, 10, 10]}', '[[0, 0, 10, 10]]'), 1.0)

    def test_exact_match_bare_box(self):
        self.assertEqual(self.score('[0, 0, 10, 10]', '[[0, 0, 10, 10]]'), 1.0)

    def test_exact_match_inside_fenced_json(self):
        completion = 'Here is the object:\n```json\n[{"bbox_2d": [0, 0, 10, 10]}]\n```'
        self.assertEqual(self.score(completion, '[[0, 0, 10, 10]]'), 1.0)

    def test_exact_match_with_prose_around_bare_box(self):
        self.assertEqual(self.score('The cat is at [0, 0, 10, 10].', '[[0, 0, 10, 10]]'), 1.0)

    def test_disjoint_boxes_score_zero(self):
        self.assertEqual(self.score('[0, 0, 10, 10]', '[[20, 20, 30, 30]]'), 0.0)

    def test_half_overlap_iou(self):
        # intersection 2, union 6
        self.assertAlmostEqual(self.score('[0, 0, 2, 2]', '[[1, 0, 3, 2]]'), 1 / 3)

    def test_extra_boxes_are_charged(self):
        completion = '[{"bbox_2d": [0, 0, 10, 10]}, {"bbox_2d": [20, 0, 30, 10]}, {"bbox_2d": [40, 0, 50, 10]}]'
        self.assertAlmostEqual(self.score(completion, '[[0, 0, 10, 10]]'), 1 / 3)

    def test_missing_boxes_are_charged(self):
        completion = '[{"bbox_2d": [0, 0, 10, 10]}]'
        solution = '[[0, 0, 10, 10], [20, 0, 30, 10]]'
        self.assertAlmostEqual(self.score(completion, solution), 0.5)

    def test_multiple_boxes_all_correct(self):
        completion = '[{"bbox_2d": [0, 0, 10, 10]}, {"bbox_2d": [20, 0, 30, 10]}]'
        solution = '[[20, 0, 30, 10], [0, 0, 10, 10]]'
        self.assertEqual(self.score(completion, solution), 1.0)

    def test_empty_ground_truth_and_empty_prediction(self):
        self.assertEqual(self.score('[]', '[]'), 1.0)
        self.assertEqual(self.score('no object here', '[]'), 1.0)

    def test_empty_prediction_against_nonempty_ground_truth(self):
        self.assertEqual(self.score('[]', '[[0, 0, 10, 10]]'), 0.0)
        self.assertEqual(self.score('I cannot find it', '[[0, 0, 10, 10]]'), 0.0)

    def test_prediction_against_empty_ground_truth(self):
        self.assertEqual(self.score('[0, 0, 10, 10]', '[]'), 0.0)

    def test_unparseable_solution_scores_zero(self):
        # #7963: a solution column that mirrors the response carries no numbers.
        self.assertEqual(self.score('<bbox><bbox>', '<bbox><bbox>'), 0.0)
        self.assertEqual(self.score('[0, 0, 10, 10]', '<bbox><bbox>'), 0.0)
        self.assertEqual(self.score('[0, 0, 10, 10]', 'not json'), 0.0)

    def test_malformed_ground_truth_scores_zero(self):
        self.assertEqual(self.score('[0, 0, 10, 10]', '[[0, 0, 10]]'), 0.0)
        self.assertEqual(self.score('[0, 0, 10, 10]', '[{"bbox_2d": [0, 0, 10]}]'), 0.0)
        self.assertEqual(self.score('[0, 0, 10, 10]', '{"answer": "cat"}'), 0.0)

    def test_degenerate_prediction_box_scores_zero(self):
        self.assertEqual(self.score('[10, 10, 0, 0]', '[[0, 0, 10, 10]]'), 0.0)
        self.assertEqual(self.score('[0, 0, 0, 0]', '[[0, 0, 10, 10]]'), 0.0)

    def test_matching_is_optimal_not_greedy(self):
        # Greedy takes IoU 0.6 first and strands the second prediction at 0, giving 0.3.
        # The optimal pairing is 0.5 + 0.58, giving 0.54.
        completion = '[{"bbox_2d": [4, 0, 10, 10]}, {"bbox_2d": [0, 0, 5.8, 10]}]'
        solution = '[[0, 0, 10, 10], [7, 0, 10, 10]]'
        reward = self.score(completion, solution)
        self.assertAlmostEqual(reward, 0.54)
        self.assertGreater(reward, 0.3)

    def test_uniform_rescaling_does_not_change_reward(self):
        completion = '[{"bbox_2d": [0, 0, 2, 2]}]'
        solution = '[[1, 0, 3, 2]]'
        scaled_completion = '[{"bbox_2d": [0, 0, 20, 20]}]'
        scaled_solution = '[[10, 0, 30, 20]]'
        self.assertAlmostEqual(self.score(completion, solution), self.score(scaled_completion, scaled_solution))

    def test_norm1000_and_pixel_units_are_not_interchangeable(self):
        # Half of the image, written in 0-1000 versus in pixels of a 640x480 image. The reward does
        # not guess the unit, so mixing them degrades the score instead of reporting a perfect match.
        reward = self.score('[0, 0, 500, 500]', '[[0, 0, 320, 240]]')
        self.assertAlmostEqual(reward, 76800 / 250000)
        self.assertLess(reward, 1.0)

    def test_solution_accepts_already_parsed_boxes(self):
        self.assertEqual(self.orm(['[0, 0, 10, 10]'], [[[0, 0, 10, 10]]])[0], 1.0)
        self.assertEqual(self.orm(['[0, 0, 10, 10]'], [{'bbox_2d': [0, 0, 10, 10]}])[0], 1.0)
        self.assertEqual(self.orm(['[0, 0, 10, 10]'], [[0, 0, 10, 10]])[0], 1.0)

    def test_batch_is_scored_per_row(self):
        completions = ['[0, 0, 10, 10]', '[20, 20, 30, 30]', '[]']
        solutions = ['[[0, 0, 10, 10]]', '[[0, 0, 10, 10]]', '[]']
        self.assertEqual(self.orm(completions, solutions), [1.0, 0.0, 1.0])

    def test_rewards_stay_within_unit_range(self):
        completions = [
            '[{"bbox_2d": [0, 0, 10, 10]}]',
            '[{"bbox_2d": [1, 1, 9, 9]}]',
            '[{"bbox_2d": [0, 0, 10, 10]}, {"bbox_2d": [0, 0, 10, 10]}]',
            'garbage',
        ]
        solutions = ['[[0, 0, 10, 10]]'] * 4
        for reward in self.orm(completions, solutions):
            self.assertGreaterEqual(reward, 0.0)
            self.assertLessEqual(reward, 1.0)


class TestGroundingIoURewardPath(unittest.TestCase):
    """``--reward_funcs grounding_iou`` must resolve and the dataset ``solution`` column must reach the reward."""

    def test_solution_column_reaches_reward(self):
        import torch

        from swift.rl_core.data import OnPolicySample
        from swift.rl_core.grpo_algorithm import score_completions
        from swift.rlhf_trainers.utils import resolve_reward_funcs

        reward_funcs, names = resolve_reward_funcs(['grounding_iou'])
        self.assertEqual(names, ['GroundingIoU'])

        solutions = ['[[0, 0, 10, 10]]', '[[0, 0, 10, 10]]', '[]', '<bbox><bbox>']
        completions = ['[0, 0, 10, 10]', '[20, 20, 30, 30]', '[]', '<bbox><bbox>']
        samples = [
            OnPolicySample(
                messages=[{
                    'role': 'user',
                    'content': '<image>locate the cat'
                }, {
                    'role': 'assistant',
                    'content': completion
                }],
                extra={'solution': solution}) for completion, solution in zip(completions, solutions)
        ]
        rewards = score_completions(
            samples,
            reward_funcs=reward_funcs,
            reward_model_plugins=[None],
            use_gym_env=False,
            device=torch.device('cpu'))
        self.assertEqual(rewards.shape, (4, 1))
        self.assertEqual(rewards[:, 0].tolist(), [1.0, 0.0, 1.0, 0.0])


if __name__ == '__main__':
    unittest.main()
