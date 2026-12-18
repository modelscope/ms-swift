# Copyright (c) ModelScope Contributors. All rights reserved.
from swift.rewards import ORM, orms


class DirectionReward(ORM):

    def __call__(self, completions, solution, **kwargs):
        return [float(answer.strip().lower().rstrip('.') == target) for answer, target in zip(completions, solution)]


orms['deletion_direction'] = DirectionReward
