# Copyright (c) ModelScope Contributors. All rights reserved.
"""Loop knobs for the RSI (recursive self-improvement) recipe; consumed by swift.dev.recipe.rsi."""
from dataclasses import dataclass, field
from typing import List


@dataclass
class RsiConfig:
    """Loop-shaped knobs. The ``rsi_`` prefixes keep every flag unique across the shared Configs.

    The dev dataset is the recipe's anchor: it must exist before ``run_rsi`` starts and it is
    never written to. A run without a frozen dev set has no adoption criterion and is refused.
    ``rsi_test_dataset`` optionally holds rows the adoption loop never scores per round; when
    present, the final accuracy reads them instead of the selection-consumed dev scores.
    """

    rsi_rounds: int = 3
    #: Authored problems per round, counted before verification drops the unverified ones.
    rsi_proposals: int = 32
    #: How many problems one proposer prompt asks for; prompts per round = proposals/per_prompt.
    rsi_problems_per_prompt: int = 8
    #: Held-out ``{"question": ..., "answer": ...}`` jsonl files, frozen for the whole run.
    rsi_dev_dataset: List[str] = field(default_factory=list)
    #: Held-out rows in the same shape, scored once after the last round; the adoption loop
    #: never reads them, so the final number carries no dev selection pressure. Empty falls
    #: back to the dev score with a loud warning.
    rsi_test_dataset: List[str] = field(default_factory=list)
    #: A round is adopted only when dev accuracy improves by at least this much (0 keeps parity).
    rsi_min_improvement: float = 0.0
    #: Fewer verified problems than this and the round skips training instead of fitting noise.
    rsi_min_train_rows: int = 4
    rsi_proposal_temperature: float = 0.9
    rsi_proposal_max_new_tokens: int = 1024
    rsi_eval_max_new_tokens: int = 256

    def __post_init__(self) -> None:
        if type(self.rsi_rounds) is not int or self.rsi_rounds < 1:
            raise ValueError('rsi_rounds must be a positive integer.')
        if self.rsi_proposals < 1 or self.rsi_problems_per_prompt < 1:
            raise ValueError('rsi_proposals and rsi_problems_per_prompt must be positive.')
        if type(self.rsi_min_train_rows) is not int or self.rsi_min_train_rows < 1:
            raise ValueError('rsi_min_train_rows must be a positive integer.')
        if not self.rsi_dev_dataset:
            raise ValueError('rsi_dev_dataset is required: adoption needs a frozen held-out set.')
        if not 0.0 <= self.rsi_proposal_temperature <= 2.0:
            raise ValueError('rsi_proposal_temperature must be within [0, 2].')
