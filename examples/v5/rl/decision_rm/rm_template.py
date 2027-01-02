# Copyright (c) ModelScope Contributors. All rights reserved.
"""The decision reward-model template of grpo.sh: turns a scored trajectory into a decision
question record, and folds the head's option distribution back into one reward.

A decision (System-1) head does not score a conversation: it scores ONE question with a fixed set
of options. ``DecisionTemplate._decision_fields`` reads ``kinds`` / ``questions`` / ``options`` from
``extra_kwargs`` -- columns the decision dataset preprocessors fill during training -- so a reward
model, which is handed a trajectory instead of a dataset row, needs a template that builds them:

1. :meth:`_preprocess_inputs` puts the prompt in the record's ``state`` (the base class reads the
   first user turn) and the candidate response into the question, then asks for a 0-5 rating.
2. The head scores the six options; ``decode_decision`` returns their masked softmax.
3. :meth:`decision_reward` folds that distribution into its expectation, normalised to [0, 1].

The option list MUST match the scale the head was trained on. ``JevVerbalizerHead.from_tokenizer``
(the head ``--model_type generic_decision`` builds) reserves the score slots for exactly
``['0', '1', '2', '3', '4', '5']`` (``DEFAULT_RANGES['score'] == (2, 8)``), so that is the scale
used here. A head trained on a different scale needs its own option list and normaliser -- there is
no safe default, which is why the product ships no built-in decision reward template.

Selected with ``--orm_template decision_rm`` (loaded by ``--external_plugins rm_template.py``).
"""
from typing import Any, Dict, List, Optional

from swift.dev.template import register_template
from swift.dev.template.families.decision import GenericDecisionTemplate
from swift.dev.template.meta import TemplateMeta

__all__ = ['DecisionRmTemplate']

#: The score options this head's verbalizer slots read, in slot order.
SCORE_OPTIONS = ['0', '1', '2', '3', '4', '5']
#: The largest option value, for normalising the expectation into [0, 1].
MAX_SCORE = float(SCORE_OPTIONS[-1])

_QUESTION = ('Rate how well the response above satisfies the request. '
             'Answer with a single score from 0 (completely wrong) to 5 (fully correct).')


class DecisionRmTemplate(GenericDecisionTemplate):
    """A generic_decision template that scores a trajectory as one 0-5 rating question."""

    def _preprocess_inputs(self, inputs: Any) -> None:
        super()._preprocess_inputs(inputs)
        messages = inputs.messages or []
        # The candidate is the trailing assistant turn; the turns before it are the request, which
        # the base class renders as the record's [state] from the first user message.
        completion = messages[-1].get('content') or '' if messages else ''
        inputs.extra_kwargs.update(
            kinds=['score'],
            questions=[f'{completion}\n\n{_QUESTION}'],
            options=[list(SCORE_OPTIONS)],
        )

    def decision_reward(self, record: List[Dict[str, Any]]) -> Optional[float]:
        """The rating's expectation under the head's option distribution, in [0, 1].

        ``record`` is one question's ``[{'index', 'probs'}]``; ``probs`` is the masked softmax over
        the options in SCORE_OPTIONS order. An empty distribution carries no score: return None so
        the reward fold records nan rather than ranking the candidate as genuinely bad.
        """
        probs = record[0].get('probs') or []
        if len(probs) != len(SCORE_OPTIONS):
            raise ValueError(f'decision reward expected {len(SCORE_OPTIONS)} option probabilities, got {len(probs)}; '
                             'the option list must match the scale this head was trained on.')
        return sum(float(value) * float(prob) for value, prob in zip(SCORE_OPTIONS, probs)) / MAX_SCORE


register_template(
    TemplateMeta(
        'decision_rm',
        prefix=[],
        prompt=['{{QUERY}}'],
        chat_sep=None,
        template_cls=DecisionRmTemplate,
        default_system=None,
    ))
