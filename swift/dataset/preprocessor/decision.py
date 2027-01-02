# Copyright (c) ModelScope Contributors. All rights reserved.
"""Preprocessor base for the `decision` task_type (typed-decision System-1 scoring models).

A typed-decision record carries a `state` plus one or more questions; each question has a
`kind in {noul, choice, score}` and its own option set. `ScoringPreprocessor` normalizes a raw
dataset row into swift's `messages` plus the decision fields, which reach the Template through
`StdTemplateInputs.extra_kwargs` (non-standard keys are auto-collected by `from_dict`, so no schema
change is needed). The model template `_encode` renders the actual prompt from these fields and
records the per-question token spans; `target_probs` becomes the training labels.

Output row contract (see also `swift/model/decision_head.py`):
    messages:     [{'role': 'user', 'content': state}]  a valid message list (from_dict requires one);
                  the template re-renders the full decision layout from the fields below.
    questions:    List[str]           per-question text
    kinds:        List[str]           per-question 'noul' | 'choice' | 'score'
    options:      List[List[str]]     per-question option texts (noul -> ['false','true'], score -> ['0'..'5'])
    target_probs: List[List[float]]   per-question gold distribution over its OWN options (training only)

Subclasses override `parse_record` to turn a model-specific raw row into `(state, questions)`,
where each question is a dict `{'kind', 'question', 'options', 'gold'}` and `gold` is either an
option index (int) or a full distribution (sequence of floats, for distillation targets).
"""
import json
import math
import random as _random
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from swift.template.templates.decision import _startlux_norm
from .core import RowPreprocessor


@dataclass
class DecisionAugmentConfig:
    """Training-time schema augmentation for decision datasets.

    Only the operations safe for all three swift decision models (JEV / Clef / OmniJev) are
    included. All probabilities are per-question; state_as_text is per-record. Disabled by
    default (all zeros / False) so augmentation must be explicitly opted into.
    """

    drop_instructions: float = 0.0
    subsample_options: int = 0
    state_as_text: float = 0.0
    shuffle_fields: bool = False


def _humanize(label: str) -> str:
    return re.sub(r'[_\-/]+', ' ', str(label)).strip()


def _state_to_text(state: Any) -> str:
    if not isinstance(state, dict):
        if isinstance(state, str):
            return state
        return json.dumps(state, ensure_ascii=False)
    if len(state) == 0:
        return ''
    if len(state) == 1:
        return str(next(iter(state.values())))
    return '\n'.join(f'{_humanize(key).capitalize()}: {value}' for key, value in state.items())


def _subsample_options(question: Dict[str, Any], gold: Any, rng: _random.Random,
                       max_options: int) -> Tuple[Dict[str, Any], Any]:
    """Subsample choice options to ``max_options``, always keeping the highest-probability option.

    Only applies to ``choice`` questions whose options exceed ``max_options``. For an int gold
    (one-hot), the gold index is always kept and ``max_options - 1`` distractors are sampled.
    For a distribution gold (soft labels), the argmax option is always kept and the distribution
    is truncated and renormalized over the kept options. ``noul`` / ``score`` questions have
    fixed option sets and are never subsampled.
    """
    options = question.get('options')
    if not options or len(options) <= max_options:
        return question, gold
    kind = question.get('kind')
    if kind in ('noul', 'score'):
        return question, gold

    # One-hot gold: keep gold + N-1 random distractors.
    if isinstance(gold, int) and 0 <= gold < len(options):
        peak = gold
    elif isinstance(gold, (list, tuple)) and len(gold) == len(options):
        peak = max(range(len(gold)), key=lambda i: gold[i])
    else:
        return question, gold

    others = [i for i in range(len(options)) if i != peak]
    kept = set(rng.sample(others, min(max_options - 1, len(others)))) | {peak}
    kept = sorted(kept)
    new_options = [options[i] for i in kept]

    if isinstance(gold, int):
        new_gold: Any = kept.index(gold)
    else:
        new_gold = [float(gold[i]) for i in kept]
        total = sum(new_gold)
        if total > 0:
            new_gold = [p / total for p in new_gold]

    new_q = {**question, 'options': new_options}
    return new_q, new_gold


def augment_decision_row(
    state: Any,
    questions: List[Dict[str, Any]],
    config: Optional[DecisionAugmentConfig],
    rng: Optional[_random.Random] = None,
) -> Tuple[Any, List[Dict[str, Any]]]:
    """Apply schema augmentation to a decision record's ``(state, questions)``.

    Works on the pre-``_build_row`` representation -- after ``parse_record`` and before
    ``_build_row`` -- so it is agnostic to the downstream template/head. Returns a (possibly
    modified) ``(state, questions)`` tuple.

    When *config* is None or all-disabled, returns the inputs unchanged (zero-cost passthrough).
    """
    if config is None:
        return state, questions
    if (config.drop_instructions == 0.0 and config.subsample_options <= 0 and config.state_as_text == 0.0
            and not config.shuffle_fields):
        return state, questions
    rng = rng or _random.Random(42)

    # drop_instructions: set the question text to empty (template will still render the layout,
    # model must infer intent from options only).
    if config.drop_instructions > 0:
        for q in questions:
            if rng.random() < config.drop_instructions:
                q['question'] = ''

    # subsample_options: keep gold + N distractors for choice questions.
    if config.subsample_options > 0:
        new_questions = []
        for q in questions:
            q, q['gold'] = _subsample_options(q, q.get('gold'), rng, config.subsample_options)
            new_questions.append(q)
        questions = new_questions

    # state_as_text: randomly flatten dict state to plain text so the model sees different
    # renderings (JSON vs human-readable lines). Per-record probability.
    if config.state_as_text > 0 and isinstance(state, dict) and state:
        if rng.random() < config.state_as_text:
            state = _state_to_text(state)

    # shuffle_fields: randomize field order in dict state AND question order. The state-side
    # shuffle makes the model robust to permutation of schema fields (important for Clef which
    # renders SCHEMA FIELDS in the state's key order); the question-side shuffle only matters
    # for multi-question records (also Clef).
    if config.shuffle_fields:
        if isinstance(state, dict) and len(state) > 1:
            keys = list(state.keys())
            rng.shuffle(keys)
            state = {k: state[k] for k in keys}
        if len(questions) > 1:
            rng.shuffle(questions)

    return state, questions


class ScoringPreprocessor(RowPreprocessor):
    """Base: assemble the decision row contract; subclasses supply `parse_record`.

    Supports optional training-time schema augmentation (``augment_config``) applied between
    ``parse_record`` and ``_build_row`` — after the raw row is parsed into ``(state, questions)``
    and before the decision row is built. This keeps augmentation model-agnostic: subclasses
    only override ``parse_record`` and ``_build_row``, and the base hooks augmentation in
    between automatically.
    """

    NOUL_OPTIONS = ['false', 'true']
    SCORE_OPTIONS = ['0', '1', '2', '3', '4', '5']

    # Canonical aliases for question kinds.
    KIND_ALIASES = {
        'noul': 'noul',
        'yes_no': 'noul',
        'yn': 'noul',
        'bool': 'noul',
        'choice': 'choice',
        'multiple_choice': 'choice',
        'mcq': 'choice',
        'select': 'choice',
        'score': 'score',
        'rating': 'score',
        'ordinal': 'score',
        'likert': 'score',
    }

    def __init__(self,
                 *,
                 augment_config: Optional[DecisionAugmentConfig] = None,
                 augment_seed: int = 42,
                 **kwargs) -> None:
        super().__init__(**kwargs)
        self.augment_config = augment_config
        self._augment_rng = _random.Random(augment_seed)

    def _augment(self, state: Any, questions: List[Dict[str, Any]]) -> Tuple[Any, List[Dict[str, Any]]]:
        return augment_decision_row(state, questions, self.augment_config, self._augment_rng)

    def preprocess(self, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        state, questions = self.parse_record(row)
        if not questions:
            return None
        state, questions = self._augment(state, questions)
        return self._build_row(row, state, questions)

    def _build_row(self, row: Dict[str, Any], state: Any, questions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Assemble ONE decision row (the contract in the module docstring) from `(state, questions)`.

        Split out of `preprocess` so a subclass can fan a record out into several rows (JEV renders one
        question per prompt) while reusing this row-building logic unchanged.
        """
        kinds = [q['kind'] for q in questions]
        options = [self._resolve_options(q) for q in questions]
        out: Dict[str, Any] = {
            'messages': [{
                'role': 'user',
                'content': self._state_to_text(state)
            }],
            'questions': [q['question'] for q in questions],
            'kinds': kinds,
            'options': options,
        }
        for key in ('images', 'videos', 'audios'):
            if row.get(key) is not None:
                out[key] = row[key]
        if self._has_gold(questions):
            out['target_probs'] = [self.to_target_dist(q['gold'], len(opt)) for q, opt in zip(questions, options)]
        return out

    @classmethod
    def _normalize_kind(cls, kind: Any) -> str:
        key = str(kind).strip().lower()
        if key not in cls.KIND_ALIASES:
            raise ValueError(f'unknown question kind {kind!r}; expected one of noul/choice/score (or an alias).')
        return cls.KIND_ALIASES[key]

    @staticmethod
    def _question_items(questions_raw: Any) -> List[Tuple[Any, Any]]:
        if isinstance(questions_raw, dict):
            return list(questions_raw.items())
        if isinstance(questions_raw, (list, tuple)):
            return list(enumerate(questions_raw))
        return []

    @staticmethod
    def _state_to_text(state: Any) -> str:
        """Coerce the ``state`` value to a plain string for the message ``content``.
        """
        if isinstance(state, str):
            return state
        if state is None:
            return ''
        if isinstance(state, dict):
            parts = [v for v in state.values() if isinstance(v, str) and v.strip()]
            return '\n'.join(parts)
        return str(state)

    def parse_record(self, row: Dict[str, Any]) -> Tuple[Any, List[Dict[str, Any]]]:
        """Return `(state, questions)`; each question is `{'kind','question','options','gold'}`.

        `options` may be omitted for noul/score (defaults are filled by `_resolve_options`); `gold`
        may be None at inference. Must be implemented by each model subclass.
        """
        raise NotImplementedError

    def _resolve_options(self, question: Dict[str, Any]) -> List[str]:
        options = question.get('options')
        if options:
            return list(options)
        default = self.default_options(question['kind'])
        if default is None:
            raise ValueError(f"A 'choice' question must provide its options: {question}")
        return default

    @classmethod
    def default_options(cls, kind: str) -> Optional[List[str]]:
        if kind == 'noul':
            return list(cls.NOUL_OPTIONS)
        if kind == 'score':
            return list(cls.SCORE_OPTIONS)
        return None

    @staticmethod
    def _has_gold(questions: Sequence[Dict[str, Any]]) -> bool:
        return any(q.get('gold') is not None for q in questions)

    @staticmethod
    def to_target_dist(gold: Any, n_options: int) -> List[float]:
        """Gold -> a distribution over the question's own `n_options` options.

        An int gold is the correct option index (one-hot); a sequence gold is already a full
        distribution (JEV distillation), and must match `n_options`.
        """
        if isinstance(gold, (list, tuple)):
            probs = [float(x) for x in gold]
            if len(probs) != n_options:
                raise ValueError(f'target distribution length {len(probs)} != n_options {n_options}')
            return probs
        idx = int(gold)
        if not 0 <= idx < n_options:
            raise ValueError(f'gold index {idx} out of range for n_options {n_options}')
        dist = [0.0] * n_options
        dist[idx] = 1.0
        return dist

    @staticmethod
    def _first(source: Dict[str, Any], keys: Sequence[str], default: Any = None) -> Any:
        """Return the first non-None value among `keys` (a permissive column lookup shared by the
        model subclasses, whose datasets use differing column names).
        """
        for key in keys:
            value = source.get(key)
            if value is not None:
                return value
        return default

    def _lookup_gold(self, question: Dict[str, Any], answers: Any, qid: Any) -> Any:
        gold = self._first(question, self.GOLD_KEYS, default=None)
        if gold is None and isinstance(answers, dict):
            gold = answers.get(str(qid), answers.get(qid))
        return gold

    @staticmethod
    def _as_option_dict(option: Any) -> Dict[str, Any]:
        """Normalize ONE unified option element to a dict."""
        if isinstance(option, str):
            return {'text': option}
        if isinstance(option, dict):
            return option
        raise ValueError(f'an option must be a string or an object, got {option!r}')

    @classmethod
    def _option_text(cls, option: Any) -> str:
        """The display text of a unified option: its `text`, else its `key`."""
        d = cls._as_option_dict(option)
        text = d.get('text')
        return str(text if text is not None else d.get('key', ''))

    @classmethod
    def _option_key(cls, option: Any, index: int) -> str:
        """The answer key of a unified option: its `key`, else its `text`, else `option_{index}`."""
        d = cls._as_option_dict(option)
        key = d.get('key') or d.get('text')
        return str(key) if key is not None else f'option_{index}'


class D3Preprocessor(ScoringPreprocessor):
    """Expand a D3 request into one standard decision row per question."""

    GOLD_KEYS = ('gold', 'answer', 'label', 'target', 'target_probs')
    NOUL_OPTIONS = ['No / false', 'Yes / true']

    @staticmethod
    def _describe(value: Any) -> str:
        return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, allow_nan=False)

    @classmethod
    def _state_to_text(cls, state: Any) -> str:
        return '' if state is None else cls._describe(state)

    def preprocess(self, row: Dict[str, Any]) -> List[Dict[str, Any]]:
        if row.get('messages') is not None and row.get('kinds') is not None:  # Standard decision format.
            return [row]
        state, questions = self.parse_record(row)
        state, questions = self._augment(state, questions)
        return [self._build_row(row, state, [question]) for question in questions]

    def parse_record(self, row: Dict[str, Any]) -> Tuple[Any, List[Dict[str, Any]]]:
        raw_questions = row.get('questions')
        items = self._question_items(raw_questions)
        if isinstance(raw_questions, dict):
            # Arrow fills absent question IDs with null when merging object schemas across rows.
            items = [(qid, q) for qid, q in items if q is not None]
        if not items:
            raise ValueError('D3 requires a nonempty questions object or list.')
        questions = []
        for qid, question in items:
            if not isinstance(question, dict):
                raise ValueError(f'D3 question {qid!r} must be an object.')
            kind = self._normalize_kind(self._first(question, ('type', 'kind')))
            keys, options = self._options(kind, question)
            gold = self._lookup_gold(question, row.get('answers'), qid)
            if isinstance(gold, str) and gold in keys:
                gold = keys.index(gold)
            elif isinstance(gold, str) and gold.isdecimal():
                gold = int(gold)
            elif isinstance(gold, bool) and kind != 'noul':
                raise ValueError(f'D3 question {qid!r} only accepts boolean labels for noul.')
            elif gold is not None and not isinstance(gold, (int, list, tuple)):
                raise ValueError(f'D3 question {qid!r} has invalid gold {gold!r}.')
            instruction = self._first(question, ('instructions', 'question'))
            questions.append({
                'kind': kind,
                'question': self._describe(instruction) if instruction else 'Choose the best matching option.',
                'options': options,
                'gold': gold,
            })
        return row.get('state'), questions

    def _options(self, kind: str, question: Dict[str, Any]) -> Tuple[List[str], List[str]]:
        criteria = question.get('criteria')
        if criteria is None and question.get('options') is not None:  # Unified decision schema, in display order.
            options = question['options']
            if not isinstance(options, list) or not options:
                raise ValueError('D3 options must be a nonempty list.')
            texts = [self._option_text(option) for option in options]
            if kind == 'noul':
                if options != ['false', 'true']:
                    raise ValueError('D3 noul options must be omitted or exactly ["false", "true"].')
                return ['false', 'true'], texts
            if kind == 'score':
                return [str(i) for i in range(len(texts))], texts
            return [self._option_key(option, i) for i, option in enumerate(options)], texts
        if kind == 'choice':
            if not isinstance(criteria, dict) or not criteria or not all(isinstance(k, str) and k for k in criteria):
                raise ValueError('D3 choice criteria must map nonempty option keys to descriptions.')
            return list(criteria), [k if v is None else f'{k}: {self._describe(v)}' for k, v in criteria.items()]
        if kind == 'noul':
            keys = ['false', 'true']
            if criteria is None:
                return keys, self.NOUL_OPTIONS
            if not isinstance(criteria, dict) or set(criteria).difference(keys):
                raise ValueError('D3 noul criteria may only describe false and true.')
            return keys, [self._describe(criteria.get(k) or fallback) for k, fallback in zip(keys, self.NOUL_OPTIONS)]
        if not isinstance(criteria, list) or not criteria:
            raise ValueError('D3 score criteria must be an ordered list of levels.')
        return [str(i) for i in range(len(criteria))], [self._describe(level) for level in criteria]


class JevPreprocessor(ScoringPreprocessor):
    """JEV distill-corpus preprocessor: fan a record out into ONE row per question.

    JEV's System-1 pass scores a single question per forward, so a record
    carrying several questions becomes several rows (`RowPreprocessor.batched_preprocess` accepts a
    list return), each rendering one bare prompt and carrying `counts=[1]` after the
    collator (one CompletionRequest per question).

    `parse_record` maps the corpus columns onto the shared question dict `{kind, question, options,
    gold}`. `gold` is the teacher's soft distribution over the question's OWN options (JEV
    distillation) or an option index; `to_target_dist` validates its length against the option count.

    The published corpus (`ZefanCai/Open-Jev`, 12 configs) carries the state as `state_json`, a JSON
    encoding that decodes to a string or a structured value, and `score` questions as ORDERED level
    descriptions of varying arity (3 to 6; the corpus also holds a few 8-level rows the 6-slot score
    range cannot score). The field lookup tries the natural names plus common aliases.
    """

    KIND_KEYS = ('kind', 'type', 'question_type')
    QUESTION_KEYS = ('question', 'prompt', 'query')
    OPTION_KEYS = ('options', 'opts', 'choices')
    STATE_KEYS = ('state', 'context', 'passage', 'text', 'state_json')
    GOLD_KEYS = ('target_probs', 'target', 'probs', 'dist', 'distribution', 'gold', 'label', 'answer')
    # Optional: a record that already packs a list of question dicts under one column.
    QUESTIONS_KEYS = ('questions', )

    def preprocess(self, row: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
        state, questions = self.parse_record(row)
        if not questions:
            return None
        state, questions = self._augment(state, questions)
        # One row per question (JEV renders a single question per prompt).
        return [self._build_row(row, state, [q]) for q in questions]

    def _resolve_options(self, question: Dict[str, Any]) -> List[str]:
        """Resolve the option lines the way the JEV readout consumes them.

        The head reads the first `n_options` verbalizer slots of the question's kind, so the option
        list must keep the record's arity for the target distribution to line up with the slots:
        `noul` always maps onto the two `['false','true']` tokens (the corpus spells them no/yes);
        `score` keeps the record's ordered level descriptions (the n-th level reads the n-th digit
        slot) and only defaults to `['0'..'5']` when the record carries none; `choice` consumes the
        caller options as they are.
        """
        kind = question['kind']
        options = question.get('options')
        if kind == 'noul':
            return self.default_options(kind)
        if kind == 'score' and not options:
            return self.default_options(kind)
        resolved = super()._resolve_options(question)
        max_slots = len(self.default_options(kind) or [])
        if max_slots and len(resolved) > max_slots:
            raise ValueError(f'JEV {kind} supports at most {max_slots} ordered levels, got {len(resolved)}: '
                             f'{resolved}')
        return resolved

    @staticmethod
    def _decode_state(raw: Any) -> Any:
        """`state_json` is a JSON encoding of the original state: decode it back (string or object)."""
        if isinstance(raw, str):
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return raw
        return raw

    @staticmethod
    def _state_to_text(state: Any) -> str:
        """JEV renders the state verbatim: a string as-is, a structured value as compact JSON. The base
        class flattens a dict to its string values, which drops the structure JEV was trained to read."""
        if isinstance(state, str):
            return state
        if state is None:
            return ''
        return json.dumps(state, ensure_ascii=False)

    def parse_record(self, row: Dict[str, Any]) -> Tuple[Any, List[Dict[str, Any]]]:
        raw_state = self._first(row, self.STATE_KEYS, default=None)
        state = self._decode_state(raw_state) if raw_state is not None else ''
        return state, self._parse_questions(row)

    def _parse_questions(self, row: Dict[str, Any]) -> List[Dict[str, Any]]:
        packed = self._first(row, self.QUESTIONS_KEYS, default=None)
        if isinstance(packed, (list, tuple)) and packed and isinstance(packed[0], dict):
            return [self._normalize_question(q) for q in packed]
        kind = self._first(row, self.KIND_KEYS, default=None)
        question = self._first(row, self.QUESTION_KEYS, default=None)
        if kind is None or question is None:
            return []
        return [self._normalize_question(row)]

    def _normalize_question(self, source: Dict[str, Any]) -> Dict[str, Any]:
        kind = self._first(source, self.KIND_KEYS, default=None)
        question = self._first(source, self.QUESTION_KEYS, default=None)
        if kind is None or question is None:
            raise ValueError(f'JEV question needs a kind and a question text; got {source!r}')
        out: Dict[str, Any] = {'kind': self._normalize_kind(kind), 'question': question}
        options = self._first(source, self.OPTION_KEYS, default=None)
        if options is not None:
            # Unified schema: an option may be a plain string or an object; JEV renders only the
            # display text (no abstain/region), so collapse each element to its text.
            out['options'] = [self._option_text(o) for o in options]
        gold = self._first(source, self.GOLD_KEYS, default=None)
        if gold is not None:
            out['gold'] = gold
        return out


class ClefPreprocessor(ScoringPreprocessor):
    """Clef joint-schema preprocessor: ONE record -> ONE row carrying ALL its questions.

    Clef decodes a record's questions jointly (Clef is the only
    multi-question-per-forward model); the base`preprocess` builds a single row whose
    `kinds` / `questions` / `options` / `target_probs` are parallel lists over the
    record's questions, in the original `questions` order.

    A Clef record is `{id?, state, questions: {qid: {type, instructions, criteria}}, <gold>}` where
    `criteria` is a dict {option_id: description} for `choice`, a list of level descriptions for
    `score`, and optional for `noul`. `state` may be ANY JSON value (rendered as-is by the
    template), so the raw value is carried in a `state` key and `question_ids` / `criteria` are added
    for `ClefTemplate` to rebuild the byte-exact SCHEMA FIELDS layout.
    """

    STATE_KEYS = ('state', 'context', 'input')
    QUESTIONS_KEYS = ('questions', 'fields', 'schema')
    KIND_KEYS = ('type', 'kind', 'question_type')
    INSTRUCTION_KEYS = ('instructions', 'instruction', 'question', 'prompt', 'text')
    CRITERIA_KEYS = ('criteria', 'options', 'choices', 'levels')
    GOLD_KEYS = ('answer', 'gold', 'label', 'target', 'value')
    ANSWERS_KEYS = ('answers', 'labels', 'golds', 'targets')
    MODEL_NAME = 'Clef'  # used in error messages (subclasses reuse the gold resolution)

    def parse_record(self, row: Dict[str, Any]) -> Tuple[Any, List[Dict[str, Any]]]:
        state = self._first(row, self.STATE_KEYS, default='')
        answers = self._first(row, self.ANSWERS_KEYS, default=None)
        questions_raw = self._first(row, self.QUESTIONS_KEYS, default=None)
        items = self._question_items(questions_raw)
        questions: List[Dict[str, Any]] = []
        for qid, q in items:
            if not isinstance(q, dict):
                raise ValueError(f'Clef question {qid!r} must be a dict of type/instructions/criteria; got {q!r}')
            kind = self._normalize_kind(self._first(q, self.KIND_KEYS, default=None))
            criteria = self._normalize_criteria(kind, self._first(q, self.CRITERIA_KEYS, default=None))
            instructions = self._first(q, self.INSTRUCTION_KEYS, default=None)
            from swift.model.decision_head import clef_option_ids
            option_ids = clef_option_ids(kind, criteria)
            gold = self._resolve_gold(q, answers, qid, option_ids)
            questions.append({
                'kind': kind,
                'question': instructions if instructions is not None else str(qid),
                'options': option_ids,
                'question_id': str(qid),
                'criteria': criteria,
            })
            if gold is not None:
                questions[-1]['gold'] = gold
        return state, questions

    def _build_row(self, row: Dict[str, Any], state: Any, questions: List[Dict[str, Any]]) -> Dict[str, Any]:
        out = super()._build_row(row, state, questions)
        # `state` may be a non-str JSON value; keep the message content a string and carry the raw
        # value separately so ClefTemplate can render it byte-exactly (json for non-str).
        out['messages'] = [{'role': 'user', 'content': self._state_to_text(state)}]
        if isinstance(state, str):
            out['state'] = state
        elif state is None:
            out['state'] = ''
        else:
            out['state'] = json.dumps(state, ensure_ascii=False, separators=(',', ':'), sort_keys=True)
        out['question_ids'] = [q['question_id'] for q in questions]
        out['criteria'] = [
            json.dumps(c, ensure_ascii=False, separators=(',', ':'), sort_keys=True)
            if c is not None and not isinstance(c, str) else c for c in [q.get('criteria') for q in questions]
        ]
        return out

    @staticmethod
    def _state_to_text(state: Any) -> str:
        if isinstance(state, str):
            return state
        if state is None:
            return ''
        return json.dumps(state, ensure_ascii=False, separators=(',', ':'), sort_keys=True)

    @classmethod
    def _normalize_criteria(cls, kind: str, raw: Any) -> Any:
        """Coerce the unified `options` list into Clef's native `criteria` shape.

        Clef renders byte-exact against the SCHEMA FIELDS layout, which needs a
        `{option_id: description}` map for `choice` (columns sorted by id) and a list of level
        descriptions for `score`.
        """
        if raw is None or isinstance(raw, dict):
            return raw  # native criteria map (choice) or omitted (noul)
        if not isinstance(raw, (list, tuple)):
            return raw
        if kind == 'score':
            return [cls._option_text(o) for o in raw]  # level descriptions
        # choice (noul ignores criteria): {option_id: description}, ids from key/text/index.
        return {cls._option_key(o, i): cls._option_text(o) for i, o in enumerate(raw)}

    def _resolve_gold(self, question: Dict[str, Any], answers: Any, qid: Any, option_ids: List[str]) -> Optional[Any]:
        """Resolve the correct answer to an option INDEX (or a full distribution), or None at inference.

        Accepts, at question level then in a record-level `answers` map: a distribution (list/tuple of
        floats), a bool (noul), an option id string, or an int index.
        """
        gold = self._lookup_gold(question, answers, qid)
        if gold is None:
            return None
        if isinstance(gold, (list, tuple)):
            return [float(x) for x in gold]
        if isinstance(gold, bool):
            gold = 'true' if gold else 'false'
        if isinstance(gold, int):
            return gold
        text = str(gold).strip()
        for index, option_id in enumerate(option_ids):
            if text == option_id or text.lower() == option_id.lower():
                return index
        if text.lstrip('-').isdigit():
            return int(text)
        raise ValueError(f'{self.MODEL_NAME} gold {gold!r} for question {qid!r} matches no option id {option_ids}.')


class Thx02Preprocessor(ClefPreprocessor):
    """THX-02 preprocessor: ONE record -> ONE row carrying ALL its questions (joint inline readout).

    Same native schema as the Decisions API: `{state, questions: {qid: {type, instructions, criteria}},
    images?, answers?}`. `criteria` is `{option: description}` for `choice` (kept in the given order),
    a list of level descriptions for `score`, and optional for `noul` (options false/true).

    Gold answers (a record-level `answers` map or a per-question `answer`/`gold`) may be an option key,
    an index, a bool (`noul`), or a full distribution in option order. A record-level `targets` map of
    distributions (e.g. teacher probabilities for distillation) is accepted as well.
    """

    ANSWERS_KEYS = ('answers', 'labels', 'golds', 'targets')
    MODEL_NAME = 'THX-02'

    def parse_record(self, row: Dict[str, Any]) -> Tuple[Any, List[Dict[str, Any]]]:
        from swift.model.decision_head import thx02_option_ids
        state = self._first(row, self.STATE_KEYS, default='')
        answers = self._first(row, self.ANSWERS_KEYS, default=None)
        questions: List[Dict[str, Any]] = []
        for qid, q in self._question_items(self._first(row, self.QUESTIONS_KEYS, default=None)):
            if not isinstance(q, dict):
                raise ValueError(f'THX-02 question {qid!r} must be a dict of type/instructions/criteria; got {q!r}')
            kind = self._normalize_kind(self._first(q, self.KIND_KEYS, default=None))
            criteria = self._normalize_criteria(kind, self._first(q, self.CRITERIA_KEYS, default=None))
            option_ids = thx02_option_ids(kind, criteria)
            question = {
                'kind': kind,
                'question': self._first(q, self.INSTRUCTION_KEYS, default=None),
                'options': option_ids,
                'question_id': str(qid),
                'criteria': criteria,
            }
            gold = self._resolve_gold(q, answers, qid, option_ids)
            if gold is not None:
                question['gold'] = gold
            questions.append(question)
        return state, questions

    def _build_row(self, row: Dict[str, Any], state: Any, questions: List[Dict[str, Any]]) -> Dict[str, Any]:
        out = ScoringPreprocessor._build_row(self, row, state, questions)
        out['messages'] = [{'role': 'user', 'content': self._state_to_text(state)}]
        out['state_is_json'] = not isinstance(state, str) and state is not None
        out['state'] = json.dumps(state, ensure_ascii=False) if out['state_is_json'] else (state or '')
        out['question_ids'] = [q['question_id'] for q in questions]
        out['criteria'] = [
            json.dumps(c, ensure_ascii=False) if c is not None and not isinstance(c, str) else c
            for c in [q.get('criteria') for q in questions]
        ]
        return out


def _h2o_desc_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _h2o_options_of(kind: str, criteria: Any, max_options: int = 255) -> Tuple[List[str], List[str]]:
    """H2O option names/descriptions, byte-identical to the released `h2o_lightning_shim.py`.

    `choice` keeps the `criteria` map order, `noul` is true/false, `score` is the level index.
    """
    if kind == 'noul':
        criteria = criteria or {}
        if not isinstance(criteria, dict):
            raise ValueError('H2O noul criteria must be an object with true/false descriptions')
        true_desc = criteria.get('true', criteria.get('yes'))
        false_desc = criteria.get('false', criteria.get('no'))
        return ['true', 'false'], [
            _h2o_desc_text(true_desc) if true_desc not in (None, '') else 'the statement holds',
            _h2o_desc_text(false_desc) if false_desc not in (None, '') else 'it does not',
        ]
    if kind == 'score':
        if not isinstance(criteria, list) or len(criteria) < 1:
            raise ValueError('H2O score criteria must be an ordered array of levels')
        return [str(i) for i in range(len(criteria))], [_h2o_desc_text(value) for value in criteria]
    if not isinstance(criteria, dict) or len(criteria) < 1:
        raise ValueError('H2O choice criteria must map option -> description')
    if len(criteria) > max_options:
        raise ValueError(f'H2O choice supports at most {max_options} options')
    names = list(criteria)
    return names, [_h2o_desc_text(criteria[name]) if criteria[name] is not None else name for name in names]


def _h2o_state_text(state: Any) -> str:
    if isinstance(state, str):
        return state
    if state is None:
        return ''
    return json.dumps(state, ensure_ascii=False, separators=(',', ':'))


class H2OPreprocessor(ScoringPreprocessor):
    """H2O request schema -> ONE row per question.

    A record is `{state, questions: [{type, instructions, criteria}, ...], answers?}`. `criteria` is
    `{name: description}` for `choice`, an ordered list of level descriptions for `score`, and optional
    for `noul`. H2O defines its own option set (`noul` true/false, any level count for `score`), so the
    shared canonical noul/score defaults are not applied.
    """
    STATE_KEYS = ('state', 'context', 'passage', 'text', 'input')
    QUESTIONS_KEYS = ('questions', )
    KIND_KEYS = ('type', 'kind', 'question_type')
    INSTRUCTION_KEYS = ('instructions', 'instruction', 'question', 'prompt', 'query')
    GOLD_KEYS = ('gold', 'answer', 'label', 'target')
    ANSWERS_KEYS = ('answers', 'golds', 'targets')

    def preprocess(self, row: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
        state, questions = self.parse_record(row)
        if not questions:
            return None
        state, questions = self._augment(state, questions)
        # One row per question: H2O reads a single question per sequence.
        return [self._build_row(row, state, [q]) for q in questions]

    def parse_record(self, row: Dict[str, Any]) -> Tuple[Any, List[Dict[str, Any]]]:
        state = self._first(row, self.STATE_KEYS, default='')
        answers = self._first(row, self.ANSWERS_KEYS, default=None)
        questions: List[Dict[str, Any]] = []
        for qid, q in self._question_items(self._first(row, self.QUESTIONS_KEYS, default=None)):
            if not isinstance(q, dict):
                raise ValueError(f'H2O question {qid!r} must be a dict with type/instructions/criteria; got {q!r}')
            kind = self._normalize_kind(self._first(q, self.KIND_KEYS, default='choice'))
            names, descs = _h2o_options_of(kind, q.get('criteria'))
            question = {
                'kind': kind,
                'question': self._first(q, self.INSTRUCTION_KEYS, default=''),
                'options': [f'{name}: {desc}' for name, desc in zip(names, descs)],
                'question_id': str(qid),
                'criteria': q.get('criteria'),
                'names': names,
            }
            gold = self._resolve_h2o_gold(q, answers, qid, kind, names)
            if gold is not None:
                question['gold'] = gold
            questions.append(question)
        return state, questions

    def _resolve_h2o_gold(self, question: Dict[str, Any], answers: Any, qid: Any, kind: str,
                          names: List[str]) -> Optional[Any]:
        gold = self._first(question, self.GOLD_KEYS, default=None)
        if gold is None and isinstance(answers, dict):
            gold = answers.get(str(qid), answers.get(qid))
        if gold is None:
            return None
        if isinstance(gold, (list, tuple)):
            return [float(x) for x in gold]
        if kind == 'noul' and isinstance(gold, bool):
            return 0 if gold else 1
        text = str(gold).strip()
        if text in names:
            return names.index(text)
        if text.lstrip('-').isdigit():
            return int(text)
        raise ValueError(f'H2O gold {gold!r} for question {qid!r} matches no option name {names}.')

    def _resolve_options(self, question: Dict[str, Any]) -> List[str]:
        # H2O defines the option order itself (noul is true/false, score can have any level count).
        # Do not let ScoringPreprocessor force the JEV canonical false/true or 0..5 sets.
        return list(question['options'])

    def _build_row(self, row: Dict[str, Any], state: Any, questions: List[Dict[str, Any]]) -> Dict[str, Any]:
        out = ScoringPreprocessor._build_row(self, row, state, questions)
        # H2O renders a structured state as compact JSON, not as concatenated values.
        out['messages'] = [{'role': 'user', 'content': _h2o_state_text(state)}]
        return out


def _omnijev_render_option(o: Dict[str, Any]) -> str:
    """How one option block is written into the prompt. An abstain option renders as
    'none of the above'; a region option as its integer box; otherwise the option text
    truncated to 200 chars.
    """
    if o.get('abstain'):
        return 'none of the above'
    if 'region' in o:
        box = o['region']['box']
        b = [int(round(float(v))) for v in box]
        return 'region [{},{},{},{}]'.format(*b)
    return str(o.get('text', ''))[:200]


def _omnijev_options(q: Dict[str, Any]) -> Tuple[List[Any], List[Dict[str, Any]]]:
    """Compute ``(keys, opts)`` for a question: the answer keys and option-block dicts.

    `keys` are the answer keys (noul -> ['yes'], score -> the level labels, choice -> the option
    keys); `opts` are the option-BLOCK dicts the template renders with `_omnijev_render_option`
    (noul -> ONE block, score -> L blocks, choice -> K blocks, abstain excluded -- it is the head's
    extra learned column, not a rendered block). Accepts both the Jev `criteria`-map shape and the
    OmniJev `options`-list shape (whose entries may be region options).
    """
    kind = q['kind']
    if kind == 'noul':
        opts = [{'region': q['region']}] if q.get('region') else [{'text': ''}]
        return ['yes'], opts
    if kind == 'score':
        lv = q.get('levels') or list((q.get('criteria') or {}).keys())
        if not lv and q.get('options') is not None:
            # Unified schema: levels given as a plain `options` list (strings or {text/key}).
            lv = [o if isinstance(o, str) else (o.get('text') or o.get('key')) for o in q['options']]
        return list(lv), [{'text': str(x)} for x in lv]
    if q.get('options') is not None:
        keys: List[Any] = []
        opts = []
        for i, o in enumerate(q['options']):
            if isinstance(o, str):  # unified sugar: a plain string is {'text': s}
                o = {'text': o}
            if o.get('abstain'):
                continue
            keys.append(o.get('key') or o.get('text') or f'option_{i}')
            opts.append(o)
        return keys, opts
    crit = q.get('criteria') or {}
    keys = list(crit.keys())
    return keys, [{'text': k if crit[k] in (None, '') else f'{k}: {crit[k]}'} for k in keys]


class OmniJevPreprocessor(ScoringPreprocessor):
    """OmniJev preprocessor: fan a record out into ONE row per question (like `JevPreprocessor`).

    OmniJev scores a single question per forward (the K option
    rows of decision G1's branch are expanded at forward time, not here), so a record carrying
    several questions becomes several rows. Each row carries the option-BLOCK structure
    (`_omnijev_options`) plus the width-matched `column_keys`, and the gold as a distribution over
    the COLUMN width (noul 2 / choice K+1 incl. the abstain column / score L) -- NOT the block count,
    because for noul (1 block -> 2 cols) and choice (K blocks -> K+1 cols) they differ.

    The state is multimodal (`{'images': [...], 'video': {...}}` in the request); the raw
    `images` / `videos` are passed through and the panel/mosaic composition (decision H) is applied
    by `OmniJevTemplate`, not here. The per-question `instructions` become the message text.
    """

    STATE_KEYS = ('state', 'context', 'input')
    QUESTIONS_KEYS = ('questions', 'fields')
    KIND_KEYS = ('type', 'kind', 'question_type')
    INSTRUCTION_KEYS = ('instructions', 'instruction', 'question', 'prompt', 'text')
    LEVELS_KEYS = ('levels', )
    CRITERIA_KEYS = ('criteria', )
    OPTIONS_KEYS = ('options', )
    REGION_KEYS = ('region', )
    GOLD_KEYS = ('answer', 'gold', 'label', 'target', 'value')
    ANSWERS_KEYS = ('answers', 'labels', 'golds', 'targets')
    IMAGES_KEYS = ('images', 'image')
    VIDEOS_KEYS = ('videos', 'video')

    def preprocess(self, row: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
        state, questions = self.parse_record(row)
        if not questions:
            return None
        state, questions = self._augment(state, questions)
        return [self._build_row(row, state, [q]) for q in questions]

    def parse_record(self, row: Dict[str, Any]) -> Tuple[Any, List[Dict[str, Any]]]:
        state = self._first(row, self.STATE_KEYS, default=None)
        answers = self._first(row, self.ANSWERS_KEYS, default=None)
        questions_raw = self._first(row, self.QUESTIONS_KEYS, default=None)
        questions: List[Dict[str, Any]] = []
        for qid, q in self._question_items(questions_raw):
            if not isinstance(q, dict):
                raise ValueError(f'OmniJev question {qid!r} must be a dict of type/instructions/...; got {q!r}')
            kind = self._normalize_kind(self._first(q, self.KIND_KEYS, default=None))
            instruction = self._first(q, self.INSTRUCTION_KEYS, default=None)
            instruction = str(qid) if instruction is None else instruction
            src: Dict[str, Any] = {'kind': kind}
            for keys, dst in ((self.LEVELS_KEYS, 'levels'), (self.CRITERIA_KEYS, 'criteria'),
                              (self.OPTIONS_KEYS, 'options'), (self.REGION_KEYS, 'region')):
                value = self._first(q, keys, default=None)
                if value is not None:
                    src[dst] = value
            keys, opts = _omnijev_options(src)
            from swift.model.decision_head import omnijev_column_keys
            column_keys = omnijev_column_keys(kind, keys)
            gold = self._resolve_gold(q, answers, qid, kind, column_keys)
            item: Dict[str, Any] = {
                'kind': kind,
                'question': instruction,
                'options': [_omnijev_render_option(o) for o in opts],
                'column_keys': column_keys,
            }
            if gold is not None:
                item['gold'] = gold
            questions.append(item)
        return state, questions

    def _build_row(self, row: Dict[str, Any], state: Any, questions: List[Dict[str, Any]]) -> Dict[str, Any]:
        q = questions[0]
        column_keys = q['column_keys']
        out: Dict[str, Any] = {
            'messages': [{
                'role': 'user',
                'content': self._content_text(state, q['question'])
            }],
            'questions': [q['question']],
            'kinds': [q['kind']],
            'options': [q['options']],
            'omnijev_column_keys': [column_keys],
        }
        images, video = self._resolve_media(row, state)
        if images is not None:
            out['images'] = images
        if video is not None:
            # The `video` DESCRIPTOR dict, NOT a swift video file: route it to extra_kwargs so
            # OmniJevTemplate's `video_content` can crop the mosaic back into frames. Putting it in
            # `videos` would make swift treat it as a clip list and prepend a spurious `<video>` tag.
            out['omnijev_video'] = video
        if q.get('gold') is not None:
            out['target_probs'] = [self.to_target_dist(q['gold'], len(column_keys))]
        return out

    @staticmethod
    def _content_text(state: Any, instruction: str) -> str:
        """The message text.

        OmniJev has NO free-text state (the state is the image/video and
        the instruction is the only text), so this is just the instruction; a str `state` (rare, e.g.
        an extra context field) is prepended as-is so nothing is silently dropped. When state is a
        dict (e.g. from remote OpenJev ``state_json``), its text-valued fields are joined as context.
        """
        if isinstance(state, str) and state.strip():
            return f'{state}\n{instruction}'
        if isinstance(state, dict):
            parts = []
            for v in state.values():
                if isinstance(v, str) and v.strip():
                    parts.append(v.strip())
            if parts:
                state_str = '\n'.join(parts)
                return f'{state_str}\n{instruction}'
        return instruction

    def _resolve_media(self, row: Dict[str, Any], state: Any) -> Tuple[Optional[Any], Optional[Any]]:
        """Pull the OmniJev state's media: `images` (list of paths/PIL; `images[0]` is the pre-composed
        video mosaic when a `video` descriptor is present) and the `video` DESCRIPTOR dict
        `{'n_frames','cols','tile','timestamps','duration'}`. That descriptor is metadata for
        `OmniJevTemplate`'s `video_content` crop, NOT a swift video file, so the caller routes it to
        `extra_kwargs['omnijev_video']` and never to `videos` (which swift would treat as a clip list and
        prepend a spurious `<video>` tag). A raw video FILE is not decoded inline --
        `video_state` runs offline. The panel/mosaic composition(decision H) is deferred to
        `OmniJevTemplate`; this only carries the raw media through.
        """
        state_dict = state if isinstance(state, dict) else {}
        images = self._first(row, self.IMAGES_KEYS, default=None)
        if images is None:
            images = self._first(state_dict, self.IMAGES_KEYS, default=None)
        video = self._first(row, self.VIDEOS_KEYS, default=None)
        if video is None:
            video = self._first(state_dict, self.VIDEOS_KEYS, default=None)
        if isinstance(video, dict):
            return images, video  # the pre-composed mosaic descriptor
        if video is not None:
            raise ValueError('OmniJev does not decode a raw video file inline; pre-compose it offline with '
                             '`swift.model.omnijev_media.video_state(clip)` -> {"images": [mosaic], "video": {...}} '
                             f'and pass that state (got video={video!r}).')
        return images, None

    def _resolve_gold(self, question: Dict[str, Any], answers: Any, qid: Any, kind: str,
                      column_keys: List[str]) -> Optional[Any]:
        """Resolve the correct answer to a COLUMN index (or a full distribution over columns), or None
        at inference. noul accepts a bool / 'yes'|'no' / 'true'|'false' / 1|0 (col0 == yes); choice and
        score match the gold text against `column_keys` (choice 'abstain'/'none' -> the abstain column)
        or accept an explicit index.
        """
        gold = self._lookup_gold(question, answers, qid)
        if gold is None:
            return None
        if isinstance(gold, (list, tuple)):
            return [float(x) for x in gold]
        if kind == 'noul':
            if isinstance(gold, bool):
                return 0 if gold else 1
            text = str(gold).strip().lower()
            if text in ('yes', 'true', 'y', '1'):
                return 0
            if text in ('no', 'false', 'n', '0'):
                return 1
            raise ValueError(f'OmniJev noul gold {gold!r} for question {qid!r} is not a yes/no value.')
        text = str(gold).strip()
        if text.lower() in ('abstain', 'none', 'none of the above') and kind == 'choice':
            return len(column_keys) - 1
        for index, key in enumerate(column_keys):
            if text == key or text.lower() == key.lower():
                return index
        if text.lstrip('-').isdigit():
            idx = int(text)
            if 0 <= idx < len(column_keys):
                return idx
        raise ValueError(f'OmniJev gold {gold!r} for question {qid!r} matches no column key {column_keys}.')


class KevPreprocessor(ScoringPreprocessor):

    STATE_KEYS = ('state', 'context', 'passage', 'text', 'input')
    QUESTIONS_KEYS = ('questions', )
    KIND_KEYS = ('kind', 'type', 'question_type')
    INSTR_KEYS = ('instr', 'instruction', 'instructions', 'question', 'prompt', 'query')
    OPTIONS_KEYS = ('options', 'opts', 'choices')
    GOLD_KEYS = ('label', 'gold', 'answer', 'target', 'value')
    ANSWERS_KEYS = ('answers', 'labels', 'golds', 'targets')

    _NOUL_TEXTS = {'true', 'false', 'yes', 'no', 'y', 'n'}
    _error_prefix = 'Kev'

    def preprocess(self, row: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
        state, questions = self.parse_record(row)
        if not questions:
            return None
        state, questions = self._augment(state, questions)
        # One row per question (this model family scores a single question per forward).
        return [self._build_row(row, state, [q]) for q in questions]

    def parse_record(self, row: Dict[str, Any]) -> Tuple[Any, List[Dict[str, Any]]]:
        state = self._first(row, self.STATE_KEYS, default='')
        answers = self._first(row, self.ANSWERS_KEYS, default=None)
        items = self._question_items(self._first(row, self.QUESTIONS_KEYS, default=None))
        if not items:
            # Flat unified row: kind/question/options at the record level. Without a kind-ish or
            # question-ish column there is no question to score -> drop the row (like JevPreprocessor).
            if self._first(row, self.KIND_KEYS, default=None) is None \
                    and self._first(row, self.INSTR_KEYS, default=None) is None:
                return state, []
            items = [(None, row)]
        questions: List[Dict[str, Any]] = []
        for qid, q in items:
            if not isinstance(q, dict):
                raise ValueError(f'{self._error_prefix} question {qid!r} must be an object with '
                                 'kind/instructions/options, got {q!r}.')
            options = self._first(q, self.OPTIONS_KEYS, default=None)
            kind = self._first(q, self.KIND_KEYS, default=None)
            if kind is None:
                kind = self._infer_kind(options)
            kind = self._normalize_kind(kind)
            options = self._finalize_options(q, kind, options)
            instr = self._first(q, self.INSTR_KEYS, default=None)
            if instr is None:
                instr = str(qid)
            item: Dict[str, Any] = {'kind': kind, 'question': instr, 'options': options}
            gold = self._question_gold(q, answers, qid, kind, options)
            if gold is not None:
                item['gold'] = gold
            questions.append(item)
        return state, questions

    def _finalize_options(self, q: Dict[str, Any], kind: str, options: Optional[List[str]]) -> List[str]:
        """Final option texts: caller-supplied options, else the canonical noul/score defaults.
        A `choice` question has no defaults and must carry its own options."""
        if options is not None:
            return [str(o) for o in options]
        default = self.default_options(kind)
        if default is None:
            raise ValueError(f"A 'choice' question must provide its options: {q}")
        return default

    def _question_gold(self, q: Dict[str, Any], answers: Any, qid: Any, kind: str, options: List[str]) -> Optional[Any]:
        return self._resolve_gold(self._lookup_gold(q, answers, qid), qid, kind, options)

    @classmethod
    def _infer_kind(cls, options: Optional[List[str]]) -> str:
        if options and len(options) == 2 and {str(o).strip().lower() for o in options} <= cls._NOUL_TEXTS:
            return 'noul'
        if options and all(str(o).strip().lstrip('-').isdigit() for o in options):
            return 'score'
        return 'choice'

    def _resolve_gold(self, gold: Any, qid: Any, kind: str, options: List[str]) -> Optional[Any]:
        if gold is None:
            return None
        if isinstance(gold, (list, tuple)):
            return [float(x) for x in gold]
        if isinstance(gold, bool):
            if kind != 'noul':
                raise ValueError(
                    f'{self._error_prefix} boolean gold {gold!r} for non-noul question {qid!r} (kind={kind}).')
            return 1 if gold else 0  # rendered noul options are [false, true]
        if isinstance(gold, int):
            return gold
        text = str(gold).strip()
        for index, option in enumerate(options):
            if text == option or text.lower() == option.lower():
                return index
        if text.lstrip('-').isdigit():
            return int(text)
        raise ValueError(f'{self._error_prefix} gold {gold!r} for question {qid!r} matches no option {options}.')


class GenericDecisionPreprocessor(JevPreprocessor):
    """Generic decision preprocessor: same layout as ``JevPreprocessor``, for any CausalLM.

    Reuses ``JevPreprocessor``'s fan-out (one row per question), canonical option enforcement for
    noul/score (the verbalizer head always reads the fixed tokens), and permissive field lookup.
    The only difference is the template that consumes the output (``GenericDecisionTemplate`` vs
    ``JevTemplate``), which renders the same bare prompt layout for any text CausalLM.
    """
    pass


class GS1Preprocessor(GenericDecisionPreprocessor):
    """Normalize text-only GS1 records while preserving dict state as canonical JSON."""

    STATE_KEYS = ('state', 'context', 'passage', 'text')
    QUESTION_KEYS = ('instructions', 'instruction', *GenericDecisionPreprocessor.QUESTION_KEYS)

    @staticmethod
    def _state_to_text(state: Any) -> str:
        if isinstance(state, dict):
            return json.dumps(state, ensure_ascii=False, separators=(',', ':'), sort_keys=True)
        return GenericDecisionPreprocessor._state_to_text(state)

    def parse_record(self, row: Dict[str, Any]) -> Tuple[Any, List[Dict[str, Any]]]:
        request = row.get('request')
        if request is None:
            state = self._first(row, self.STATE_KEYS, default=None)
            if state is None:
                state = self._decode_state(row.get('state_json', ''))
            return state, self._parse_questions(row)
        if not isinstance(request, dict) or not isinstance(request.get('questions'), dict):
            raise ValueError('GS1 request requires a questions object.')
        # Arrow structs can contain null fields for questions present only in other records.
        sources = {k: v for k, v in request['questions'].items() if v is not None}
        if not sources:
            raise ValueError('GS1 request requires at least one question.')
        targets = row.get('targets')
        if 'targets' in row:
            target_ids = {k for k, v in targets.items() if v is not None} if isinstance(targets, dict) else set()
            if target_ids != set(sources):
                raise ValueError('GS1 native request question IDs must match target IDs.')
        questions = []
        for qid, source in sources.items():
            if not isinstance(source, dict) or not isinstance(source.get('instructions'), str):
                raise ValueError(f'GS1 question {qid!r} requires text instructions.')
            kind = self._normalize_kind(source.get('type'))
            criteria = source.get('criteria')
            if kind == 'choice' and not isinstance(criteria, dict):
                raise ValueError('GS1 choice criteria must be a candidate mapping.')
            if kind == 'score' and criteria is None:
                raise ValueError('GS1 score criteria must be an ordered list of 2 to 10 levels.')
            question = self._normalize_question({
                'kind': kind,
                'instructions': source['instructions'],
                'criteria': criteria
            })
            questions.append(question)
            if targets is None:
                continue
            if kind == 'choice':
                keys = list(criteria)
            elif kind == 'noul':
                keys = ['false', 'true']
            else:
                keys = [str(i) for i in range(len(criteria))]
            target = targets[qid]
            if not isinstance(target, dict):
                raise ValueError(f'GS1 target for question {qid!r} must be an object.')
            candidate_ids = target.get('candidate_ids')
            distribution = target.get('distribution')
            if (not isinstance(candidate_ids, list) or len(candidate_ids) != len(keys)
                    or set(candidate_ids) != set(keys) or not isinstance(distribution, list)
                    or len(distribution) != len(keys)):
                raise ValueError(f'GS1 target candidate IDs do not match question {qid!r}.')
            target_by_id = dict(zip(candidate_ids, distribution))
            question['gold'] = [target_by_id[key] for key in keys]
        return request.get('state'), questions

    def _augment(self, state: Any, questions: List[Dict[str, Any]]) -> Tuple[Any, List[Dict[str, Any]]]:
        if isinstance(state, list) and any(
                isinstance(part, dict) and part.get('type') in ('image', 'video') for part in state):
            raise ValueError('GS1 training currently supports text-only states.')
        # Validate before sampling can discard invalid entries or renormalize an invalid distribution.
        for question in questions:
            gold = question.get('gold')
            if isinstance(gold, float) and not gold.is_integer():
                raise ValueError('GS1 gold index must be an integer.')
            if isinstance(gold, (list, tuple)):
                probs = self.to_target_dist(gold, len(self._resolve_options(question)))
                if (any(not math.isfinite(value) or value < 0 for value in probs)
                        or not math.isclose(sum(probs), 1.0, rel_tol=0, abs_tol=1e-6)):
                    raise ValueError('GS1 target distribution must be finite, nonnegative, and sum to one.')
                question['gold'] = probs
        if self.augment_config is not None and self.augment_config.drop_instructions > 0:
            raise ValueError('GS1 requires non-empty instructions and does not support drop_instructions augmentation.')
        if not self.augment_config or not self.augment_config.subsample_options:
            return super()._augment(state, questions)
        # Sample by candidate ID. Display text may be ambiguous and must never be parsed back into IDs.
        questions = [{**q, 'options': list(q['_gs1_criteria'])} if q['kind'] == 'choice' else q for q in questions]
        state, questions = super()._augment(state, questions)
        for q in questions:
            if q['kind'] == 'choice':
                criteria = {key: q['_gs1_criteria'][key] for key in q['options']}
                q['_gs1_criteria'] = criteria
                q['options'] = [f'{k}: {v}' if v is not None else k for k, v in criteria.items()]
        return state, questions

    def _resolve_options(self, question: Dict[str, Any]) -> List[str]:
        options = question.get('options')
        if options:
            return list(options)
        return super()._resolve_options(question)

    def _normalize_question(self, source: Dict[str, Any]) -> Dict[str, Any]:
        normalized = super()._normalize_question(source)
        kind = normalized['kind']
        options = self._first(source, self.OPTION_KEYS)
        # Native criteria contain arbitrary JSON descriptions. Only unified options use key/text.
        criteria = source.get('criteria')
        if kind == 'choice':
            if options is None and isinstance(criteria, (list, tuple)):
                options = criteria
            if isinstance(options, dict):
                criteria = {
                    str(key): value.get('text') if isinstance(value, dict) else value
                    for key, value in options.items()
                }
            elif isinstance(options, (list, tuple)):
                criteria = {}
                for index, option in enumerate(options):
                    value = self._as_option_dict(option)
                    key = self._option_key(value, index)
                    if key in criteria:
                        raise ValueError(f'Duplicate GS1 candidate ID: {key!r}.')
                    criteria[key] = value.get('text') if value.get('key') else None
            if not isinstance(criteria, dict) or not criteria:
                raise ValueError('GS1 choice questions require a non-empty candidate mapping or options.')
            normalized['options'] = [f'{k}: {v}' if v is not None else k for k, v in criteria.items()]
        elif kind == 'noul':
            criteria = self._first(source, ('criteria', 'descriptions'), default={})
            if not isinstance(criteria, dict):
                raise ValueError('GS1 noul criteria must be a mapping.')
            normalized['options'] = [str(criteria.get(key) or key) for key in self.NOUL_OPTIONS]
        else:
            if options is not None:
                criteria = normalized['options']
            if criteria is not None:
                if not isinstance(criteria, list) or not 2 <= len(criteria) <= 10:
                    raise ValueError('GS1 score criteria must be an ordered list of 2 to 10 levels.')
                normalized['options'] = [str(value) for value in criteria]
        normalized['_gs1_criteria'] = criteria
        return normalized

    def _build_row(self, row: Dict[str, Any], state: Any, questions: List[Dict[str, Any]]) -> Dict[str, Any]:
        for q in questions:
            if not isinstance(q.get('question'), str) or not q['question'].strip():
                raise ValueError('GS1 questions require non-empty instructions.')
            criteria = q.get('_gs1_criteria')
            if q['kind'] == 'choice' and isinstance(criteria, dict) and len(criteria) != len(q['options']):
                raise ValueError('GS1 choice criteria must match the final option set.')
            if q['kind'] == 'score' and criteria is not None and (not isinstance(criteria, list)
                                                                  or not 2 <= len(criteria) <= 10
                                                                  or len(criteria) != len(q['options'])):
                raise ValueError('GS1 score criteria must match the final option set.')
        result = super()._build_row(row, state, questions)
        result['state'] = json.dumps(state, ensure_ascii=False, separators=(',', ':'), sort_keys=True)
        result['criteria'] = [
            json.dumps(q.get('_gs1_criteria'), ensure_ascii=False, separators=(',', ':')) for q in questions
        ]
        return result


class LayaPreprocessor(KevPreprocessor):

    # Laya-native aliases come first; the remaining entries are the Kev/unified names, inherited
    # alongside STATE_KEYS / OPTIONS_KEYS / ANSWERS_KEYS / _NOUL_TEXTS.
    QUESTIONS_KEYS = ('qs', 'questions', 'fields')
    KIND_KEYS = ('t', 'kind', 'type', 'question_type')
    INSTR_KEYS = ('ins', 'instr', 'instruction', 'instructions', 'question', 'prompt', 'query')
    CRITERIA_KEYS = ('crit', 'criteria', 'levels')
    GOLD_KEYS = ('y', 'gold', 'label', 'answer', 'target', 'value')
    SOFT_KEYS = ('soft', 'target_probs', 'probs', 'dist')

    _error_prefix = 'Laya'

    def _finalize_options(self, q: Dict[str, Any], kind: str, options: Optional[List[str]]) -> List[str]:
        return self._laya_options(kind, self._first(q, self.CRITERIA_KEYS, default=None), options)

    def _question_gold(self, q: Dict[str, Any], answers: Any, qid: Any, kind: str, options: List[str]) -> Optional[Any]:
        # wins over the hard gold when both are present.
        gold = self._first(q, self.SOFT_KEYS, default=None)
        if gold is None:
            gold = self._resolve_gold(self._lookup_gold(q, answers, qid), qid, kind, options)
        return gold

    def _laya_options(self, kind: str, criteria: Any, options: Optional[List[str]]) -> List[str]:
        if options:
            return [str(o) for o in options]
        if kind == 'noul':
            crit = criteria if isinstance(criteria, dict) else {}
            return [
                'false: ' + str(crit.get('false') or 'no, the statement does not hold'),
                'true: ' + str(crit.get('true') or 'yes, the statement holds')
            ]
        if kind == 'choice':
            crit = criteria or {}
            if not isinstance(crit, dict):
                raise ValueError(f"Laya choice 'crit' must be a dict {{option_id: criteria}}; got {crit!r}")
            return [str(k) if not v else f'{k}: {v}' for k, v in crit.items()]
        crit = criteria if criteria is not None else list(range(6))
        if not isinstance(crit, (list, tuple)):
            raise ValueError(f"Laya score 'crit' must be a list of level descriptions; got {crit!r}")
        return [f'level {i}: {c}' for i, c in enumerate(crit)]

    @classmethod
    def _infer_kind(cls, options: Optional[List[str]]) -> str:
        if options and len(options) == 2 and {str(o).strip().lower() for o in options} <= cls._NOUL_TEXTS:
            return 'noul'
        return 'choice'


class StartLuxPreprocessor(ScoringPreprocessor):
    STATE_KEYS = ('state', 'context', 'input')
    QUESTIONS_KEYS = ('questions', 'fields')
    KIND_KEYS = ('type', 'kind', 'question_type')
    INSTRUCTION_KEYS = ('instructions', 'instruction', 'question', 'prompt', 'text')
    CRITERIA_KEYS = ('criteria', 'options', 'choices', 'levels')
    GOLD_KEYS = ('answer', 'gold', 'label', 'target', 'value')
    ANSWERS_KEYS = ('answers', 'labels', 'golds', 'targets')
    IMAGES_KEYS = ('images', 'image')
    MODEL_NAME = 'StartLux'
    _MAX_OPTIONS = 26
    _MAX_LEVELS = 10
    _ANNOTATE_MIN = 8
    _NOUL_INSTRUCTIONS = 'Which answer fits the evidence?'
    _NONE_OPTION = 'None of the above'

    def preprocess(self, row: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
        state, questions = self.parse_record(row)
        if not questions:
            return None
        state, questions = self._augment(state, questions)
        # One row per question (each question is its own prompt holding the whole state).
        return [self._build_row(row, state, [q]) for q in questions]

    def parse_record(self, row: Dict[str, Any]) -> Tuple[Any, List[Dict[str, Any]]]:
        state = self._first(row, self.STATE_KEYS, default='')
        answers = self._first(row, self.ANSWERS_KEYS, default=None)
        questions: List[Dict[str, Any]] = []
        for qid, q in self._question_items(self._first(row, self.QUESTIONS_KEYS, default=None)):
            if not isinstance(q, dict):
                raise ValueError(f'{self.MODEL_NAME} question {qid!r} must be an object with '
                                 'type/instructions/criteria, got {q!r}.')
            kind = self._normalize_kind(self._first(q, self.KIND_KEYS, default=None))
            instructions = self._startlux_value_text(self._first(q, self.INSTRUCTION_KEYS, default=None))
            criteria_raw = self._first(q, self.CRITERIA_KEYS, default=None)
            ids, criteria, none_option = self._startlux_options(kind, criteria_raw, q)
            if not instructions:
                if kind == 'noul':
                    instructions = self._NOUL_INSTRUCTIONS
                else:
                    raise ValueError(f'{self.MODEL_NAME} question {qid!r} needs instructions (choice and score '
                                     'questions require them).')
            item: Dict[str, Any] = {
                'kind': kind,
                'question': instructions,
                'options': list(zip(ids, [criteria[i] for i in ids])),
            }
            if none_option:
                item['none_option'] = True
            gold = self._resolve_gold(q, answers, qid, kind, ids)
            if gold is not None:
                item['gold'] = gold
            questions.append(item)
        return state, questions

    @staticmethod
    def _startlux_value_text(v: Any) -> Optional[str]:
        if v is None:
            return None
        s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
        s = s.strip()
        return s or None

    @classmethod
    def _startlux_annotate_indices(cls, x: Any) -> Any:
        if isinstance(x, list):
            if len(x) >= cls._ANNOTATE_MIN:
                return [({
                    '_index': i,
                    **cls._startlux_annotate_indices(v)
                } if isinstance(v, dict) else {
                    '_index': i,
                    'value': cls._startlux_annotate_indices(v)
                }) for i, v in enumerate(x)]
            return [cls._startlux_annotate_indices(v) for v in x]
        if isinstance(x, dict):
            return {k: cls._startlux_annotate_indices(v) for k, v in x.items()}
        return x

    @classmethod
    def _startlux_state_text(cls, state: Any) -> str:
        if isinstance(state, str):
            return state
        if state is None or state == {} or state == []:
            return ''
        return json.dumps(cls._startlux_annotate_indices(state), ensure_ascii=False)

    def _startlux_options(self, kind: str, criteria_raw: Any, q: Dict[str,
                                                                      Any]) -> Tuple[List[str], Dict[str, Any], bool]:
        none_option = bool(q.get('allow_none')) and kind == 'choice'
        if kind == 'noul':
            crit = criteria_raw if isinstance(criteria_raw, dict) else {}
            ids = ['true', 'false']
            criteria = {i: self._startlux_value_text(crit.get(i)) for i in ids}
            return ids, criteria, False
        if kind == 'score':
            if isinstance(criteria_raw, dict):
                try:
                    keys = sorted(criteria_raw, key=lambda k: float(k))
                except (TypeError, ValueError):
                    keys = list(criteria_raw)
                levels = [criteria_raw[k] for k in keys]
            elif isinstance(criteria_raw, (list, tuple)):
                levels = list(criteria_raw)
            else:
                raise ValueError(f'{self.MODEL_NAME} score question needs criteria: a list of levels, lowest first.')
            if not 2 <= len(levels) <= self._MAX_LEVELS:
                raise ValueError(f'{self.MODEL_NAME} score question needs 2 to {self._MAX_LEVELS} levels, '
                                 f'got {len(levels)}.')
            ids = [str(i) for i in range(len(levels))]
            return ids, {i: self._startlux_value_text(c) for i, c in zip(ids, levels)}, False
        # choice
        if isinstance(criteria_raw, (list, tuple)):
            criteria_raw = {self._option_key(o, i): self._option_text(o) for i, o in enumerate(criteria_raw)}
        if not isinstance(criteria_raw, dict):
            raise ValueError(f'{self.MODEL_NAME} choice question needs criteria: {{option: description or null}} '
                             'or a list of options.')
        ids = [str(k) for k in criteria_raw.keys()]
        criteria = {i: self._startlux_value_text(criteria_raw[i]) for i in ids}
        if none_option:
            if any(_startlux_norm(i) == _startlux_norm(self._NONE_OPTION) for i in ids):
                raise ValueError(f'{self.MODEL_NAME} allow_none adds the option "{self._NONE_OPTION}" itself: '
                                 'remove the option of that name or leave allow_none out.')
            ids.append(self._NONE_OPTION)
            criteria[self._NONE_OPTION] = None
        if not 2 <= len(ids) <= self._MAX_OPTIONS:
            raise ValueError(f'{self.MODEL_NAME} choice question needs 2 to {self._MAX_OPTIONS} options in one '
                             f'pass, got {len(ids)}; lists over {self._MAX_OPTIONS - 1} go through the official '
                             'server\'s knockout rounds, which swift does not implement.')
        if len(set(ids)) != len(ids):
            raise ValueError(f'{self.MODEL_NAME} duplicate option id in {ids}.')
        for i in ids:
            if not i.strip() or '\n' in i or '\r' in i or len(i) > 200:
                raise ValueError(f'{self.MODEL_NAME} bad option id {i!r}: ids must be non-empty single-line strings '
                                 'of at most 200 characters.')
        return ids, criteria, none_option

    def _build_row(self, row: Dict[str, Any], state: Any, questions: List[Dict[str, Any]]) -> Dict[str, Any]:
        q = questions[0]
        ids = [i for i, _ in q['options']]
        criteria = dict(q['options'])
        state_text = self._startlux_state_text(state)
        out: Dict[str, Any] = {
            'messages': [{
                'role': 'user',
                'content': state_text
            }],
            'questions': [q['question']],
            'kinds': [q['kind']],
            'options': [ids],
            'criterias': [[criteria[i] for i in ids]],
            'none_options': [bool(q.get('none_option')) and ids[-1:] == [self._NONE_OPTION]],
            'state': state_text,
        }
        images = self._first(row, self.IMAGES_KEYS, default=None)
        if images is not None:
            out['images'] = images if isinstance(images, (list, tuple)) else [images]
        if q.get('gold') is not None:
            out['target_probs'] = [self.to_target_dist(q['gold'], len(ids))]
        return out

    def _resolve_gold(self, question: Dict[str, Any], answers: Any, qid: Any, kind: str,
                      option_ids: List[str]) -> Optional[Any]:
        gold = self._lookup_gold(question, answers, qid)
        if gold is None:
            return None
        if isinstance(gold, (list, tuple)):
            return [float(x) for x in gold]
        if isinstance(gold, bool):
            if kind != 'noul':
                raise ValueError(f'{self.MODEL_NAME} boolean gold {gold!r} for non-noul question {qid!r}.')
            return 0 if gold else 1  # rendered noul options are [true(yes), false(no)]
        if isinstance(gold, int):
            if not 0 <= gold < len(option_ids):
                raise ValueError(f'{self.MODEL_NAME} gold index {gold} out of range for {option_ids}.')
            return gold
        text = str(gold).strip()
        if kind == 'noul' and text.lower() in ('yes', 'y'):
            return 0
        if kind == 'noul' and text.lower() in ('no', 'n'):
            return 1
        if text.lower() in ('none', 'none of the above') and option_ids[-1] == self._NONE_OPTION:
            return len(option_ids) - 1
        for index, option_id in enumerate(option_ids):
            if text == option_id or text.lower() == option_id.lower():
                return index
        if text.lstrip('-').isdigit():
            idx = int(text)
            if 0 <= idx < len(option_ids):
                return idx
        raise ValueError(f'{self.MODEL_NAME} gold {gold!r} for question {qid!r} matches no option id {option_ids}.')


class SweDecisionPreprocessor(ScoringPreprocessor):
    """SWE-Decision: one record -> one choice question whose options keep the record's display order,
    labelled with the ensemble's per-option probability distribution. ``task`` keeps only that task's records:
    the hub has a single config, so subsets filter the ``task`` column instead of naming configs."""

    MODEL_NAME = 'SWE-Decision'
    TASKS = ('routing', 'programming')

    def __init__(self, task: Optional[str] = None, **kwargs) -> None:
        super().__init__(**kwargs)
        if task is not None and task not in self.TASKS:
            raise ValueError(f'{self.MODEL_NAME} task must be one of {self.TASKS} or None, got {task!r}.')
        self.task = task

    def preprocess(self, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if self.task is not None and row.get('task') != self.task:
            return None
        return super().preprocess(row)

    def parse_record(self, row: Dict[str, Any]) -> Tuple[Any, List[Dict[str, Any]]]:
        task = row.get('task')
        if task not in self.TASKS:
            raise ValueError(f'{self.MODEL_NAME} task must be one of {self.TASKS}, got {task!r}.')
        env, objective = row.get('env'), row.get('objective')
        if not isinstance(env, str) or not isinstance(objective, str):
            raise ValueError(
                f'{self.MODEL_NAME} requires string env and objective columns, got env={type(env).__name__}, '
                f'objective={type(objective).__name__}.')
        options = row.get('options')
        if not isinstance(options, (list, tuple)) or not options:
            raise ValueError(f'{self.MODEL_NAME} options must be a nonempty list of {{id, text}} objects.')
        ids, texts = [], []
        for option in options:
            if not isinstance(option, dict) or option.get('id') is None or option.get('text') is None:
                raise ValueError(f'{self.MODEL_NAME} option {option!r} needs an id and a text.')
            ids.append(str(option['id']))
            texts.append(str(option['text']))

        target = row.get('target')
        gold = None
        if target is not None:
            # The Arrow JSON column arrives decoded as a dict, or as its JSON text.
            if isinstance(target, str):
                target = json.loads(target)
            missing = [option_id for option_id in ids if option_id not in target]
            if missing:
                raise ValueError(f'{self.MODEL_NAME} target {target!r} has no probability for option(s) {missing}.')
            # The target is keyed by option id: follow the option order, not the dict's.
            gold = [float(target[option_id]) for option_id in ids]
        return env, [{
            'kind': 'choice',
            'question': objective,
            'options': texts,
            'gold': gold,
        }]
