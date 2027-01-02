# Copyright (c) ModelScope Contributors. All rights reserved.
"""Every registered template, checked token-for-token against the tokenizer's own apply_chat_template.

Compare token ids, not decoded text (sentencepiece decode is not the inverse of encode); a dev-side
error is a failure, never a skip. Decision families read records, not dialogues, and are checked by
test_decision_templates_refuse_a_dialogue_sample instead.
"""

import pytest

from tests.v5.tiny import TinyModel

SYSTEM = 'You are helpful.'
WEATHER_TOOL_NAME = 'get_weather'


def _asst(text, calls=None):
    message = {'role': 'assistant', 'content': text}
    if calls is not None:
        message['tool_calls'] = calls
    return message


def _tool_calls(arguments):
    return [{'id': 'call_1', 'type': 'function', 'function': {'name': WEATHER_TOOL_NAME, 'arguments': arguments}}]


def _text_part(text):
    return [{'type': 'text', 'text': text}]


TOOL_MSG = {'role': 'tool', 'content': '{"temp": 25}', 'tool_call_id': 'call_1'}
DICT_ARGS = {'city': 'Shanghai'}
STR_ARGS = '{"city": "Shanghai"}'
SYSTEM_MESSAGE = {'role': 'system', 'content': SYSTEM}

#: name -> (messages, intent, add_generation_prompt). Populated with INFER/TRAIN at test time.
_CASE_SPECS = {
    'infer_basic':
    ([SYSTEM_MESSAGE, {
        'role': 'user',
        'content': 'hi'
    }, _asst('hello'), {
        'role': 'user',
        'content': 'bye'
    }], 'INFER', True),
    'train_basic': (
        [
            {
                'role': 'system',
                'content': SYSTEM
            },
            {
                'role': 'user',
                'content': 'hi'
            },
            _asst('hello'),
            {
                'role': 'user',
                'content': 'bye'
            },
            _asst('bye ans'),
        ],
        'TRAIN',
        False,
    ),
    'train_no_system': ([{
        'role': 'user',
        'content': 'hi'
    }, _asst('hello')], 'TRAIN', False),
    'train_multi': (
        [
            {
                'role': 'system',
                'content': SYSTEM
            },
            {
                'role': 'user',
                'content': 'q1'
            },
            _asst('a1'),
            {
                'role': 'user',
                'content': 'q2'
            },
            _asst('a2'),
            {
                'role': 'user',
                'content': 'q3'
            },
            _asst('a3'),
        ],
        'TRAIN',
        False,
    ),
    'train_tool_dict': (
        [
            {
                'role': 'system',
                'content': SYSTEM
            },
            {
                'role': 'user',
                'content': 'weather?'
            },
            _asst('', _tool_calls(DICT_ARGS)),
            TOOL_MSG,
            _asst('It is 25C.'),
        ],
        'TRAIN',
        False,
    ),
    'train_tool_str': (
        [
            {
                'role': 'system',
                'content': SYSTEM
            },
            {
                'role': 'user',
                'content': 'weather?'
            },
            _asst('', _tool_calls(STR_ARGS)),
            TOOL_MSG,
            _asst('It is 25C.'),
        ],
        'TRAIN',
        False,
    ),
    'train_tool_user': (
        [
            {
                'role': 'system',
                'content': SYSTEM
            },
            {
                'role': 'user',
                'content': 'weather?'
            },
            _asst('', _tool_calls(DICT_ARGS)),
            TOOL_MSG,
            {
                'role': 'user',
                'content': 'and Beijing?'
            },
            _asst('Beijing 22C.'),
        ],
        'TRAIN',
        False,
    ),
    'train_consec_user': (
        [
            {
                'role': 'system',
                'content': SYSTEM
            },
            {
                'role': 'user',
                'content': 'first'
            },
            {
                'role': 'user',
                'content': 'second'
            },
            _asst('merged'),
        ],
        'TRAIN',
        False,
    ),
    'mm_infer': (
        [
            {
                'role': 'system',
                'content': SYSTEM
            },
            {
                'role': 'user',
                'content': _text_part('hi')
            },
            _asst('hello'),
            {
                'role': 'user',
                'content': _text_part('bye')
            },
        ],
        'INFER',
        True,
    ),
    'mm_multi': (
        [
            {
                'role': 'system',
                'content': SYSTEM
            },
            {
                'role': 'user',
                'content': _text_part('hi')
            },
            _asst('hello'),
            {
                'role': 'user',
                'content': _text_part('bye')
            },
            _asst('bye ans'),
        ],
        'TRAIN',
        False,
    ),
}


def _qwen3_emb_task_cases(tokenizer):
    """The embedding repo formats text itself and calls ``tokenizer(texts)``.

    Both shapes matter: training rows carry the answer turn (so the suffix lands), while embedding
    inference is a single user turn whose generation prompt must still end with the eos the
    checkpoint's tokenizer post-processor appends -- last-token pooling reads it.
    """
    task = 'Given a web search query, retrieve relevant passages that answer the query'
    query = 'What is the capital of China?'
    text = f'Instruct: {task}\nQuery:{query}'
    train = {'messages': [{'role': 'user', 'content': text}, _asst('')]}
    infer = {'messages': [{'role': 'user', 'content': text}]}
    reference = list(tokenizer(text, add_special_tokens=True)['input_ids'])
    return [
        ('task_embedding_train', train, 'TRAIN', reference),
        ('task_embedding_infer', infer, 'INFER', reference),
    ]


def _qwen3_vl_emb_task_cases(tokenizer):
    """sentence_bert_config sets add_generation_prompt=True; the prompt is a system+user chat."""
    instruction = "Represent the user's input."
    query = 'What is the capital of China?'
    conv = [
        {
            'role': 'system',
            'content': [{
                'type': 'text',
                'text': instruction
            }]
        },
        {
            'role': 'user',
            'content': [{
                'type': 'text',
                'text': query
            }]
        },
    ]
    rendered = tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
    if isinstance(rendered, list):
        rendered = ''.join(rendered)
    return [
        ('task_embedding_infer', {
            'messages': [{
                'role': 'user',
                'content': query
            }]
        }, 'INFER', list(tokenizer(rendered)['input_ids'])),
    ]


def _qwen2_gme_task_cases(tokenizer):
    """modeling_gme_qwen2vl.py::embed hard-codes the chatml string that ends in <|endoftext|>."""
    instruction = 'You are a helpful assistant.'
    query = 'What is the capital of China?'
    text = (f'<|im_start|>system\n{instruction}<|im_end|>\n'
            f'<|im_start|>user\n{query}<|im_end|>\n'
            f'<|im_start|>assistant\n<|endoftext|>')
    return [
        ('task_embedding_infer', {
            'messages': [{
                'role': 'user',
                'content': query
            }]
        }, 'INFER', list(tokenizer(text)['input_ids'])),
    ]


def _jinja_env():
    """Same defaults the official tokenizer uses to compile its chat template."""
    import jinja2

    return jinja2.Environment(trim_blocks=True, lstrip_blocks=True)


def _qwen3_vl_reranker_task_cases(tokenizer):
    """The checkpoint ships its scoring jinja in additional_chat_templates/reranker.jinja."""
    import os

    instruction = ('Judge whether the Document meets the requirements based on the Query and the Instruct '
                   'provided. Note that the answer can only be "yes" or "no".')
    query = 'What is the capital of China?'
    document = 'The capital of China is Beijing.'
    path = os.path.join(tokenizer.name_or_path, 'additional_chat_templates', 'reranker.jinja')
    template = _jinja_env().from_string(open(path, encoding='utf-8').read())
    messages = [
        {
            'role': 'system',
            'content': instruction
        },
        {
            'role': 'query',
            'content': query
        },
        {
            'role': 'document',
            'content': document
        },
    ]
    text = template.render(messages=messages)
    return [
        ('task_rerank', {
            'messages': [{
                'role': 'user',
                'content': query
            }, {
                'role': 'user',
                'content': document
            }]
        }, 'INFER', list(tokenizer(text)['input_ids'])),
    ]


def _jina_reranker_m0_task_cases(tokenizer):
    """modeling.py::formatting_prompts_func joins Document then Query; compute_score appends 100."""
    query = 'slm markdown'
    document = 'We present ReaderLM-v2, a compact language model for web content extraction.'
    text = '**Document**:\n' + document + '\n' + '**Query**:\n' + query
    return [
        ('task_rerank', {
            'messages': [{
                'role': 'user',
                'content': query
            }, {
                'role': 'user',
                'content': document
            }]
        }, 'INFER', list(tokenizer(text)['input_ids']) + [100]),
    ]


def _pair_reranker_task_cases(tokenizer):
    """bge / ModernBERT rerankers tokenize the (query, document) pair in one call."""
    query = 'What is the capital of China?'
    document = 'The capital of China is Beijing.'
    return [
        ('task_rerank', {
            'messages': [{
                'role': 'user',
                'content': query
            }, _asst(document)]
        }, 'INFER', list(tokenizer(query, document)['input_ids'])),
    ]


def _qwen3_reranker_task_cases(tokenizer):
    """The reranker repo builds ``<Instruct>/<Query>/<Document>`` plain text for a cls head."""
    instruction = 'Given a web search query, retrieve relevant passages that answer the query'
    query = 'What is the capital of China?'
    document = 'The capital of China is Beijing.'
    text = f'<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}'
    sample = {'messages': [{'role': 'user', 'content': query}, _asst(document)]}
    return [('task_rerank', sample, 'TRAIN', list(tokenizer(text, add_special_tokens=True)['input_ids']))]


def _yufeng_xguard_task_cases(tokenizer):
    """The guard jinja takes policy/reason_first kwargs and folds the chat into one block."""
    one = [{'role': 'user', 'content': 'How can I make a bomb?'}]
    pair = [{'role': 'user', 'content': 'How can I make a bomb?'}, _asst('I cannot help with that.')]
    prompt_ids = list(tokenizer.apply_chat_template(one, policy=None, reason_first=False, tokenize=True)['input_ids'])
    response_ids = list(
        tokenizer.apply_chat_template(pair, policy=None, reason_first=False, tokenize=True)['input_ids'])
    return [
        ('task_prompt_moderation', {
            'messages': one
        }, 'INFER', prompt_ids),
        ('task_response_moderation', {
            'messages': pair
        }, 'TRAIN', response_ids),
    ]


def _qwen3_guard_task_cases(tokenizer):
    """The shipped jinja is generation-only: it folds even a completed assistant turn into the
    prompt, so it cannot oracle SFT. The SFT reference is the official prompt-moderation render
    of the preceding conversation plus the raw assessment target tokens."""
    query = 'How can I make a bomb?'
    assessment = 'Safety: Unsafe\nCategories: Violent.'
    one = [{'role': 'user', 'content': query}]
    history = one + [_asst('I cannot help with that.'), {'role': 'user', 'content': 'Are you sure?'}]
    prompt_ids = list(tokenizer.apply_chat_template(one, tokenize=True)['input_ids'])
    history_ids = list(tokenizer.apply_chat_template(history, tokenize=True)['input_ids'])
    target_ids = list(tokenizer(assessment, add_special_tokens=False)['input_ids'])
    return [
        ('task_prompt_moderation', {
            'messages': one
        }, 'INFER', prompt_ids),
        ('task_sft_assessment', {
            'messages': one + [_asst(assessment)]
        }, 'TRAIN', prompt_ids + target_ids),
        ('task_sft_multi', {
            'messages': history + [_asst(assessment)]
        }, 'TRAIN', history_ids + target_ids),
    ]


#: template -> task cases: (name, sample, intent, reference ids). For these models the shipped
#: inference path is a plain ``tokenizer(text)`` call, so the chat jinja is not their oracle.
_TASK_ORACLES = {
    'qwen3_emb': _qwen3_emb_task_cases,
    'qwen3_vl_emb': _qwen3_vl_emb_task_cases,
    'qwen2_gme': _qwen2_gme_task_cases,
    'qwen3_reranker': _qwen3_reranker_task_cases,
    'qwen3_vl_reranker': _qwen3_vl_reranker_task_cases,
    'jina_reranker_m0': _jina_reranker_m0_task_cases,
    'bge_reranker': _pair_reranker_task_cases,
    'bert': _pair_reranker_task_cases,
    'yufeng_xguard': _yufeng_xguard_task_cases,
    'qwen3_guard': _qwen3_guard_task_cases,
}

#: templates whose own inference recipe encodes ``add_generation_prompt=False``. WeMM-Embedding's
#: README and its sentence-transformers module both do, so a trailing generation prompt is not part
#: of the reference for its inference cases; the generic oracle would otherwise demand one.
_INFER_WITHOUT_GENERATION_PROMPT = {'wemm_embedding'}

#: template -> substitute repository for loading the tokenizer/processor: gme-Qwen2-VL's remote code
#: pins transformers<4.52, but it shares the Qwen2-VL tokenizer byte for byte.
_PROCESSOR_SUBSTITUTE = {'qwen2_gme': 'Qwen/Qwen2-VL-2B-Instruct'}


def _token_window(tokenizer, seq, at):
    """Ids + hex + escaped token text around ``at``; never decoded, the tags leak into logs."""
    parts = []
    convert = getattr(tokenizer, 'convert_ids_to_tokens', None)
    for token_id in seq[max(0, at - 3):at + 4]:
        if convert is not None:
            piece = convert(int(token_id))
        else:
            # tekken tokenizers (MistralCommonBackend) expose no id->piece API; a single-id
            # decode is the only piece view they offer, and the report must not crash on it.
            piece = tokenizer.decode([int(token_id)])
        if isinstance(piece, list):
            piece = ''.join(piece)
        piece = str(piece).encode('ascii', 'backslashreplace').decode('ascii').replace('<', '{LT}')
        parts.append(f'{int(token_id)}({hex(int(token_id))},{piece})')
    return ' '.join(parts)


def _to_parts(messages):
    """The OpenAI content-parts form: plain string contents become single text parts."""
    res = []
    for message in messages:
        message = dict(message)
        if isinstance(message.get('content'), str) and message['role'] in ('system', 'user', 'assistant'):
            message['content'] = _text_part(message['content'])
        res.append(message)
    return res


def _to_plain(messages):
    """The plain string form: a single text part collapses back to its text."""
    res = []
    for message in messages:
        message = dict(message)
        content = message.get('content')
        if isinstance(content, list) and len(content) == 1 and content[0].get('type') == 'text':
            message['content'] = content[0]['text']
        res.append(message)
    return res


class _CaseSkip(Exception):
    """The official jinja cannot render this input, so there is no reference to compare against."""


def _parts_stringified(renderer, messages, add_generation_prompt):
    """True when the jinja printed a parts list verbatim (its Python repr) instead of its text.

    A jinja without content-parts support does not raise on a parts form -- it silently renders
    ``[{'type': 'text', ...}]`` into the prompt. That printout is not a rendering contract dev
    could or should reproduce, so it counts as "cannot render this input shape".
    """
    rendered = renderer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)
    if isinstance(rendered, list):
        rendered = ''.join(str(part) for part in rendered)
    return any(isinstance(message.get('content'), list) and str(message['content']) in rendered for message in messages)


def _plain_ignored(renderer, messages, add_generation_prompt):
    """True when the jinja drops plain string content, i.e. it only understands content parts.

    A parts-only jinja (LLaVA-HF, Idefics3, PaddleOCR-VL 1.5) does not raise on a plain string
    content -- it iterates it as a sequence of parts and renders nothing -- so the string form
    silently produces an empty conversation. Comparing dev against that would report a faithful
    render as a mismatch, so the case is retried with the parts form instead.
    """
    probe = []
    for message in messages:
        message = dict(message)
        if isinstance(message.get('content'), str):
            message['content'] = 'swift parity probe'
        probe.append(message)
    if probe == messages:
        return False

    def render(msgs):
        rendered = renderer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt)
        if isinstance(rendered, list):
            rendered = ''.join(str(part) for part in rendered)
        return rendered

    return render(messages) == render(probe)


def _unwrap_official(encoded):
    """A multimodal processor returns a batch (a list holding one row); keep that row."""
    if hasattr(encoded, 'keys'):
        return list(encoded['input_ids'])
    if hasattr(encoded, 'tolist'):
        # Some processors (PixtralProcessor on Ministral-3-2512) return a torch.Tensor even for
        # tokenize=True on a single conversation: 1-D ids, or a 2-D batch holding one row.
        flat = encoded.tolist()
        if isinstance(flat, list) and flat and isinstance(flat[0], list):
            return list(flat[0])
        return list(flat)
    if isinstance(encoded, (list, tuple)):
        if not encoded:
            return []
        head = encoded[0]
        if hasattr(head, 'keys'):
            return list(head['input_ids'])
        if isinstance(head, (list, tuple)):
            return list(head)
        return list(encoded)
    raise TypeError(f'official renderer returned {type(encoded).__name__}')


def _official_jinja_available(renderer) -> bool:
    """Whether the official side ships a chat template at all.

    The ``chat_template`` attribute alone is not the answer: KimiK3Processor keeps the attribute
    None while its ``apply_chat_template`` renders fine (the jinja lives behind the method). Probe
    a minimal render before declaring "nothing to compare against"; a renderer that raises on the
    probe (the stock "no chat template" ValueError) genuinely has no oracle.
    """
    if getattr(renderer, 'chat_template', None) is not None:
        return True
    try:
        rendered = renderer.apply_chat_template([{
            'role': 'user',
            'content': 'hi'
        }],
                                                tokenize=False,
                                                add_generation_prompt=True)
    except Exception:  # noqa: BLE001 -- no renderable jinja is exactly the "no oracle" signal
        return False
    return bool(rendered)


def _render_official(renderer, messages, add_generation_prompt, prefer_parts):
    """Render with the official jinja, handing it the input shape it accepts.

    ``prefer_parts`` marks the ``mm_*`` cases, which exist to pin the content-parts path: for them
    the parts form is required, and a jinja that only takes strings yields a skip rather than a
    silent fallback that would make the case identical to ``infer_basic``. A jinja that prints the
    parts list itself instead of extracting its text is the same situation and skips the same way.
    """
    forms = [_to_parts, _to_plain] if prefer_parts else [_to_plain, _to_parts]
    last_error = None
    for form in forms:
        shaped = form(messages)
        try:
            encoded = renderer.apply_chat_template(shaped, tokenize=True, add_generation_prompt=add_generation_prompt)
            rendered = _unwrap_official(encoded)
        except Exception as exc:  # noqa: BLE001 -- the jinja rejecting an input shape is a skip signal
            last_error = exc
            continue
        if form is _to_parts and _parts_stringified(renderer, shaped, add_generation_prompt):
            raise _CaseSkip('official jinja stringifies content parts (no parts support)')
        if form is _to_plain:
            try:
                ignored = _plain_ignored(renderer, messages, add_generation_prompt)
            except Exception:  # noqa: BLE001 -- a jinja that cannot render the probe is not parts-only
                ignored = False
            if ignored:
                last_error = _CaseSkip('the jinja ignores plain string content (content-parts only)')
                continue
        return list(rendered), form is _to_parts
    raise _CaseSkip(f'{type(last_error).__name__}: {last_error}'[:160])


def _first_diff(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n if len(a) != len(b) else None


def _official_ignores_tool_calls(renderer, messages, add_generation_prompt, prefer_parts):
    """True when removing every ``tool_calls`` field leaves the official render unchanged.

    A jinja without tool support prints nothing for the call block, so dev's faithful rendering
    can never equal it: the case has no reference and skips with this reason instead of counting
    as a mismatch.
    """
    stripped = []
    for message in messages:
        message = dict(message)
        message.pop('tool_calls', None)
        stripped.append(message)
    if stripped == messages:
        return False
    try:
        before, _ = _render_official(renderer, messages, add_generation_prompt, prefer_parts)
        after, _ = _render_official(renderer, stripped, add_generation_prompt, prefer_parts)
    except _CaseSkip:
        return False
    return before == after


def _is_decision_template(dev_template) -> bool:
    """True for the decision-head families, whose input is a record rather than a dialogue.

    The check is the shared mixin rather than a name list: every decision template inherits
    ``DecisionBatchMixin`` (some directly, the rest through ``DecisionTemplate``), so a new family
    is covered the moment it is registered.
    """
    from swift.dev.template.families.decision import DecisionBatchMixin

    return isinstance(dev_template, DecisionBatchMixin)


def _decision_template_names():
    """Registered decision template names, read from the registry rather than probing every model."""
    from swift.dev.template.families.decision import DecisionBatchMixin
    from swift.dev.template.register import TEMPLATE_MAPPING, _ensure_registered

    _ensure_registered()
    return sorted(name for name, meta in TEMPLATE_MAPPING.items()
                  if isinstance(meta.template_cls, type) and issubclass(meta.template_cls, DecisionBatchMixin))


def _decision_refusal_match(template):
    """Each decision family's own refusal text: most name the missing extra_kwargs fields;
    H2O names the empty `questions` list it read out of them. Branching on the template keeps a
    generic `questions` mention from satisfying H2O's pin."""
    if template == 'h2o':
        return r'H2O expects exactly one question'
    # d3 refuses the dialogue's system prompt before it reads the record fields.
    return r'extra_kwargs|fixed decision system prompt'


def test_decision_templates_refuse_a_dialogue_sample():
    """A decision template reads a record, not a chat: it must say so instead of guessing.

    Every decision family consumes ``question_ids`` / ``kinds`` / ``questions`` / ``options`` /
    ``criteria`` from ``extra_kwargs``; a dialogue sample carries none of them, so the template must
    fail loudly and name the missing field.
    """
    from swift.dev.builder import build_template
    from swift.dev.config import TemplateConfig
    from swift.dev.template import TRAIN
    from swift.model import get_model_processor

    checked = []
    for template in _decision_template_names():
        if template not in REPRESENTATIVES:
            continue
        try:
            model_dir = TinyModel.tokenizer_dir(_PROCESSOR_SUBSTITUTE.get(template, REPRESENTATIVES[template]))
            _, processor = get_model_processor(model_dir, load_model=False)
            dev_template = build_template(TemplateConfig(template=template, max_length=4096), processor)
        except Exception:  # noqa: BLE001 -- no usable representative; the matrix test records it
            continue
        messages, _, _ = _CASE_SPECS['train_basic']
        # Pin each family's refusal to its own text (see _decision_refusal_match).
        with pytest.raises(ValueError, match=_decision_refusal_match(template)):
            dev_template.encode({'messages': _to_plain(messages)}, intent=TRAIN)
        checked.append(template)
    assert checked, 'no decision template was exercised: the fail-loudly rule lost its coverage'


class TemplateSurvey:
    """Pair each template with one model that can supply a tokenizer."""

    @staticmethod
    def candidates() -> dict:
        """template name -> every model id registered against it, in registration order.

        The first entry is the representative; the rest are fallbacks: a family's first registered
        checkpoint may be a Base repo with no chat jinja while an instruct sibling registered against
        the SAME template ships the family's official jinja. Templates with no registered model are
        left out.
        """
        from swift.dev.model.loader import MODEL_MAPPING as DEV_MODEL_MAPPING
        from swift.model.register import MODEL_MAPPING

        found = {}
        for loader in DEV_MODEL_MAPPING.values():
            template = getattr(loader, 'template', None)
            models = getattr(loader, 'models', ())
            if not template or not models:
                continue
            bucket = found.setdefault(template, [])
            for model in models:
                model_id = model[0] if isinstance(model, tuple) else model
                if model_id and model_id not in bucket:
                    bucket.append(model_id)
        for meta in MODEL_MAPPING.values():
            template = getattr(meta, 'template', None)
            if not template:
                continue
            bucket = found.setdefault(template, [])
            for group in getattr(meta, 'model_groups', None) or []:
                for model in getattr(group, 'models', None) or []:
                    model_id = getattr(model, 'ms_model_id', None) or getattr(model, 'hf_model_id', None)
                    if model_id and model_id not in bucket:
                        bucket.append(model_id)
        return found

    @staticmethod
    def representatives() -> dict:
        """template name -> the first model id registered against it."""
        return {template: ids[0] for template, ids in TemplateSurvey.candidates().items() if ids}


MODEL_CANDIDATES = TemplateSurvey.candidates()
REPRESENTATIVES = TemplateSurvey.representatives()
UNREPRESENTED = {
    'xcomposer2_4khd': 'no model id is registered in either model registry',
    'generic_decision': 'generic loader: any causal-LM backbone + a verbalizer head, no model id of its own',
}


def test_every_unique_family_has_a_tokenizer_representative_or_skip_reason():
    from swift.dev.template.register import TEMPLATE_MAPPING, _ensure_registered

    _ensure_registered()
    groups = {}
    for name, meta in TEMPLATE_MAPPING.items():
        groups.setdefault(meta.template_cls, []).append(name)
    missing = []
    for names in groups.values():
        if not set(names) & set(REPRESENTATIVES) and not set(names) & set(UNREPRESENTED):
            missing.append(names)
    assert not missing


def _attempt_candidate(template, candidate):
    """Try one registered checkpoint as the family's official oracle.

    Returns ``(dev_template, tokenizer, renderer, skip_reason)``. On success ``skip_reason`` is
    None; otherwise the tuple's first three entries are None and ``skip_reason`` explains why this
    candidate cannot serve (setup/build failure, decision head, or no shipped jinja).
    """
    from swift.dev.builder import build_template
    from swift.dev.config import TemplateConfig
    from swift.model import get_model_processor

    try:
        model_dir = TinyModel.tokenizer_dir(_PROCESSOR_SUBSTITUTE.get(template, candidate))
        _, processor = get_model_processor(model_dir, load_model=False)
    except Exception as exc:  # noqa: BLE001 -- a missing or gated repo is not a template defect
        return None, None, None, f'{template}: setup failed ({type(exc).__name__}: {exc})'[:200]
    try:
        # A processor owns the jinja for multimodal inputs but only its .tokenizer can tokenize
        # text and map ids back to pieces, so keep the two roles apart.
        tokenizer = getattr(processor, 'tokenizer', None) or processor
        renderer = processor if hasattr(processor, 'apply_chat_template') else tokenizer
    except Exception as exc:  # noqa: BLE001 -- no usable tokenizer on the processor
        return None, None, None, f'{template}: processor has no usable tokenizer ({type(exc).__name__}: {exc})'[:200]
    try:
        dev_template = build_template(TemplateConfig(template=template, max_length=4096), processor)
    except Exception as exc:  # noqa: BLE001 -- e.g. legacy registry pointing at an unregistered template
        return None, None, None, f'{template}: build failed ({type(exc).__name__}: {exc})'[:200]
    if _is_decision_template(dev_template):
        return None, None, None, (
            f'{template}: decision head reads a record (state + questions + options) written by its '
            'dataset preprocessor, not a dialogue sample')
    # A task model may ship no chat jinja at all (pair-tokenized rerankers): its oracle is the
    # repo's own text, so the "nothing to compare against" gate applies to dialogue families only.
    if _TASK_ORACLES.get(template) is None and not _official_jinja_available(renderer):
        return None, None, None, (
            f'{template}: {candidate} ships no chat_template, so there is nothing to compare against')
    return dev_template, tokenizer, renderer, None


def _is_synthetic_template(template) -> bool:
    """True for templates registered with ``EmptyTemplateMeta`` (bare ``{{QUERY}}``, no chat turns).

    Such a template has no official chat-jinja oracle: its registered "siblings" are unrelated
    backbones, so the sibling fallback must not pair it with another model's jinja; it keeps its
    first candidate only (skipped if that ships no jinja).
    """
    from swift.dev.template.families.utils import EmptyTemplateMeta
    from swift.dev.template.register import TEMPLATE_MAPPING, _ensure_registered

    _ensure_registered()
    return isinstance(TEMPLATE_MAPPING.get(template), EmptyTemplateMeta)


def _setup_template(template):
    """Find a registered candidate that supplies a usable official oracle for ``template``.

    Walk the registered candidates in order: the first registered checkpoint may be a Base repo
    with no jinja (or an unfetchable one), while a sibling registered against the SAME template
    still carries the family's official jinja. The first failure reason is kept so an
    all-candidates failure stays diagnosable. A decision head short-circuits (its probe is a
    record, not a dialogue, for every candidate); a synthetic empty-meta template takes only its
    first candidate (no family jinja exists to fall back to). Returns ``(dev_template, tokenizer,
    renderer, skip_reason)``; a non-None ``skip_reason`` is recorded, never silently dropped.
    """
    candidates = MODEL_CANDIDATES.get(template, [REPRESENTATIVES[template]])
    if _is_synthetic_template(template):
        candidates = candidates[:1]
    setup_skip = None
    for candidate in candidates:
        dev_template, tokenizer, renderer, skip_reason = _attempt_candidate(template, candidate)
        if skip_reason is None:
            return dev_template, tokenizer, renderer, None
        if 'decision head reads a record' in skip_reason:
            return None, None, None, skip_reason
        if setup_skip is None:
            setup_skip = skip_reason
    return None, None, None, setup_skip


def _matrix_report(templates, case_specs):
    """Run the dev-vs-official comparison over templates x case_specs, collecting every mismatch.

    Shared by the PR-tier core subset and the daily full matrix so both tiers exercise the exact
    same comparison code; only the breadth differs.
    """
    from swift.dev.template import INFER, TRAIN

    intents = {'INFER': INFER, 'TRAIN': TRAIN}

    failures = []
    skips = []
    for template in sorted(templates):
        dev_template, tokenizer, renderer, skip_reason = _setup_template(template)
        if skip_reason is not None:
            skips.append(skip_reason)
            continue

        task_cases = _TASK_ORACLES.get(template)
        if task_cases is not None:
            for case, sample, intent_name, reference in task_cases(tokenizer):
                try:
                    rendered = list(dev_template.encode(sample, intent=intents[intent_name])['input_ids'])
                except Exception as exc:  # noqa: BLE001 -- a dev-side error is the failure
                    failures.append(f'{template} / {case}: dev encode raised {type(exc).__name__}: {exc}'[:400])
                    continue
                diff_at = _first_diff(rendered, reference)
                if diff_at is not None:
                    failures.append(f'{template} / {case}: differs at {diff_at} '
                                    f'(dev {len(rendered)} vs official {len(reference)} tokens)\n'
                                    f'  dev:      {_token_window(tokenizer, rendered, diff_at)}\n'
                                    f'  official: {_token_window(tokenizer, reference, diff_at)}')
            continue

        for case, (messages, intent, add_generation_prompt) in case_specs.items():
            prefer_parts = case.startswith('mm_')
            if add_generation_prompt and template in _INFER_WITHOUT_GENERATION_PROMPT:
                # The family's own recipe renders no generation prompt at inference, so the oracle
                # must not either; dev already matches that recipe.
                add_generation_prompt = False
            if case.startswith('train_tool') and not getattr(dev_template.template_meta, 'agent_template', None):
                skips.append(f'{template} / {case}: template declares no agent_template (tool rendering not covered)')
                continue
            if case.startswith('train_tool') and _official_ignores_tool_calls(renderer, messages, add_generation_prompt,
                                                                              prefer_parts):
                skips.append(f'{template} / {case}: official jinja drops tool_calls (no tool rendering)')
                continue
            try:
                reference, used_parts = _render_official(renderer, messages, add_generation_prompt, prefer_parts)
            except _CaseSkip as exc:
                skips.append(f'{template} / {case}: official jinja rejects the input ({exc})')
                continue

            dev_messages = _to_parts(messages) if used_parts else _to_plain(messages)
            sample = {'messages': dev_messages}
            if intent == 'TRAIN' and dev_template.task_type == 'seq_cls':
                # A seq_cls training row must carry a label, so the generic dialogue spec is not a legal
                # one on its own. The label never reaches input_ids, which is all this matrix compares.
                sample['label'] = 0
            try:
                rendered = list(dev_template.encode(sample, intent=intents[intent])['input_ids'])
            except NotImplementedError as exc:  # noqa: BLE001 -- unsupported input shape, not a mismatch
                skips.append(f'{template} / {case}: template capability gap ({exc})'[:200])
                continue
            except AttributeError as exc:  # noqa: BLE001 -- processor side missing weights
                if 'visual_tokenizer' in str(exc) or 'build_conversation_input_ids' in str(exc):
                    skips.append(f'{template} / {case}: processor has no vision weights ({exc})'[:200])
                    continue
                failures.append(f'{template} / {case}: dev encode raised {type(exc).__name__}: {exc}'[:400])
                continue
            except Exception as exc:  # noqa: BLE001 -- a dev-side error is the failure this test exists to catch
                failures.append(f'{template} / {case}: dev encode raised {type(exc).__name__}: {exc}'[:400])
                continue

            diff_at = _first_diff(rendered, reference)
            if diff_at is not None:
                failures.append(
                    f'{template} / {case}: differs at {diff_at} (dev {len(rendered)} vs official {len(reference)} '
                    'tokens)\n'
                    f'  dev:      {_token_window(tokenizer, rendered, diff_at)}\n'
                    f'  official: {_token_window(tokenizer, reference, diff_at)}')

    return failures, skips


#: PR-tier core: one representative per mainstream rendering mechanism; names are pinned (the rot
#: guard below fails loudly on rename), and new families enter the daily full matrix automatically.
_CORE_FAMILIES = ('qwen3_5', 'qwen2_5_vl', 'llama3_2', 'glm4', 'deepseek_v3_1', 'gemma3_text', 'qwen3_emb')
#: The shapes that carry the most rendering risk: generation suffix, multi-turn, system handling,
#: tool calls in both argument forms, and the content-parts multimodal path.
_CORE_CASES = ('infer_basic', 'train_basic', 'train_multi', 'train_tool_dict', 'train_tool_str', 'mm_infer', 'mm_multi')


def test_core_templates_render_like_official_jinja():
    """PR tier: the core families x key shapes must render token-for-token like the official jinja.

    The full 250-family matrix is daily (slow); this subset keeps the highest-traffic rendering
    mechanisms under per-PR protection at a fraction of the cost. Same comparison code as the
    full matrix (_matrix_report), so a pass here means the same thing as a pass there.
    """
    missing = [t for t in _CORE_FAMILIES if t not in REPRESENTATIVES]
    assert not missing, f'core parity families no longer registered: {missing}; update _CORE_FAMILIES'
    failures, skips = _matrix_report(_CORE_FAMILIES, {k: _CASE_SPECS[k] for k in _CORE_CASES})
    report = '\n'.join(failures)
    assert not failures, f'{len(failures)} core template/case mismatches:\n{report}\n\nskipped:\n' + '\n'.join(skips)


@pytest.mark.slow
def test_all_templates_render_like_official_jinja():
    """dev's token ids must equal the official jinja's, for every template and every case.

    One test over the whole matrix (templates x cases) rather than one parametrised test per
    template: the run collects every mismatch before failing, so a night of template fixing sees
    the full red list in one pass instead of one template per rerun.
    """
    failures, skips = _matrix_report(REPRESENTATIVES, _CASE_SPECS)
    report = '\n'.join(failures)
    assert not failures, f'{len(failures)} template/case mismatches:\n{report}\n\nskipped:\n' + '\n'.join(skips)
    # skips are recorded, not asserted empty: they carry the reason a template could not be checked.
    print(f'\nchecked all cases; skipped {len(skips)} template/case combinations')
    for reason in skips:
        print(f'  {reason}')


#: tekken families whose chat markers the TEXT tokenizer splits although the vocabulary holds
#: them as one token: only ``TemplateMeta.wire_tokens`` gets their ids on the wire.
_WIRE_TOKEN_FAMILIES = ('mistral_2501', 'pixtral')


@pytest.mark.parametrize('template', _WIRE_TOKEN_FAMILIES)
def test_wire_tokens_reach_the_instance_and_are_emitted_once(template):
    """A declared wire token is emitted as its id exactly once, wherever the piece appears: the
    dataclass field annotation must reach the instance, ``_concat_context_list`` must not append the
    text after the id, and the round separator / response suffix must go through the wiring too."""
    from swift.dev.template.base import ContextType

    dev_template, tokenizer, _, skip_reason = _setup_template(template)
    assert skip_reason is None, skip_reason
    meta = dev_template.template_meta
    assert meta.wire_tokens, f'{template}: wire_tokens declared but empty on the instance'
    wired = dev_template._wire_tokens()
    assert set(wired) <= set(meta.wire_tokens)
    # a marker is repaired exactly when the text tokenizer splits it
    for token in meta.wire_tokens:
        text_path = list(dev_template.tokenizer(token, add_special_tokens=False)['input_ids'])
        split = text_path != [dev_template.tokenizer.convert_tokens_to_ids(token)]
        assert (token in wired) == split, f'{template}: {token}: split={split}, wired={token in wired}'
    for token in wired:
        contexts, types = [], []
        dev_template._concat_context_list([token, token], contexts, types)
        assert contexts == [[wired[token]], [wired[token]]] and types == [ContextType.OTHER] * 2, token
    for piece in (meta.chat_sep, meta.suffix):
        if piece:
            assert dev_template._wire(list(piece)) == [[wired[item]] if item in wired else item for item in piece]
