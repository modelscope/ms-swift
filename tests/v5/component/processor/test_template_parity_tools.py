# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest

from tests.v5.component.processor.test_chat_template_parity import _unwrap_official
from tests.v5.tiny import TinyModel

TOOLS = [{
    'type': 'function',
    'function': {
        'name': 'add',
        'description': 'Add two numbers.',
        'parameters': {
            'type': 'object',
            'properties': {
                'a': {
                    'type': 'integer'
                },
                'b': {
                    'type': 'integer'
                }
            },
            'required': ['a', 'b'],
        },
    },
}]
#: arguments as a DICT: both sides render inline JSON. The str-arguments form is a known
#: divergence (dev normalizes to dict; the model jinja keeps the escaped string).
CALL_TURN = {
    'role': 'assistant',
    'content': '',
    'tool_calls': [{
        'id': 'call_1',
        'type': 'function',
        'function': {
            'name': 'add',
            'arguments': {
                'a': 1,
                'b': 2
            }
        }
    }]
}

#: (template, model id) pairs with locally fetchable tokenizers and tool-capable chat_templates;
#: other families are skipped with a reason rather than silently passing.
PAIRS = [
    ('qwen2_5', 'Qwen/Qwen2.5-0.5B-Instruct'),
    # tools block after the system block + '[TOOL_CALLS]name[ARGS]{json}' calls
    ('mistral_2512', 'mistralai/Ministral-3-3B-Instruct-2512'),
]


def _tokenizer(model_id):
    from swift.model import get_model_processor

    try:
        model_dir = TinyModel.tokenizer_dir(model_id)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f'{model_id}: tokenizer not fetchable ({type(exc).__name__})')
    _, processor = get_model_processor(model_dir, load_model=False)
    tok = processor if hasattr(processor, 'apply_chat_template') else processor.tokenizer
    if getattr(tok, 'chat_template', None) is None:
        pytest.skip(f'{model_id} ships no chat_template')
    return tok


@pytest.mark.parametrize('template, model_id', PAIRS)
def test_tool_schema_renders_like_the_model_jinja(template, model_id):
    """Dev's rendered ids with a tools schema equal ``apply_chat_template(tools=...)``."""
    from swift.dev.builder import build_template
    from swift.dev.config import TemplateConfig
    from swift.dev.template import INFER

    tok = _tokenizer(model_id)
    conversation = [{'role': 'user', 'content': 'add 1 and 2'}]
    reference = _unwrap_official(
        tok.apply_chat_template(conversation, tokenize=True, add_generation_prompt=True, tools=TOOLS))
    dev_template = build_template(TemplateConfig(template=template, max_length=1024), tok)
    rendered = list(dev_template.encode({'messages': conversation, 'tools': TOOLS}, intent=INFER)['input_ids'])
    assert rendered == reference, (f'{template}: dev renders\n  {tok.decode(rendered)!r}\n'
                                   f'but the model jinja renders\n  {tok.decode(reference)!r}')


@pytest.mark.parametrize('template, model_id', PAIRS)
def test_tool_call_turn_round_trips_into_the_prompt(template, model_id):
    """An assistant tool-call turn in the history renders like the model jinja (rollout feedback path)."""
    from swift.dev.builder import build_template
    from swift.dev.config import TemplateConfig
    from swift.dev.template import TRAIN

    tok = _tokenizer(model_id)
    # The dev template requires strict (query, assistant) pairs: a tool observation rides the
    # query slot, so the trajectory is [user, tool-call, tool-result, assistant].
    conversation = [
        {
            'role': 'user',
            'content': 'add 1 and 2'
        },
        dict(CALL_TURN),
        {
            'role': 'tool',
            'name': 'add',
            'content': '3'
        },
        {
            'role': 'assistant',
            'content': 'The sum is 3.'
        },
    ]
    reference = _unwrap_official(
        tok.apply_chat_template(conversation, tokenize=True, add_generation_prompt=False, tools=TOOLS))
    dev_template = build_template(TemplateConfig(template=template, max_length=1024), tok)
    rendered = list(dev_template.encode({'messages': conversation, 'tools': TOOLS}, intent=TRAIN)['input_ids'])
    assert rendered == reference, (f'{template}: dev renders\n  {tok.decode(rendered)!r}\n'
                                   f'but the model jinja renders\n  {tok.decode(reference)!r}')
