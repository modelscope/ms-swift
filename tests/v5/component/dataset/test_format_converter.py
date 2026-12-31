# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import os
import pytest
from datasets import Dataset as HfDataset
from typing import Any, Dict, List


def test_gsm8k_grpo_preprocessor_keeps_the_reference_answer():
    """Every row must survive conversion, and the reward reference must equal the assistant turn."""
    from swift.dev.dataset.loader.llm import Gsm8kGRPOPreprocessor

    rows = [{
        'query': '1+1?',
        'answer': '#### 2'
    }, {
        'query': '2+2?',
        'answer': '#### 4'
    }, {
        'query': '3+3?',
        'answer': '#### 6'
    }]
    raw = HfDataset.from_list(rows)
    converted = Gsm8kGRPOPreprocessor()(raw, num_proc=1, load_from_cache_file=False)
    assert len(converted) == 3, 'every row must survive: the reference answer is what the reward reads'
    for row, source in zip(converted, rows):
        expected = source['answer'].split('####')[-1].strip()
        assistant = row['messages'][-1]['content']
        assert assistant.endswith(expected)  # the assistant turn is the worked solution
        user_data = dict(row['user_data'])
        assert user_data['solution'] == assistant  # and the reward's reference is the SAME answer
        assert row['messages'][0]['content'].startswith(source['query'])


def test_solution_column_survives_as_reward_reference():
    """A legacy dataset using ``solution`` as both response and reward reference keeps the column."""
    got = convert_rows([{'problem': '1+1?', 'solution': '2'}])
    assert got[0]['messages'][-1]['content'] == '2'
    assert got[0]['solution'] == '2'


MODEL = os.environ.get('SWIFT_TEST_MODEL', '/mnt/workspace/yzhao/tastelikefeet/Qwen3.5-4B-CM-v2')
MODEL_TYPE = os.environ.get('SWIFT_TEST_MODEL_TYPE', 'qwen3_5')

needs_model = pytest.mark.skipif(not os.path.isdir(MODEL), reason=f'no local model at {MODEL}')


def convert_rows(rows: List[Dict[str, Any]], **kwargs) -> List[Dict[str, Any]]:
    """Run the default Preprocessor over rows via a real map; returns rows with null columns dropped."""
    from swift.dev.dataset import Preprocessor
    processed = Preprocessor(**kwargs)(HfDataset.from_list(rows), load_from_cache_file=False)
    return [{key: value for key, value in row.items() if value is not None} for row in processed]


@pytest.fixture(scope='module')
def processor():
    from swift.model import get_model_processor
    return get_model_processor(MODEL, load_model=False, model_type=MODEL_TYPE)[1]


def build_template(processor, max_length=8192):
    from swift.template import get_template
    template = get_template(processor, template_type='qwen2_5', max_length=max_length)
    template.set_mode('train')
    return template


# ---- the factory: resolution order -----------------------------------------------------------


def test_list_formats_is_in_detection_order():
    from swift.dev.dataset.format_converter import list_formats

    # Lowest priority first -- the order the factory asks detectors in.
    assert list_formats() == ['openai', 'preference', 'alpaca', 'response']


def test_dialogue_column_beats_an_incidental_instruction_column():
    """The tie ``priority`` exists to break: a dataset with both is a dialogue dataset."""
    from swift.dev.dataset.format_converter import OpenAIConverter, get_converter
    assert isinstance(get_converter(['conversations', 'instruction', 'input']), OpenAIConverter)


def test_alpaca_wins_over_the_response_fallback():
    from swift.dev.dataset.format_converter import AlpacaConverter, get_converter
    assert isinstance(get_converter(['instruction', 'input', 'output']), AlpacaConverter)


def test_unrecognised_columns_fall_back_to_response():
    """No detector claims these, so the fallback pass routes to ResponseConverter."""
    from swift.dev.dataset.format_converter import ResponseConverter, get_converter
    assert isinstance(get_converter(['some_odd_column']), ResponseConverter)


def test_explicit_format_name_pins_a_converter_whose_detect_would_say_no():
    """A pin overrides detection: format_name forces the converter even when its detect would say no."""
    from swift.dev.dataset.format_converter import PreferenceConverter, get_converter
    assert isinstance(get_converter(['messages'], format_name='preference'), PreferenceConverter)


def test_unknown_format_name_raises_with_the_available_set():
    from swift.dev.dataset.format_converter import get_converter
    with pytest.raises(ValueError, match='not registered'):
        get_converter(['messages'], format_name='no_such_format')


def test_caller_aliases_are_applied_before_detection():
    """A dataset named so unusually no format recognises it, renamed by the caller into one that is."""
    from swift.dev.dataset.format_converter import AlpacaConverter, get_converter
    converter = get_converter(['instr', 'inp'], aliases={'instr': 'instruction', 'inp': 'input'})
    assert isinstance(converter, AlpacaConverter)


# ---- alias resolution: the two contest rules -------------------------------------------------


def test_a_standard_name_present_beats_its_own_alias():
    """``response`` and ``output`` both present: ``response`` is the one meant, ``output`` is left alone."""
    from swift.dev.dataset.format_converter import ResponseConverter
    assert ResponseConverter().resolve_aliases({'response', 'output'}) == {}


def test_when_only_aliases_compete_the_first_declared_wins():
    """``answer`` and ``output`` both map to ``response``; ``answer`` is declared first, so it wins."""
    from swift.dev.dataset.format_converter import ResponseConverter
    assert ResponseConverter().resolve_aliases({'answer', 'output'}) == {'answer': 'response'}


def test_resolution_does_not_depend_on_column_order():
    from swift.dev.dataset.format_converter import ResponseConverter
    converter = ResponseConverter()
    assert converter.resolve_aliases(['output', 'answer']) == converter.resolve_aliases(['answer', 'output'])


# ---- ResponseConverter -----------------------------------------------------------------------


def test_response_plain_query_and_response():
    rows = convert_rows([{'query': 'q', 'response': 'a'}])
    assert rows == [{'messages': [{'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': 'a'}]}]


def test_response_aliases_rename_prompt_and_answer():
    rows = convert_rows([{'prompt': 'q', 'answer': 'a'}])
    assert rows == [{'messages': [{'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': 'a'}]}]


def test_response_prepends_system_and_flattens_history():
    rows = convert_rows([{'system': 's', 'query': 'q', 'response': 'a', 'history': [['h1', 'h2']]}])
    assert rows == [{
        'messages': [
            {
                'role': 'system',
                'content': 's'
            },
            {
                'role': 'user',
                'content': 'h1'
            },
            {
                'role': 'assistant',
                'content': 'h2'
            },
            {
                'role': 'user',
                'content': 'q'
            },
            {
                'role': 'assistant',
                'content': 'a'
            },
        ]
    }]


def test_response_parses_a_history_that_arrived_as_a_string_literal():
    rows = convert_rows([{'query': 'q', 'response': 'a', 'history': "[['h1', 'h2']]"}])
    messages = rows[0]['messages']
    assert messages[0] == {'role': 'user', 'content': 'h1'}
    assert messages[-1] == {'role': 'assistant', 'content': 'a'}


def test_response_collapses_a_multi_answer_list_to_the_first():
    rows = convert_rows([{'query': 'q', 'response': ['a1', 'a2']}])
    assert rows[0]['messages'][-1] == {'role': 'assistant', 'content': 'a1'}


@pytest.mark.parametrize('role_key', ['speaker', 'role', 'from'])
def test_preference_detects_dialogues_with_configured_role_key(role_key):
    from swift.dev.dataset.format_converter import get_converter

    options = {'role_key': role_key} if role_key == 'speaker' else {}
    converter = get_converter(['chosen', 'rejected'], content_key='text', **options)

    def dialogue(answer):
        return [{role_key: 'human', 'text': 'q'}, {role_key: 'gpt', 'text': answer}]

    row = converter.convert({'chosen': dialogue('yes'), 'rejected': dialogue('no')})
    for key, answer in [('messages', 'yes'), ('rejected_messages', 'no')]:
        assert row[key] == [{'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': answer}]


def test_response_keeps_rejected_response_flat():
    """The template owns expanding ``rejected_response``; the converter must not do it early."""
    rows = convert_rows([{'query': 'q', 'response': 'a', 'rejected_response': 'bad'}])
    assert rows[0]['rejected_response'] == 'bad'
    assert 'rejected_messages' not in rows[0]


@pytest.mark.parametrize('key', ['response', 'answer'])
def test_preference_preserves_response_without_chosen(key):
    row = convert_rows([{'query': 'q', key: 'good', 'rejected': 'bad'}])[0]
    assert row['messages'][-1] == {'role': 'assistant', 'content': 'good'}
    assert row['rejected_response'] == 'bad'


def test_preference_explicit_chosen_takes_priority():
    row = convert_rows([{'query': 'q', 'response': 'other', 'chosen': 'good', 'rejected': 'bad'}])[0]
    assert row['messages'][-1] == {'role': 'assistant', 'content': 'good'}


# ---- AlpacaConverter -------------------------------------------------------------------------


def test_alpaca_joins_instruction_and_input_into_one_user_turn():
    rows = convert_rows([{'instruction': 'i', 'input': 'x', 'output': 'o'}])
    assert rows == [{'messages': [{'role': 'user', 'content': 'i\nx'}, {'role': 'assistant', 'content': 'o'}]}]


def test_alpaca_tolerates_an_empty_input():
    rows = convert_rows([{'instruction': 'i', 'input': '', 'output': 'o'}])
    assert rows == [{'messages': [{'role': 'user', 'content': 'i'}, {'role': 'assistant', 'content': 'o'}]}]


def test_instruction_without_input_is_a_response_dataset():
    """No ``input`` column means Alpaca's detect says no; the response alias ``instruction``->query takes over."""
    rows = convert_rows([{'instruction': 'i', 'output': 'o'}])
    assert rows == [{'messages': [{'role': 'user', 'content': 'i'}, {'role': 'assistant', 'content': 'o'}]}]


# ---- OpenAIConverter: the swift dialect ------------------------------------------------------


def test_openai_plain_messages_pass_through():
    raw = [{'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': 'a'}]
    rows = convert_rows([{'messages': raw}])
    assert rows == [{'messages': raw}]


def test_openai_conversations_alias_with_from_value_keys():
    raw = [{'from': 'human', 'value': 'q'}, {'from': 'gpt', 'value': 'a'}]
    rows = convert_rows([{'conversations': raw}])
    assert rows == [{'messages': [{'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': 'a'}]}]


def test_openai_turn_pairs_expand_one_message_per_party():
    rows = convert_rows([{'messages': [{'user': 'q', 'assistant': 'a'}]}])
    assert rows == [{'messages': [{'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': 'a'}]}]


# ---- OpenAIConverter: the openai (tool_calls) dialect ----------------------------------------


def test_openai_tool_calls_expand_into_a_tool_call_message():
    raw = [{
        'role': 'user',
        'content': 'weather?'
    }, {
        'role': 'assistant',
        'content': None,
        'tool_calls': [{
            'function': {
                'name': 'get_weather',
                'arguments': '{"city": "SF"}'
            }
        }]
    }, {
        'role': 'tool',
        'content': 'sunny'
    }]
    rows = convert_rows([{'messages': raw}])
    assert rows == [{
        'messages': [
            {
                'role': 'user',
                'content': 'weather?'
            },
            # arguments arrives as a JSON string and is parsed to a dict.
            {
                'role': 'tool_call',
                'content': {
                    'name': 'get_weather',
                    'arguments': {
                        'city': 'SF'
                    }
                }
            },
            {
                'role': 'tool_response',
                'content': 'sunny'
            },
        ]
    }]


def test_openai_parallel_tool_responses_align_by_tool_call_id():
    """Out-of-order OpenAI tool responses align to call order while retaining their IDs."""
    from swift.dev.dataset.format_converter import OpenAIConverter

    raw = [
        {
            'role': 'user',
            'content': 'weather in NYC and Tokyo?'
        },
        {
            'role':
            'assistant',
            'content':
            None,
            'tool_calls': [
                {
                    'id': 'call_nyc',
                    'type': 'function',
                    'function': {
                        'name': 'get_weather',
                        'arguments': '{"city": "NYC"}'
                    }
                },
                {
                    'id': 'call_tyo',
                    'type': 'function',
                    'function': {
                        'name': 'get_weather',
                        'arguments': '{"city": "Tokyo"}'
                    }
                },
            ],
        },
        {
            'role': 'tool',
            'tool_call_id': 'call_tyo',
            'content': 'Tokyo: 20C'
        },
        {
            'role': 'tool',
            'tool_call_id': 'call_nyc',
            'content': 'NYC: 10C'
        },
    ]
    converted = OpenAIConverter().convert({'messages': raw})
    assert [m['content'] for m in converted['messages'] if m['role'] == 'tool_response'] == ['NYC: 10C', 'Tokyo: 20C']

    # ShareGPT role/content aliases align the same way.
    aliased = [
        {
            'from': 'human',
            'value': 'q'
        },
        {
            'from':
            'gpt',
            'value':
            None,
            'tool_calls': [
                {
                    'id': 'c1',
                    'function': {
                        'name': 'f',
                        'arguments': '{"x": 1}'
                    }
                },
                {
                    'id': 'c2',
                    'function': {
                        'name': 'f',
                        'arguments': '{"x": 2}'
                    }
                },
            ],
        },
        {
            'from': 'observation',
            'tool_call_id': 'c2',
            'value': 'r2'
        },
        {
            'from': 'observation',
            'tool_call_id': 'c1',
            'value': 'r1'
        },
    ]
    converted_aliased = OpenAIConverter().convert({'conversations': aliased})
    assert [m['content'] for m in converted_aliased['messages'] if m['role'] == 'tool_response'] == ['r1', 'r2']

    # Incomplete or ID-less batches stay in arrival order.
    incomplete = [
        {
            'role': 'user',
            'content': 'q'
        },
        {
            'role':
            'assistant',
            'content':
            None,
            'tool_calls': [
                {
                    'id': 'c1',
                    'function': {
                        'name': 'f',
                        'arguments': '{}'
                    }
                },
                {
                    'id': 'c2',
                    'function': {
                        'name': 'f',
                        'arguments': '{}'
                    }
                },
            ],
        },
        {
            'role': 'tool',
            'tool_call_id': 'c2',
            'content': 'only-c2'
        },
    ]
    converted_incomplete = OpenAIConverter().convert({'messages': incomplete})
    assert [m['content'] for m in converted_incomplete['messages'] if m['role'] == 'tool_response'] == ['only-c2']


# ---- OpenAIConverter: the anthropic dialect (auto-detected) ----------------------------------


def test_anthropic_content_blocks_expand_and_lift_images():
    raw = [{
        'role':
        'user',
        'content': [
            {
                'type': 'text',
                'text': 'what is this'
            },
            {
                'type': 'image',
                'source': {
                    'type': 'base64',
                    'media_type': 'image/png',
                    'data': 'AAA'
                }
            },
        ]
    }, {
        'role': 'assistant',
        'content': [{
            'type': 'tool_use',
            'name': 'search',
            'input': {
                'q': 1
            }
        }]
    }, {
        'role': 'user',
        'content': [{
            'type': 'tool_result',
            'content': 'result'
        }]
    }]
    rows = convert_rows([{'messages': raw}])
    assert rows == [{
        'messages': [
            {
                'role': 'user',
                'content': 'what is this<image>'
            },
            {
                'role': 'tool_call',
                'content': {
                    'name': 'search',
                    'arguments': {
                        'q': 1
                    }
                }
            },
            {
                'role': 'tool_response',
                'content': 'result'
            },
        ],
        # The image block is lifted out of the dialogue into the standard top-level images column,
        # as a base64 data URI, then cast to the {bytes, path} layout the encoder expects.
        'images': [{
            'bytes': None,
            'path': 'data:image/png;base64,AAA'
        }],
    }]


def test_anthropic_url_image_block_yields_a_plain_url():
    raw = [{
        'role':
        'user',
        'content': [
            {
                'type': 'text',
                'text': 'look'
            },
            {
                'type': 'image',
                'source': {
                    'type': 'url',
                    'url': 'http://x/y.png'
                }
            },
        ]
    }]
    rows = convert_rows([{'messages': raw}])
    assert rows[0]['images'] == [{'bytes': None, 'path': 'http://x/y.png'}]
    assert rows[0]['messages'][0]['content'] == 'look<image>'


def test_anthropic_parallel_tool_results_align_by_tool_use_id_with_images():
    """Out-of-order Anthropic tool_result blocks align to tool_use order together with lifted images."""
    from swift.dev.dataset.format_converter import OpenAIConverter

    raw = [
        {
            'role': 'user',
            'content': 'compare charts'
        },
        {
            'role':
            'assistant',
            'content': [
                {
                    'type': 'tool_use',
                    'id': 'tu_1',
                    'name': 'render',
                    'input': {
                        'id': 1
                    }
                },
                {
                    'type': 'tool_use',
                    'id': 'tu_2',
                    'name': 'render',
                    'input': {
                        'id': 2
                    }
                },
            ],
        },
        {
            'role':
            'user',
            'content': [
                {
                    'type':
                    'tool_result',
                    'tool_use_id':
                    'tu_2',
                    'content': [
                        {
                            'type': 'text',
                            'text': 'chart-2:'
                        },
                        {
                            'type': 'image',
                            'source': {
                                'type': 'url',
                                'url': 'http://x/2.png'
                            }
                        },
                    ],
                },
                {
                    'type':
                    'tool_result',
                    'tool_use_id':
                    'tu_1',
                    'content': [
                        {
                            'type': 'text',
                            'text': 'chart-1:'
                        },
                        {
                            'type': 'image',
                            'source': {
                                'type': 'url',
                                'url': 'http://x/1.png'
                            }
                        },
                    ],
                },
                {
                    'type': 'text',
                    'text': 'summarize both'
                },
            ],
        },
    ]
    converted = OpenAIConverter().convert({'messages': raw})
    responses = [m['content'] for m in converted['messages'] if m['role'] == 'tool_response']
    assert responses == ['chart-1:<image>', 'chart-2:<image>']
    assert converted['images'] == ['http://x/1.png', 'http://x/2.png']
    assert converted['messages'][-1] == {'role': 'user', 'content': 'summarize both'}

    # ID-less or incomplete Anthropic result batches remain in arrival order.
    id_less = [
        {
            'role':
            'assistant',
            'content': [
                {
                    'type': 'tool_use',
                    'name': 'f',
                    'input': {
                        'k': 1
                    }
                },
                {
                    'type': 'tool_use',
                    'name': 'f',
                    'input': {
                        'k': 2
                    }
                },
            ],
        },
        {
            'role': 'user',
            'content': [
                {
                    'type': 'tool_result',
                    'content': 'second'
                },
                {
                    'type': 'tool_result',
                    'content': 'first'
                },
            ],
        },
    ]
    converted_id_less = OpenAIConverter().convert({'messages': id_less})
    assert [m['content'] for m in converted_id_less['messages'] if m['role'] == 'tool_response'] == ['second', 'first']


def _preprocess_tool_messages(messages):
    from datasets import Features
    from datasets.features import Json
    from datasets.features import List as ListFeature

    from swift.dev.dataset import Preprocessor

    dataset = HfDataset.from_list([{'messages': messages}], features=Features({'messages': ListFeature(Json())}))
    processed = Preprocessor(strict=True)(dataset, load_from_cache_file=False)
    assert len(processed) == 1
    return processed[0]


@pytest.mark.parametrize('provider', ['chat', 'responses', 'anthropic'])
def test_parallel_tool_results_reach_template_renderers(provider):
    from swift.dev.template.agent.gemma4 import Gemma4AgentTemplate
    from swift.dev.template.agent.kimi_k3 import KimiK3AgentTemplate
    from swift.dev.template.agent.tml import Inkling2LoopAgentTemplate
    from swift.dev.template.families.tml import Inkling2LoopTemplate
    from swift.dev.template.inputs import StdTemplateInputs

    lookup = dict(name='lookup', arguments='{"key":"x"}')
    run = dict(name='run', input='print(2)')
    loss = dict(loss=False, loss_scale=0.25)
    if provider == 'chat':
        calls = [dict(type='function', id='a', function=lookup), dict(type='custom', id='b', custom=run)]
        raw = [
            dict(role='assistant', tool_calls=calls, **loss),
            dict(role='tool', tool_call_id='b', content='2'),
            dict(role='tool', tool_call_id='a', content=[dict(type='text', text='found')]),
        ]
    elif provider == 'responses':
        metadata = dict(namespace='records', caller={'type': 'direct'})
        raw = [
            dict(type='function_call', id='fc1', call_id='a', **lookup, **metadata, **loss),
            dict(type='custom_tool_call', id='ct1', call_id='b', **run, **loss),
            dict(type='custom_tool_call_output', id='out2', call_id='b', output='2'),
            dict(type='function_call_output', id='out1', call_id='a', output=[dict(type='input_text', text='found')]),
        ]
    else:
        calls = [
            dict(type='tool_use', id='a', name='lookup', input={'key': 'x'}),
            dict(type='tool_use', id='b', name='run', input={'input': 'print(2)'}),
        ]
        results = [
            dict(type='tool_result', tool_use_id='b', content='2'),
            dict(type='tool_result', tool_use_id='a', content='found'),
        ]
        raw = [dict(role='assistant', content=calls, **loss), dict(role='user', content=results)]

    row = _preprocess_tool_messages([dict(role='user', content='look up x and run code'), *raw])
    messages = row['messages']
    _, first, second, *results = messages
    assert [m['tool_call_id'] for m in (first, second)] == ['a', 'b']
    assert all(m['loss'] is False and m['loss_scale'] == 0.25 for m in (first, second))
    assert first['content'] == {'name': 'lookup', 'arguments': {'key': 'x'}}
    assert second['content'] == {'name': 'run', 'arguments': {'input': 'print(2)'}}
    if provider == 'responses':
        assert first['namespace'] == 'records'
        assert first['caller'] == {'type': 'direct'}
    assert [(m['tool_call_id'], m['content']) for m in results] == [('a', 'found'), ('b', '2')]
    assert all(m['role'] == 'tool_response' and not m.get('name') for m in results)

    template_messages = StdTemplateInputs.from_dict(row).messages
    tml = object.__new__(Inkling2LoopTemplate)
    for frames in (template_messages, tml._normalize(messages)):
        assert [(m['tool_call_id'], m['name'], m['content']) for m in frames
                if m['role'] == 'tool'] == [('a', 'lookup', 'found'), ('b', 'run', '2')]
    calls, results = template_messages[1:3], template_messages[3:]
    gemma = Gemma4AgentTemplate()
    assert 'call:run{input:<|"|>print(2)<|"|>}' in gemma._format_tool_calls(calls)
    assert '"name":"run","args":{"input":"print(2)"}' in Inkling2LoopAgentTemplate()._format_tool_calls(calls)
    rendered = gemma._get_tool_responses(results)
    assert 'response:lookup{value:<|"|>found<|"|>}' in rendered
    assert 'response:run{value:<|"|>2<|"|>}' in rendered
    kimi = KimiK3AgentTemplate()
    _, parts = kimi._format_tool_responses(kimi._format_tool_calls(calls), results)
    assert 'tool="lookup" index="1"<|sep|>found' in parts[1]
    assert 'tool="run" index="2"<|sep|>2' in parts[2]


def test_preprocessor_preserves_explicit_tool_response_name():
    from swift.dev.template.inputs import StdTemplateInputs

    call = dict(type='function', id='c1', function=dict(name='search', arguments='{}'))
    raw = [
        dict(role='assistant', tool_calls=[call]),
        dict(role='tool', tool_call_id='c1', name='document_search', content='Found one.'),
    ]
    row = _preprocess_tool_messages(raw)
    assert row['messages'][1]['name'] == 'document_search'
    assert StdTemplateInputs.from_dict(row).messages[1]['name'] == 'document_search'


def test_standalone_responses_output_does_not_use_item_id_as_call_id():
    from swift.dev.template.utils import normalize_messages

    raw = [dict(type='function_call_output', id='out1', name='lookup', output='found', status='completed')]
    expected = [dict(role='tool_response', content='found', name='lookup', status='completed')]
    assert _preprocess_tool_messages(raw)['messages'] == expected
    assert normalize_messages(raw) == expected


def test_responses_parallel_outputs_align_before_lifting_images():
    from swift.dev.dataset.format_converter import OpenAIConverter

    def output(key):
        parts = [
            dict(type='input_text', text=key),
            dict(type='input_image', image_url=f'https://example.org/{key}.png'),
        ]
        return dict(type='function_call_output', id=f'out_{key}', call_id=key, output=parts)

    raw = [
        dict(type='function_call', id='fc_a', call_id='a', name='plot', arguments='{}'),
        dict(type='function_call', id='fc_b', call_id='b', name='draw', arguments='{}'),
        output('b'),
        output('a'),
        dict(type='message', role='assistant', content=[dict(type='output_text', text='done')]),
    ]
    row = OpenAIConverter().convert({'messages': raw})
    _, _, a, b, assistant = row['messages']
    assert [(m['tool_call_id'], m['content']) for m in (a, b)] == [('a', 'a<image>'), ('b', 'b<image>')]
    assert row['images'] == ['https://example.org/a.png', 'https://example.org/b.png']
    assert assistant == {'role': 'assistant', 'content': 'done'}

    from swift.dev.template.inputs import StdTemplateInputs
    user = dict(
        role='user', content=[dict(type='input_text', text='plot'),
                              dict(type='input_image', image_url='u.png')])
    raw = [user, *raw]
    for data in ({'messages': raw}, OpenAIConverter().convert({'messages': raw})):
        template = StdTemplateInputs.from_dict(data)
        assert template.images == ['u.png', 'https://example.org/a.png', 'https://example.org/b.png']
        assert template.messages[0]['content'] == 'plot<image>'
        assert template.messages[-1]['content'] == 'done'


@pytest.mark.parametrize('key, value', [
    ('is_error', False),
    ('is_error', True),
    ('status', 'failed'),
    ('status', 'running'),
    ('status', 'completed'),
])
def test_anthropic_tool_result_metadata_survives_preprocessing(key, value):
    call = dict(type='tool_use', id='a', name='search', input={}, toolset_name='web', caller={'type': 'direct'})
    result = dict(type='tool_result', tool_use_id='a', toolset_name='web', content='result', **{key: value})
    raw = [dict(role='assistant', content=[call]), dict(role='user', content=[result])]
    call, result = _preprocess_tool_messages(raw)['messages']
    assert call['tool_call_id'] == result['tool_call_id'] == 'a'
    assert call['toolset_name'] == result['toolset_name'] == 'web'
    assert call['caller'] == {'type': 'direct'}
    assert result[key] == value


@pytest.mark.parametrize(
    'block', [
        dict(type='search_result', title='Forecast', source='example.org', content=[dict(type='text', text='Sunny')]),
        dict(type='image', source=dict(type='file', file_id='file-123')),
    ],
    ids=['search-result', 'file-image'])
def test_anthropic_structured_tool_result_stays_json(block):
    call = dict(type='tool_use', id='a', name='search', input={})
    result = dict(type='tool_result', tool_use_id='a', content=[block])
    row = _preprocess_tool_messages([dict(role='assistant', content=[call]), dict(role='user', content=[result])])
    assert json.loads(row['messages'][1]['content']) == block
    assert not row.get('images')


def test_anthropic_thinking_before_a_tool_call_is_kept_once():
    thinking = dict(type='thinking', thinking='look up x', signature='private')
    call = dict(type='tool_use', id='a', name='lookup', input={})
    turn, tool = _preprocess_tool_messages([dict(role='assistant', content=[thinking, call])])['messages']
    assert turn == dict(role='assistant', content='', reasoning_content='look up x')
    assert tool == dict(role='tool_call', tool_call_id='a', content=dict(name='lookup', arguments={}))


def test_anthropic_structured_result_blocks_are_separated():
    blocks = [
        dict(type='document', source=dict(type='text', media_type='text/plain', data='hello')),
        dict(type='tool_reference', tool_name='lookup'),
    ]
    result = dict(type='tool_result', tool_use_id='a', content=blocks)
    message, = _preprocess_tool_messages([dict(role='user', content=[result])])['messages']
    assert [json.loads(line) for line in message['content'].splitlines()] == blocks


def test_responses_binary_file_is_not_rendered_as_text():
    from swift.dev.dataset.format_converter import OpenAIConverter

    output = [dict(type='input_file', filename='example.pdf', file_data='data:application/pdf;base64,JVBERi0=')]
    with pytest.raises(ValueError, match='input_file'):
        OpenAIConverter().convert({'messages': [dict(type='function_call_output', call_id='a', output=output)]})


def test_mixed_content_rows_survive_a_pooled_map():
    """Spawn pool workers rebuild an unpatched ArrowWriter, so the schema pin must travel as pickled
    input features; otherwise tool_call rows are silently dropped under strict=False."""
    from datasets import Dataset as HfDataset

    from swift.dev.dataset import Preprocessor

    raw = [{
        'role': 'user',
        'content': 'weather?'
    }, {
        'role': 'assistant',
        'content': None,
        'tool_calls': [{
            'function': {
                'name': 'get_weather',
                'arguments': '{"city": "SF"}'
            }
        }]
    }, {
        'role': 'tool',
        'content': 'sunny'
    }]
    ds = HfDataset.from_list([{'messages': raw}, {'messages': raw}])
    rows = list(Preprocessor()(ds, num_proc=2, load_from_cache_file=False))
    assert len(rows) == 2, f'rows were silently dropped by the pool writer: {rows}'
    for row in rows:
        assert row['messages'][1]['content'] == {'name': 'get_weather', 'arguments': {'city': 'SF'}}


# ---- the messages -> input_ids link, end to end through a real template ----------------------


@needs_model
@pytest.mark.parametrize(
    'raw', [
        [{
            'query': 'hello there',
            'response': 'hi'
        }],
        [{
            'instruction': 'say hi',
            'input': 'please',
            'output': 'hi'
        }],
        [{
            'messages': [{
                'role': 'user',
                'content': 'hello'
            }, {
                'role': 'assistant',
                'content': 'hi'
            }]
        }],
        [{
            'conversations': [{
                'from': 'human',
                'value': 'hello'
            }, {
                'from': 'gpt',
                'value': 'hi'
            }]
        }],
    ],
    ids=['response', 'alpaca', 'openai-swift', 'from-value'])
def test_converted_rows_encode_to_input_ids(processor, raw):
    """The whole chain: raw format -> standard messages -> tokens. If this runs, the format is usable."""
    from swift.dev.dataset import EncodePreprocessor, Preprocessor
    standard = Preprocessor()(HfDataset.from_list(raw), load_from_cache_file=False)
    encoded = EncodePreprocessor(build_template(processor))(standard, load_from_cache_file=False)
    assert len(encoded) == 1
    row = encoded[0]
    assert row['input_ids'] and all(isinstance(token, int) for token in row['input_ids'])
    assert row['labels'] and len(row['labels']) == len(row['input_ids'])


def test_detection_priorities_are_the_pinned_numbers():
    """Pin the numeric priority values, not just their order, so any renumbering is caught."""
    from swift.dev.dataset.format_converter import FORMAT_MAPPING
    assert {
        name: cls.priority
        for name, cls in FORMAT_MAPPING.items()
    } == {
        'openai': 10,
        'preference': 15,
        'alpaca': 20,
        'response': 1000
    }


def test_role_aliases_normalize_through_a_real_convert():
    rows = convert_rows([{
        'conversations': [
            {
                'from': 'system',
                'value': 'be helpful'
            },
            {
                'from': 'human',
                'value': 'hello'
            },
            {
                'from': 'gpt',
                'value': 'hi'
            },
            {
                'from': 'bot',
                'value': 'hi again'
            },
        ]
    }])
    assert [m['role'] for m in rows[0]['messages']] == ['system', 'user', 'assistant', 'assistant']
