import copy
import unittest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from types import SimpleNamespace
from unittest.mock import patch

from swift.template import StdTemplateInputs, get_template
from swift.template.templates.gemma import Gemma3Template, Gemma3TextTemplateMeta, Gemma3VisionTemplate

WEATHER_TOOL = {
    'type': 'function',
    'function': {
        'name': 'get_weather',
        'description': 'Get weather of a city',
        'parameters': {
            'type': 'object',
            'properties': {
                'city': {
                    'type': 'string'
                }
            },
            'required': ['city']
        }
    }
}


def _make_gemma3_processor(is_multimodal: bool = False):
    vocab = {char: i for i, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token='<bos>',
        eos_token='<eos>',
        pad_token='<pad>',
        additional_special_tokens=['<start_of_turn>', '<end_of_turn>', '<start_of_image>', '<start_of_audio>'])
    return SimpleNamespace(
        tokenizer=tokenizer,
        image_token_id=None,
        audio_token_id=None,
        model_info=SimpleNamespace(config=SimpleNamespace(), task_type='causal_lm', max_model_len=8192),
        model_meta=SimpleNamespace(is_multimodal=is_multimodal))


class TestGemma3VisionTemplate(unittest.TestCase):

    def test_text_only_encode_has_token_type_ids(self):
        template = object.__new__(Gemma3VisionTemplate)
        encoded = {'input_ids': [2, 10, 20], 'labels': [-100, 10, 20]}
        inputs = SimpleNamespace(images=[])

        with patch.dict('sys.modules', {'transformers.models.gemma3.processing_gemma3': None}):
            with patch.object(Gemma3Template, '_encode', return_value=encoded):
                result = template._encode(inputs)

        self.assertEqual(result['token_type_ids'], [0, 0, 0])


class TestGemma3TemplateSystemAndTools(unittest.TestCase):

    def _encode_text(self, template, payload):
        encoded = template.encode(payload)
        text = template.tokenizer.decode(encoded['input_ids'], skip_special_tokens=False)
        return encoded, text

    def test_gemma3_text_tools_without_system_folds_into_first_user_turn(self):
        processor = _make_gemma3_processor()
        template = get_template(processor, template_type='gemma3_text', agent_template='hermes')
        template.set_mode('train')

        encoded, text = self._encode_text(
            template, {
                'messages': [
                    {
                        'role': 'user',
                        'content': 'What is the weather in Tokyo?'
                    },
                    {
                        'role': 'assistant',
                        'content': 'Checking now.\n'
                    },
                ],
                'tools': [WEATHER_TOOL],
            })

        expected_system = template.agent_template._format_tools([WEATHER_TOOL], None)
        expected_prompt = (f'<bos><start_of_turn>user\n{expected_system}\n\n'
                           'What is the weather in Tokyo?<end_of_turn>\n<start_of_turn>model\n')
        expected_answer = 'Checking now.<end_of_turn>'
        self.assertNotIn('<start_of_turn>system', text)
        self.assertEqual(text, expected_prompt + expected_answer)

        prompt_ids = template.tokenizer.encode(expected_prompt, add_special_tokens=False)
        answer_ids = template.tokenizer.encode(expected_answer, add_special_tokens=False)
        self.assertEqual(encoded['input_ids'], prompt_ids + answer_ids)
        self.assertEqual(encoded['labels'], [-100] * len(prompt_ids) + answer_ids)

    def test_gemma3_text_system_and_tools_combined_before_folding(self):
        processor = _make_gemma3_processor()
        template = get_template(processor, template_type='gemma3_text', agent_template='hermes')
        template.set_mode('train')

        encoded, text = self._encode_text(
            template, {
                'messages': [
                    {
                        'role': 'system',
                        'content': 'You are a weather assistant.'
                    },
                    {
                        'role': 'user',
                        'content': 'Weather in Tokyo?'
                    },
                    {
                        'role': 'tool_call',
                        'content': {
                            'name': 'get_weather',
                            'arguments': {
                                'city': 'Tokyo'
                            }
                        }
                    },
                    {
                        'role': 'tool',
                        'content': '{"temp": 22}'
                    },
                    {
                        'role': 'assistant',
                        'content': 'It is 22C.\n'
                    },
                ],
                'tools': [WEATHER_TOOL],
            })

        expected_system = template.agent_template._format_tools([WEATHER_TOOL], 'You are a weather assistant.')
        self.assertNotIn('<start_of_turn>system', text)
        self.assertTrue(text.startswith(f'<bos><start_of_turn>user\n{expected_system}\n\nWeather in Tokyo?'))
        self.assertIn('<tool_call>', text)
        self.assertIn('<tool_response>\n{"temp": 22}\n</tool_response>', text)
        self.assertTrue(text.endswith('<start_of_turn>model\nIt is 22C.<end_of_turn>'))
        self.assertEqual(len(encoded['input_ids']), len(encoded['labels']))

    def test_gemma3_text_default_system_alone_and_with_tools(self):
        processor = _make_gemma3_processor()
        template = get_template(
            processor, template_type='gemma3_text', default_system='Default helper.', agent_template='hermes')
        template.set_mode('transformers')

        _, text_default = self._encode_text(template, {'messages': [{'role': 'user', 'content': 'Hello'}]})
        self.assertEqual(text_default,
                         '<bos><start_of_turn>user\nDefault helper.\n\nHello<end_of_turn>\n<start_of_turn>model\n')

        _, text_tools = self._encode_text(template, {
            'messages': [{
                'role': 'user',
                'content': 'Hello'
            }],
            'tools': [WEATHER_TOOL],
        })
        expected_system = template.agent_template._format_tools([WEATHER_TOOL], 'Default helper.')
        self.assertEqual(text_tools,
                         f'<bos><start_of_turn>user\n{expected_system}\n\nHello<end_of_turn>\n<start_of_turn>model\n')

        # Explicit empty system opts out of default_system without injecting leading blank lines.
        _, text_opt_out = self._encode_text(
            template, {'messages': [{
                'role': 'system',
                'content': ''
            }, {
                'role': 'user',
                'content': 'Hello'
            }]})
        self.assertEqual(text_opt_out, '<bos><start_of_turn>user\nHello<end_of_turn>\n<start_of_turn>model\n')

        meta = Gemma3TextTemplateMeta('gemma3_text_inline', template_cls=Gemma3Template, default_system='Inline.')
        self.assertTrue(meta.support_system)
        self.assertIsNone(meta.system_prefix)
        self.assertEqual(meta.default_system, 'Inline.')

    def test_gemma3_text_llama3_agent_template_empty_and_non_empty_system(self):
        processor = _make_gemma3_processor()
        template = get_template(processor, template_type='gemma3_text', agent_template='llama3')
        template.set_mode('transformers')

        _, text_no_sys = self._encode_text(template, {
            'messages': [{
                'role': 'user',
                'content': 'Hi'
            }],
            'tools': [WEATHER_TOOL],
        })
        self.assertTrue(text_no_sys.startswith('<bos><start_of_turn>user\nGiven the following functions'))

        _, text_with_sys = self._encode_text(
            template, {
                'messages': [{
                    'role': 'system',
                    'content': 'Be brief.'
                }, {
                    'role': 'user',
                    'content': 'Hi'
                }],
                'tools': [WEATHER_TOOL],
            })
        self.assertTrue(
            text_with_sys.startswith('<bos><start_of_turn>user\nBe brief.\n\nGiven the following functions'))

    def test_gemma3_vision_and_gemma3n_fold_system_and_tools_consistently(self):
        for template_type in ('gemma3_vision', 'gemma3n'):
            with self.subTest(template_type=template_type):
                processor = _make_gemma3_processor(is_multimodal=True)
                template = get_template(
                    processor, template_type=template_type, default_system='Vision helper.', agent_template='hermes')
                template.set_mode('transformers')

                _, text = self._encode_text(template, {
                    'messages': [{
                        'role': 'user',
                        'content': 'Describe.'
                    }],
                    'tools': [WEATHER_TOOL],
                })
                expected_system = template.agent_template._format_tools([WEATHER_TOOL], 'Vision helper.')
                self.assertNotIn('<start_of_turn>system', text)
                self.assertEqual(
                    text,
                    f'<bos><start_of_turn>user\n{expected_system}\n\nDescribe.<end_of_turn>\n<start_of_turn>model\n')

                # Multimodal <image> tag remains after the folded system+tools prefix.
                inputs = StdTemplateInputs.from_dict({
                    'messages': [{
                        'role': 'system',
                        'content': 'Sys'
                    }, {
                        'role': 'user',
                        'content': '<image>Describe.'
                    }],
                    'tools': [WEATHER_TOOL],
                    'images': ['dummy.png'],
                })
                template._preprocess_tools(inputs)
                template._swift_prepare_inputs(inputs)
                contexts, scales, _ = template._swift_encode(inputs)
                simplified, _ = template._simplify_context_list(contexts, scales, inputs)
                rendered = ''.join(simplified)
                expected_mm_sys = template.agent_template._format_tools([WEATHER_TOOL], 'Sys')
                self.assertNotIn('<start_of_turn>system', rendered)
                self.assertIn(f'<start_of_turn>user\n{expected_mm_sys}\n\n', rendered)
                self.assertIn('<start_of_image>Describe.', rendered)

    def test_prepend_system_to_message_content_variants(self):
        # Direct content-part handling for None, str, multimodal list[dict], and list[str].
        image_first = [{'type': 'image', 'image': 'a.png'}, {'type': 'text', 'text': 'Describe'}]
        image_first_orig = copy.deepcopy(image_first)
        msg_img = {'role': 'user', 'content': image_first}
        Gemma3Template._prepend_system_to_message(msg_img, 'SYS')
        self.assertEqual(msg_img['content'], [{'type': 'text', 'text': 'SYS\n\n'}, *image_first_orig])
        self.assertEqual(image_first, image_first_orig)

        text_first = [{'type': 'text', 'text': 'Hello'}]
        text_first_orig = copy.deepcopy(text_first)
        msg_txt = {'role': 'user', 'content': text_first}
        Gemma3Template._prepend_system_to_message(msg_txt, 'SYS')
        self.assertEqual(msg_txt['content'], [{'type': 'text', 'text': 'SYS\n\nHello'}])
        self.assertEqual(text_first, text_first_orig)

        msg_str_list = {'role': 'user', 'content': ['part1', 'part2']}
        Gemma3Template._prepend_system_to_message(msg_str_list, 'SYS')
        self.assertEqual(msg_str_list['content'], ['SYS\n\npart1', 'part2'])

        msg_none = {'role': 'user', 'content': None}
        Gemma3Template._prepend_system_to_message(msg_none, 'SYS')
        self.assertEqual(msg_none['content'], 'SYS\n\n')

    def test_gemma3_text_edge_cases_and_non_chat_mode(self):
        processor = _make_gemma3_processor()
        template = get_template(processor, template_type='gemma3_text', agent_template='hermes')
        template.set_mode('train')

        # Empty messages: _get_system returns None safely and _swift_encode raises AssertionError (not TypeError).
        empty_inputs = StdTemplateInputs(messages=[], system='SYS', tools=[WEATHER_TOOL])
        self.assertIsNone(template._get_system(empty_inputs))
        with self.assertRaises(AssertionError):
            template._swift_encode(empty_inputs)

        # Assistant-first pretrain input: system folds into the inserted user turn, not the assistant target.
        encoded_asst, text_asst = self._encode_text(
            template, {'messages': [{
                'role': 'system',
                'content': 'SYS'
            }, {
                'role': 'assistant',
                'content': 'hello\n'
            }]})
        expected_prompt = '<bos><start_of_turn>user\nSYS\n\n<end_of_turn>\n<start_of_turn>model\n'
        expected_answer = 'hello<end_of_turn>'
        self.assertEqual(text_asst, expected_prompt + expected_answer)
        prompt_ids = template.tokenizer.encode(expected_prompt, add_special_tokens=False)
        answer_ids = template.tokenizer.encode(expected_answer, add_special_tokens=False)
        self.assertEqual(encoded_asst['labels'], [-100] * len(prompt_ids) + answer_ids)

        # User content is None with system + tools.
        _, text_none = self._encode_text(
            template, {
                'messages': [{
                    'role': 'system',
                    'content': 'SYS'
                }, {
                    'role': 'user',
                    'content': None
                }],
                'tools': [WEATHER_TOOL],
            })
        expected_sys = template.agent_template._format_tools([WEATHER_TOOL], 'SYS')
        self.assertEqual(text_none,
                         f'<bos><start_of_turn>user\n{expected_sys}\n\n<end_of_turn>\n<start_of_turn>model\n')

        # use_chat_template=False keeps generate mode intact and still rejects default_system.
        with self.assertRaises(AssertionError):
            get_template(processor, template_type='gemma3_text', use_chat_template=False, default_system='SYS')

        gen_template = get_template(
            processor, template_type='gemma3_text', use_chat_template=False, agent_template='hermes')
        gen_template.set_mode('transformers')
        _, gen_text = self._encode_text(
            gen_template, {
                'messages': [{
                    'role': 'system',
                    'content': 'SYS'
                }, {
                    'role': 'user',
                    'content': 'raw prompt'
                }],
                'tools': [WEATHER_TOOL],
            })
        self.assertEqual(gen_text, 'raw prompt')
