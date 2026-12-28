# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
from types import SimpleNamespace

from swift.template import TEMPLATE_MAPPING, StdTemplateInputs

SYSTEM = {'role': 'system', 'content': 'Be brief.'}
ROUND1 = [{'role': 'user', 'content': 'Hi'}, {'role': 'assistant', 'content': 'Hello'}]
ROUND2 = [{'role': 'user', 'content': 'Bye'}, {'role': 'assistant', 'content': 'Ciao'}]


def render(messages, mode):
    meta = TEMPLATE_MAPPING['mistral_nemo']
    template = meta.template_cls(None, meta)
    # Only the prompt text is checked, so no tokenizer has to be downloaded.
    template.model_meta = SimpleNamespace(is_multimodal=False)
    template.init_env_args()
    template.set_mode(mode)
    inputs = StdTemplateInputs.from_dict({'messages': [message.copy() for message in messages]})
    template._swift_prepare_inputs(inputs)
    return ''.join(template._swift_encode(inputs)[0])


@pytest.mark.parametrize(
    'messages, prompt',
    [
        (ROUND1, '<s>[INST] Hi[/INST]'),
        (ROUND1 + ROUND2, '<s>[INST] Hi[/INST]Hello</s>[INST] Bye[/INST]'),
        # The system message is rendered in the last user turn.
        ([SYSTEM] + ROUND1, '<s>[INST] Be brief.\n\nHi[/INST]'),
        ([SYSTEM] + ROUND1 + ROUND2, '<s>[INST] Hi[/INST]Hello</s>[INST] Be brief.\n\nBye[/INST]'),
    ])
def test_system_block_requires_a_system_message(messages, prompt):
    response = messages[-1]['content']
    assert render(messages, 'train') == f'{prompt}{response}</s>'
    assert render(messages[:-1], 'transformers') == prompt
