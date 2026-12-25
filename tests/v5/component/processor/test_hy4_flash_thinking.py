# Copyright (c) ModelScope Contributors. All rights reserved.
"""Compare Hy4-flash SFT and generation prompts with the checkpoint's own chat template."""
import os
import pytest

from swift.dev.builder import build_template
from swift.dev.builder.model import load_model_processor
from swift.dev.config import ModelConfig, TemplateConfig
from swift.dev.model.loader import match_model_types_by_architectures
from swift.dev.template import INFER, TRAIN


@pytest.fixture(scope='module')
def processor():
    pytest.importorskip('transformers.models.hy_v4_flash')
    model = os.getenv('HY4_FLASH_MODEL_DIR', 'Tencent-Hunyuan/Hy4-flash')
    family, = match_model_types_by_architectures(['HYV4FlashForConditionalGeneration'])
    _, proc = load_model_processor(ModelConfig(model=model, model_type=family), load_model=False)
    return proc


@pytest.mark.parametrize('backend', ['swift', 'jinja'])
@pytest.mark.parametrize('enabled', [None, False, True])
@pytest.mark.parametrize('scenario', ['prompt', 'system', 'sft'])
def test_hy4_thinking_switch(processor, backend, enabled, scenario):
    messages = [{'role': 'user', 'content': '1+1=?'}]
    if scenario == 'system':
        messages.insert(0, {'role': 'system', 'content': 'Be brief.'})
    if scenario == 'sft':
        messages.append({'role': 'assistant', 'content': '2', 'reasoning_content': 'One plus one.'})
    expected = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors='pt',
        add_generation_prompt=scenario != 'sft',
        reasoning_effort='high' if enabled else 'no_think')
    template = build_template(TemplateConfig(template_backend=backend, enable_thinking=enabled), processor)
    encoded = template.encode({'messages': messages}, intent=TRAIN if scenario == 'sft' else INFER)
    assert encoded['input_ids'] == expected['input_ids'][0].tolist()
