# Copyright (c) ModelScope Contributors. All rights reserved.
import gc
import os
import pytest

from tests.v5.deploy.conftest import MODEL, MODEL_TYPE

pytestmark = [pytest.mark.slow, pytest.mark.accel(1)]

SERVED = 'policy'


@pytest.fixture(scope='module')
def lora_adapter(tmp_path_factory):
    """A real (untrained) LoRA over the base model, saved as a PEFT adapter dir; merging is structural,
    so only the target modules matter. The CPU base copy is released before the subprocess reloads it."""
    import torch
    from peft import LoraConfig, get_peft_model

    from swift.dev.builder import load_model_processor
    from swift.dev.config import ModelConfig

    dest = str(tmp_path_factory.mktemp('lora') / 'adapter')
    model_config = ModelConfig(model=MODEL, model_type=MODEL_TYPE, torch_dtype='bfloat16')
    model, _ = load_model_processor(model_config, load_model=True, device_map='cpu')
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=['q_proj', 'v_proj'],
        bias='none',
    )
    peft_model = get_peft_model(model, lora_config)
    peft_model.save_pretrained(dest)
    # Release the CPU copy of the base before the subprocess loads its own for the merge.
    del peft_model
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    assert os.path.isfile(os.path.join(dest, 'adapter_config.json'))
    return dest


def test_merge_lora_serves_the_merged_model(live_server, lora_adapter):
    """``merge_lora=True`` merges the adapter and serves the result as the single ``policy`` model."""
    with live_server(
            backend='vllm',
            adapter_mapping={SERVED: lora_adapter},
            deploy_overrides={'merge_lora': True},
    ) as srv:
        # The merge wrote a self-contained checkpoint next to the adapter (run_merge_lora's default
        # ``{adapter}-merged``), which is what vLLM was handed rather than the base + live adapter.
        merged_dir = f'{lora_adapter}-merged'
        assert os.path.isdir(merged_dir), f'merge_lora did not produce {merged_dir}'
        assert os.path.isfile(os.path.join(merged_dir, 'config.json'))

        models = srv.get('/models').json()
        assert SERVED in [m['id'] for m in models['data']]

        body = srv.chat([{'role': 'user', 'content': 'Say hello in one short sentence.'}], max_tokens=24)
        assert body['object'] == 'chat.completion' and body['model'] == SERVED
        assert body['choices'][0]['message']['content']
        assert body['usage']['completion_tokens'] > 0


def test_merge_lora_rejects_multiple_adapters():
    """Merging bakes ONE adapter into the weights; build_server_config fails loudly on two adapters
    before loading anything."""
    from swift.dev.config import DeployConfig, ModelConfig, TemplateConfig
    from swift.dev.recipe.infer.run_deploy import build_server_config

    model_config = ModelConfig(model=MODEL, model_type=MODEL_TYPE, torch_dtype='bfloat16')
    template_config = TemplateConfig(template=MODEL_TYPE)
    deploy_config = DeployConfig(served_model_name=SERVED, merge_lora=True)
    with pytest.raises(ValueError, match='cannot serve 2 adapters'):
        build_server_config(
            model_config,
            template_config,
            adapter_mapping={
                'a': '/nonexistent/a',
                'b': '/nonexistent/b'
            },
            deploy_config=deploy_config,
        )
