# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
from packaging.requirements import Requirement

from swift.dev.model.loader import build_model_loader


@pytest.mark.parametrize('size', ['0.6B', '1.7B'])
@pytest.mark.parametrize('variant', ['Base', 'CustomVoice'])
def test_qwen3_tts_loader_requirements(size, variant):
    # Twinkle builds the loader from the checkpoint ID without an explicit model type.
    loader = build_model_loader(f'Qwen/Qwen3-TTS-12Hz-{size}-{variant}')
    assert loader is not None and loader.model_type == 'qwen3_tts'
    requirements = {req.name: req.specifier for req in map(Requirement, loader.requires)}
    assert 'qwen-tts' in requirements
    assert '4.57.3' in requirements['transformers']
    assert '5.0.0' not in requirements['transformers']
