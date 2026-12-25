# Copyright (c) ModelScope Contributors. All rights reserved.
import importlib.util
import os
import pytest
from pathlib import Path


@pytest.mark.skipif(not os.environ.get('TWINKLE_RSI_TEST_MODEL'), reason='Requires an existing accelerator allocation')
def test_review_train_dev_adopt_resume_on_accelerators():
    source = Path(__file__).with_name('gpu_fixture.py')
    spec = importlib.util.spec_from_file_location('rsi_gpu_fixture', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.run(
        Path(os.environ['TWINKLE_RSI_TEST_ROOT']), os.environ['TWINKLE_RSI_TEST_MODEL'],
        int(os.environ.get('TWINKLE_RSI_TEST_NODES', '1')), int(os.environ.get('TWINKLE_RSI_TEST_GPUS_PER_NODE', '8')))
    assert result['status'] == 'succeeded'
    assert result['training']['optimizer_updates'] == 1
    assert result['resumed_researcher'] == result['training']['checkpoint']
