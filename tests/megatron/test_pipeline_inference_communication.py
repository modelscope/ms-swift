# Copyright (c) ModelScope Contributors. All rights reserved.
import importlib
import pytest
import torch
from types import SimpleNamespace
from unittest.mock import Mock

pytest.importorskip('megatron.core')


@pytest.fixture
def pipeline(monkeypatch):
    module = importlib.import_module('swift.megatron.utils.utils')
    monkeypatch.setattr(module.torch.cuda, 'current_device', lambda: 'cpu')
    monkeypatch.setattr(module.torch.cuda, 'synchronize', Mock())
    monkeypatch.setattr(module.mpu, 'get_pipeline_model_parallel_next_rank', lambda: 4)
    monkeypatch.setattr(module.mpu, 'get_pipeline_model_parallel_prev_rank', lambda: 0)
    group = object()
    monkeypatch.setattr(module.mpu, 'get_pipeline_model_parallel_group', lambda: group)
    return module, group


@pytest.mark.parametrize('first_stage', [True, False])
def test_npu_pipeline_shapes_and_activations_use_pp_group(pipeline, monkeypatch, first_stage):
    module, group = pipeline
    monkeypatch.setattr(module, 'is_torch_npu_available', lambda: True)
    monkeypatch.setattr(module.mpu, 'is_pipeline_first_stage', lambda: first_stage)
    monkeypatch.setattr(module.mpu, 'is_pipeline_last_stage', lambda: not first_stage)
    operations = []
    works = []

    def make_operation(op, tensor, peer, group=None):
        return SimpleNamespace(op=op, tensor=tensor, peer=peer, group=group)

    def communicate(ops):
        operations.extend(ops)
        for op in ops:
            if op.op is module.dist.irecv:
                if op.tensor.dtype == torch.int64:
                    op.tensor.copy_(torch.tensor([4, 1, 2]))
                else:
                    op.tensor.copy_(torch.arange(8).reshape(4, 1, 2))
        work = Mock()
        works.append(work)
        return [work]

    monkeypatch.setattr(module.dist, 'P2POp', make_operation)
    monkeypatch.setattr(module.dist, 'batch_isend_irecv', communicate)
    output = torch.arange(8, dtype=torch.float32).reshape(4, 1, 2)
    model = Mock()
    model.config.params_dtype = output.dtype
    model.return_value = output
    actual = module.forward_step_helper(model, {})
    assert len(operations) == 2
    assert all(op.group is group for op in operations)
    assert [list(op.tensor.shape) for op in operations] == [[3], [4, 1, 2]]
    assert all(op.peer == (4 if first_stage else 0) for op in operations)
    assert all(work.wait.call_count == 1 for work in works)
    if first_stage:
        assert actual is None
    else:
        torch.testing.assert_close(model.set_input_tensor.call_args.args[0], output)
        assert actual is output


@pytest.mark.parametrize('first_stage', [True, False])
def test_gpu_pipeline_keeps_mcore_communication_helpers(pipeline, monkeypatch, first_stage):
    module, _ = pipeline
    monkeypatch.setattr(module, 'is_torch_npu_available', lambda: False)
    monkeypatch.setattr(module.mpu, 'is_pipeline_first_stage', lambda: first_stage)
    monkeypatch.setattr(module.mpu, 'is_pipeline_last_stage', lambda: not first_stage)
    send = Mock()

    def receive(tensor):
        if tensor.dtype == torch.int64:
            tensor.copy_(torch.tensor([4, 1, 2]))
        else:
            tensor.fill_(2)

    recv = Mock(side_effect=receive)
    monkeypatch.setattr(module, 'send_to_next_pipeline_rank', send)
    monkeypatch.setattr(module, 'recv_from_prev_pipeline_rank_', recv)
    output = torch.ones((4, 1, 2))
    model = Mock()
    model.config.params_dtype = output.dtype
    model.return_value = output
    result = module.forward_step_helper(model, {})
    assert send.call_count == (2 if first_stage else 0)
    assert recv.call_count == (0 if first_stage else 2)
    if first_stage:
        assert result is None
    else:
        assert result is output
        torch.testing.assert_close(model.set_input_tensor.call_args.args[0], torch.full_like(output, 2))
