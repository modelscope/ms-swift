import pytest
import sys
import torch
import torch.distributed as dist
import types

from swift.trainers.arguments import TrainArgumentsMixin


def test_patch_liger_kernel_casts_dtensor_before_full_tensor(monkeypatch):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard, distribute_tensor

    calls = []

    def origin_fn(hidden_states, lm_head_weight, **kwargs):
        bias = kwargs.get('bias')
        calls.append(('origin', lm_head_weight.dtype, bias.dtype if bias is not None else None))
        out = hidden_states @ lm_head_weight.t()
        if bias is not None:
            out = out + bias
        return out.float().sum()

    fake_loss_mod = types.ModuleType('liger_kernel.transformers.model.loss_utils')
    fake_loss_mod.LigerForCausalLMLoss = origin_fn
    monkeypatch.setitem(sys.modules, fake_loss_mod.__name__, fake_loss_mod)
    parent_mod = sys.modules.get('liger_kernel.transformers.model')
    if parent_mod is not None:
        monkeypatch.setattr(parent_mod, 'loss_utils', fake_loss_mod, raising=False)

    orig_to = DTensor.to
    orig_full_tensor = DTensor.full_tensor
    dtensor_events = []

    def spy_to(self, *args, **kwargs):
        res = orig_to(self, *args, **kwargs)
        dtensor_events.append(('to', self.dtype, res.dtype))
        return res

    def spy_full_tensor(self, *args, **kwargs):
        res = orig_full_tensor(self, *args, **kwargs)
        dtensor_events.append(('full_tensor', self.dtype, res.dtype))
        return res

    monkeypatch.setattr(DTensor, 'to', spy_to)
    monkeypatch.setattr(DTensor, 'full_tensor', spy_full_tensor)

    started_pg = False
    if not dist.is_initialized():
        dist.init_process_group('gloo', store=dist.HashStore(), rank=0, world_size=1)
        started_pg = True

    try:
        TrainArgumentsMixin._patch_liger_kernel()
        mesh = init_device_mesh('cpu', (1, ))
        torch.manual_seed(0)
        h = torch.randn(2, 4, 8, dtype=torch.bfloat16, requires_grad=True)
        w_dt = distribute_tensor(torch.randn(16, 8, dtype=torch.float32), mesh, [Shard(0)]).detach()
        w_dt.requires_grad_(True)
        b_dt = distribute_tensor(torch.randn(16, dtype=torch.float32), mesh, [Shard(0)]).detach()
        b_dt.requires_grad_(True)

        # fp32 DTensor weight & bias with bf16 hidden_states: cast must precede full_tensor()
        loss = fake_loss_mod.LigerForCausalLMLoss(h, w_dt, bias=b_dt)
        loss.backward()
        assert dtensor_events == [
            ('to', torch.float32, torch.bfloat16),
            ('full_tensor', torch.bfloat16, torch.bfloat16),
            ('to', torch.float32, torch.bfloat16),
            ('full_tensor', torch.bfloat16, torch.bfloat16),
        ]
        assert calls[-1] == ('origin', torch.bfloat16, torch.bfloat16)
        assert isinstance(w_dt.grad, DTensor) and w_dt.grad.dtype == torch.float32
        assert isinstance(b_dt.grad, DTensor) and b_dt.grad.dtype == torch.float32

        # Matching dtype DTensor skips .to(), and bias=None stays None
        dtensor_events.clear()
        w_bf16 = distribute_tensor(torch.randn(16, 8, dtype=torch.bfloat16), mesh, [Shard(0)]).detach()
        fake_loss_mod.LigerForCausalLMLoss(h.detach(), w_bf16, bias=None)
        assert dtensor_events == [('full_tensor', torch.bfloat16, torch.bfloat16)]
        assert calls[-1] == ('origin', torch.bfloat16, None)

        # Non-DTensor inputs are passed through unchanged without DTensor hooks
        dtensor_events.clear()
        w_plain = torch.randn(16, 8, dtype=torch.bfloat16)
        b_plain = torch.randn(16, dtype=torch.bfloat16)
        fake_loss_mod.LigerForCausalLMLoss(h.detach(), w_plain, bias=b_plain)
        assert dtensor_events == []
        assert calls[-1] == ('origin', torch.bfloat16, torch.bfloat16)
    finally:
        if started_pg:
            dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required for Liger fused linear CE test')
def test_patch_liger_kernel_unwraps_fsdp2_dtensor_weight_and_bias():
    liger_loss_utils = pytest.importorskip('liger_kernel.transformers.model.loss_utils')
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard, distribute_tensor

    origin_fn = liger_loss_utils.LigerForCausalLMLoss
    fake_model_mod = types.ModuleType('liger_kernel.transformers.model._test_dummy_fsdp2')
    fake_model_mod.LigerForCausalLMLoss = origin_fn
    sys.modules[fake_model_mod.__name__] = fake_model_mod

    started_pg = False
    if not dist.is_initialized():
        dist.init_process_group('gloo', store=dist.HashStore(), rank=0, world_size=1)
        started_pg = True

    try:
        TrainArgumentsMixin._patch_liger_kernel()
        # Idempotency check
        patched_fn = liger_loss_utils.LigerForCausalLMLoss
        TrainArgumentsMixin._patch_liger_kernel()
        assert liger_loss_utils.LigerForCausalLMLoss is patched_fn
        # Already-imported liger model modules must also be rebound
        assert fake_model_mod.LigerForCausalLMLoss is patched_fn

        mesh = init_device_mesh('cuda', (1, ))
        torch.manual_seed(42)
        hidden_size, vocab_size = 64, 128
        h_ref = torch.randn(2, 8, hidden_size, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        w_fp32 = torch.randn(vocab_size, hidden_size, device='cuda', dtype=torch.float32)
        b_fp32 = torch.randn(vocab_size, device='cuda', dtype=torch.float32)
        labels = torch.randint(0, vocab_size, (2, 8), device='cuda')

        # Reference unsharded bf16 path
        w_ref = w_fp32.to(torch.bfloat16).detach().requires_grad_(True)
        b_ref = b_fp32.to(torch.bfloat16).detach().requires_grad_(True)
        loss_ref = liger_loss_utils.LigerForCausalLMLoss(
            hidden_states=h_ref,
            lm_head_weight=w_ref,
            labels=labels,
            hidden_size=hidden_size,
            bias=b_ref,
        )
        loss_ref.backward()

        # FSDP2 sharded fp32 DTensor weight & bias with bf16 hidden_states (keyword call style)
        h_dt = h_ref.detach().clone().requires_grad_(True)
        w_dt = distribute_tensor(w_fp32, mesh, [Shard(0)]).detach().requires_grad_(True)
        b_dt = distribute_tensor(b_fp32, mesh, [Shard(0)]).detach().requires_grad_(True)

        loss_dt = fake_model_mod.LigerForCausalLMLoss(
            hidden_states=h_dt,
            lm_head_weight=w_dt,
            labels=labels,
            hidden_size=hidden_size,
            bias=b_dt,
            cu_seq_lens_q=None,
        )
        loss_dt.backward()

        torch.testing.assert_close(loss_dt, loss_ref)
        torch.testing.assert_close(h_dt.grad, h_ref.grad)
        assert isinstance(w_dt.grad, DTensor)
        assert isinstance(b_dt.grad, DTensor)
        torch.testing.assert_close(w_dt.grad.full_tensor().to(torch.bfloat16), w_ref.grad)
        torch.testing.assert_close(b_dt.grad.full_tensor().to(torch.bfloat16), b_ref.grad)
    finally:
        liger_loss_utils.LigerForCausalLMLoss = origin_fn
        sys.modules.pop(fake_model_mod.__name__, None)
        if started_pg:
            dist.destroy_process_group()
