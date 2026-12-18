import pytest
import sys
import torch
import torch.distributed as dist
import types

from swift.trainers.arguments import TrainArgumentsMixin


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
