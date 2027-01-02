# Copyright (c) ModelScope Contributors. All rights reserved.
"""torchrun --standalone --nproc-per-node=2 tests/fsdpturbo/distributed_sft.py [cpu|cuda|npu]"""
import os
import sys
import torch
import torch.distributed as dist
from peft import LoraConfig, PeftModel, get_peft_model
from tempfile import TemporaryDirectory
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
from transformers import LlamaConfig, LlamaForCausalLM
from types import SimpleNamespace

from swift.fsdpturbo.bridge import shard_model


def check_tuning(device, tuner):
    torch.manual_seed(7)
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        tie_word_embeddings=False,
        use_cache=False)
    model = LlamaForCausalLM(config)
    base = LlamaForCausalLM(config)
    base.load_state_dict(model.state_dict())
    if tuner == 'lora':
        model = get_peft_model(model, LoraConfig(r=4, target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM'))
    initial = {name: value.detach().clone() for name, value in model.named_parameters()}
    accelerator = SimpleNamespace(device=device, num_processes=dist.get_world_size())
    args = SimpleNamespace(forward_prefetch=1, backward_prefetch=1)
    model = shard_model(accelerator, model.to(device), args)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)
    tokens = torch.arange(12, device=device).view(2, 6) + dist.get_rank()
    for _ in range(2):
        optimizer.zero_grad()
        loss = model(input_ids=tokens, labels=tokens).loss
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()

    state = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if dist.get_rank() == 0:
        changed = {name for name, value in initial.items() if not torch.equal(value, state[name])}
        assert changed and all(torch.isfinite(tensor).all() for tensor in state.values())
        if tuner == 'lora':
            assert all('lora_' in name for name in changed)
            assert any('lora_B' in name for name in changed)
        else:
            assert 'model.layers.0.self_attn.q_proj.weight' in changed
        with TemporaryDirectory() as path:
            model.save_pretrained(path, state_dict=dict(state), safe_serialization=True)
            loaded = (
                PeftModel.from_pretrained(base, path) if tuner == 'lora' else LlamaForCausalLM.from_pretrained(path))
            for name, param in loaded.named_parameters():
                torch.testing.assert_close(param, state[name], rtol=0, atol=0)
        print(f'{tuner}: {len(changed)} updated tensors, checkpoint round-trip OK', flush=True)
    dist.barrier()


if __name__ == '__main__':
    kind = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
    if kind != 'cpu':
        getattr(torch, kind).set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group({'cpu': 'gloo', 'cuda': 'nccl', 'npu': 'hccl'}[kind])
    try:
        for mode in ('full', 'lora'):
            check_tuning(torch.device(kind), mode)
    finally:
        dist.destroy_process_group()
