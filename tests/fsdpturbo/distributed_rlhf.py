# Copyright (c) ModelScope Contributors. All rights reserved.
"""Run with torchrun --nproc-per-node 2 tests/fsdpturbo/distributed_rlhf.py [cpu|cuda|npu]."""
import os
import sys
import torch
import torch.distributed as dist
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM, LlamaForSequenceClassification
from trl.experimental.ppo.ppo_trainer import PolicyAndValueWrapper
from types import SimpleNamespace

from swift.fsdpturbo.bridge import shard_model


def check_ppo(device, tuner):
    torch.manual_seed(42)
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_labels=1,
        pad_token_id=0)
    policy = LlamaForCausalLM(config)
    value = LlamaForSequenceClassification(config)
    if tuner == 'lora':
        targets = ['q_proj', 'v_proj']
        policy = get_peft_model(policy, LoraConfig(r=4, target_modules=targets, task_type='CAUSAL_LM'))
        value = get_peft_model(value, LoraConfig(r=4, target_modules=targets, task_type='SEQ_CLS')).get_base_model()
    accelerator = SimpleNamespace(device=device, num_processes=dist.get_world_size())
    args = SimpleNamespace(rlhf_type='ppo', forward_prefetch=1, backward_prefetch=1)
    model = shard_model(accelerator, PolicyAndValueWrapper(policy, value).to(device), args)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)
    tokens = torch.arange(1, 13, device=device).view(2, 6) + dist.get_rank()
    for _ in range(2):
        optimizer.zero_grad()
        with torch.no_grad():
            seq = model.policy.generate(tokens, max_new_tokens=2, do_sample=False)
            hidden = model.critic_backbone(input_ids=seq, output_hidden_states=True).hidden_states
            assert torch.isfinite(model.value_model.score(hidden[-1])).all()
        output, scores = model(input_ids=seq, output_hidden_states=True, use_cache=False)
        loss = output.logits.square().mean() + scores.square().mean()
        assert torch.isfinite(loss)
        loss.backward()
        for root in (model.policy, model.critic_backbone, model.value_model.score):
            assert any(p.grad is not None for p in root.parameters() if p.requires_grad)
        optimizer.step()


if __name__ == '__main__':
    kind = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
    if kind != 'cpu':
        getattr(torch, kind).set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group({'cpu': 'gloo', 'cuda': 'nccl', 'npu': 'hccl'}[kind])
    try:
        for mode in ('full', 'lora'):
            check_ppo(torch.device(kind), mode)
    finally:
        dist.destroy_process_group()
