# Copyright (c) ModelScope Contributors. All rights reserved.
from contextlib import contextmanager


def block_names(model):
    """Resolve names on the actual training tree, including PEFT and TRL's PPO wrapper."""
    classes = set()
    for module in model.modules():
        declared = getattr(module, '_no_split_modules', None) or ()
        classes.update([declared] if isinstance(declared, str) else declared)
    names = {}
    for name, module in model.named_modules():
        if not name or type(module).__name__ not in classes:
            continue
        # Avoid wrapping both a parent and its descendants in traversal order.
        if not any(name.startswith(parent + '.') for parent in names):
            names[name] = {}
    if not names:
        raise ValueError('FSDPTurbo requires transformer blocks declared by _no_split_modules.')
    return names


def shard_model(accelerator, model, args):
    import torch
    from fsdp_turbo.distributed.fully_shard_parallel.fully_shard_parallel import fully_shard_parallel_modules
    from fsdp_turbo.fsdp_turbo_config import FSDPPlanConfig
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import FSDPModule

    if isinstance(model, FSDPModule):
        return model
    if any(p.is_meta for p in model.parameters()):
        raise RuntimeError('FSDPTurbo requires materialized parameters on every rank.')
    # Match Accelerate's FSDP2 master-weight policy without changing the frozen PEFT base.
    precision = getattr(accelerator, 'mixed_precision', 'no')
    dtype = {'bf16': 'bf16', 'fp16': 'fp16'}.get(precision)
    if dtype:
        for parameter in model.parameters():
            if parameter.requires_grad and parameter.dtype in (torch.bfloat16, torch.float16):
                parameter.data = parameter.data.float()
    mesh = init_device_mesh(accelerator.device.type, (accelerator.num_processes, ))

    def wrap(target):
        if isinstance(target, FSDPModule):
            return target
        plan = FSDPPlanConfig(
            apply_modules=block_names(target),
            fsdp_implementation='native',
            param_dtype=dtype,
            reduce_dtype='fp32',
            num_to_forward_prefetch=args.forward_prefetch,
            num_to_backward_prefetch=args.backward_prefetch)
        return fully_shard_parallel_modules(target, mesh, plan)

    if getattr(args, 'rlhf_type', None) == 'ppo' and hasattr(model, 'critic_backbone'):
        # TRL calls these subtrees directly during rollouts, bypassing the wrapper's forward.
        from peft import PeftModel
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

        # PEFT.generate calls the underlying LM directly, bypassing the PEFT forward hooks.
        policy = model.policy
        wrap(policy.get_base_model() if isinstance(policy, PeftModel) else policy)
        backbone = wrap(model.critic_backbone)
        # Transformers 5 registers hidden-state capture under the original class. FSDP2
        # changes it in place and TRL asks the wrapped backbone for output_hidden_states.
        if getattr(backbone, '_can_record_outputs', None):
            try:
                from transformers.utils.output_capturing import _CAN_RECORD_REGISTRY
            except ImportError:
                pass
            else:
                _CAN_RECORD_REGISTRY[backbone] = backbone._can_record_outputs
        if not isinstance(model.value_model.score, FSDPModule):
            param_dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16}.get(dtype)
            mp = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=torch.float32)
            fully_shard(model.value_model.score, mesh=mesh, mp_policy=mp)
        # Each subtree must remain an independent root across rollout and training.
        return model
    return wrap(model)


@contextmanager
def turbo_prepare(module, args, prepare=shard_model, *, pipeline=None):
    """Keep Accelerate's optimizer remapping and scheduler handling around the sharding call."""
    if not hasattr(module, 'fsdp2_prepare_model'):
        raise RuntimeError('FSDPTurbo requires Accelerate with fsdp2_prepare_model support.')
    original = module.fsdp2_prepare_model
    prepared = False

    def dispatch(accelerator, model):
        nonlocal prepared
        if (pipeline is not None and model is not pipeline.model
                and getattr(model, 'policy', None) is not pipeline.model):
            return original(accelerator, model)
        if not any(p.requires_grad for p in model.parameters()):
            return original(accelerator, model)
        result = prepare(accelerator, model, args)
        prepared = True
        return result

    module.fsdp2_prepare_model = dispatch
    try:
        yield
        if not prepared:
            raise RuntimeError('Accelerate did not invoke FSDPTurbo for a trainable model.')
    finally:
        module.fsdp2_prepare_model = original
