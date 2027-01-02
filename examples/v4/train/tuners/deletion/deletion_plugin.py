# Copyright (c) ModelScope Contributors. All rights reserved.
"""Deletion Tuning for v4 SFT and Transformers GRPO on one device."""
import hashlib
import json
import numpy as np
import os
import torch
import zipfile
from itertools import islice
from pathlib import Path
from safetensors.torch import safe_open, save_file
from tempfile import TemporaryDirectory
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from swift.callbacks import TrainerCallback, callbacks_map
from swift.tuner_plugin import Tuner, model_prepare_hooks, tuners_map


def soft_mask(logits, alpha):
    # Keep the gradient in the positive tail where fp32 sigmoid rounds to one.
    return F.logsigmoid(alpha * logits).exp()


class MaskedLinear(nn.Module):

    def __init__(self, layer, logits):
        super().__init__()
        self.weight = layer.weight
        self.bias = layer.bias
        self.logits = nn.Parameter(logits.to(self.weight.device))
        self.alpha = 1000.

    def forward(self, x):
        # Generation and old-policy scoring run under no_grad, even during training.
        if self.training and torch.is_grad_enabled():
            mask = soft_mask(self.logits, self.alpha).to(self.weight.dtype)
        else:
            mask = self.logits > 0
        return F.linear(x, self.weight * mask, self.bias)


def targets(model):
    if getattr(model, 'is_quantized', False) or getattr(model, 'is_loaded_in_4bit', False):
        raise ValueError('Deletion Tuning requires an unquantized model')
    layers = {name: mod for name, mod in model.named_modules() if name.endswith('.mlp.gate_proj')}
    if not layers:
        raise ValueError('Expected at least one .mlp.gate_proj layer')
    for name, layer in layers.items():
        if (type(layer) is not nn.Linear or layer.weight.dtype not in (torch.float16, torch.bfloat16, torch.float32)
                or layer.weight.is_meta or hasattr(layer.weight, 'ds_id')):
            raise ValueError(f'{name} must be an unsharded floating-point nn.Linear')
    return layers


def fingerprint(layers):
    digest = hashlib.sha256()
    for name, layer in layers.items():
        weight = layer.weight.detach()
        digest.update(f'{name}:{list(weight.shape)}:{weight.dtype}'.encode())
        digest.update(weight.contiguous().view(torch.uint8).cpu().numpy())
    return digest.hexdigest()


@torch.no_grad()
def calibrate(model, layers, tokenizer, path):
    """Accumulate Wanda input norms over a small local training sample."""
    norms = {}

    def capture(name):

        def hook(module, inputs):
            x = inputs[0].float().flatten(0, -2)
            norms[name] = norms.get(name, 0) + torch.linalg.vector_norm(x, dim=0)

        return hook

    hooks = [layer.register_forward_pre_hook(capture(name)) for name, layer in layers.items()]
    training = model.training
    try:
        model.eval()
        with open(path, encoding='utf-8') as stream:
            for line in islice((line for line in stream if line.strip()), 32):
                row = json.loads(line)
                text = row.get('text') or tokenizer.apply_chat_template(row['messages'], tokenize=False)
                ids = tokenizer(
                    text, add_special_tokens=False, truncation=True, max_length=512, return_tensors='pt').input_ids
                model(input_ids=ids.to(model.device), use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
        model.train(training)
    if norms.keys() != layers.keys():
        raise ValueError('Calibration must exercise every target layer')
    return norms


def initial_logits(weight, norm):
    scores = (weight.detach().float().abs() * norm).flatten().cpu()
    indices = scores.topk(max(1, scores.numel() // 2048), largest=False).indices
    logits = torch.empty_like(scores).normal_(0.008, 0.002).clamp_(min=1e-4)
    logits[indices] *= -1
    return logits.view_as(weight)


def install(model, layers, base, logits, steps):
    model.requires_grad_(False)
    model._deletion_base = base
    model._deletion_steps = steps
    model._deletion_gates = {}
    for name, layer in layers.items():
        gate = MaskedLinear(layer, logits[name]).train(layer.training)
        parent, _, child = name.rpartition('.')
        setattr(model.get_submodule(parent), child, gate)
        model._deletion_gates[name] = gate
    return model


@torch.no_grad()
def apply_mask(layers, base, directory):
    with zipfile.ZipFile(directory / 'hard-mask.zip') as archive:
        manifest = json.loads(archive.read('manifest.json'))
        shapes = {name: list(layer.weight.shape) for name, layer in layers.items()}
        if manifest['format'] != 1 or manifest['base'] != base or manifest['shapes'] != shapes:
            raise ValueError('Deletion mask does not match target weights')
        # Check all payloads before modifying the first layer. Never extract paths.
        packed = {}
        for name, layer in layers.items():
            size = (layer.weight.numel() + 7) // 8
            if archive.getinfo(name).file_size != size:
                raise ValueError(f'Invalid mask size for {name}')
            packed[name] = np.frombuffer(archive.read(name), dtype=np.uint8)
    for name, layer in layers.items():
        bits = np.unpackbits(packed[name], count=layer.weight.numel())
        mask = torch.from_numpy(bits).view_as(layer.weight).to(layer.weight.device)
        layer.weight = nn.Parameter(layer.weight * mask, requires_grad=False)


class DeletionTuner(Tuner):

    @staticmethod
    def prepare_model(args, model):
        layers = targets(model)
        norms = {}
        path = os.getenv('DELETION_CALIBRATION')
        if path:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(args.model_info.model_dir)
            norms = calibrate(model, layers, tokenizer, path)
        logits = {n: initial_logits(layer.weight, norms.get(n, 1.)) for n, layer in layers.items()}
        return install(model, layers, fingerprint(layers), logits, 0)

    @staticmethod
    def save_pretrained(model, save_directory, state_dict=None, safe_serialization=True, **kwargs):
        directory = Path(save_directory)
        directory.mkdir(parents=True, exist_ok=True)
        layers = model._deletion_gates
        tensors = {}
        for name, layer in layers.items():
            value = layer.logits if state_dict is None else state_dict[name + '.logits']
            tensors[name] = value.detach().cpu().contiguous()
        metadata = {'base': model._deletion_base, 'effective_steps': str(model._deletion_steps)}
        with TemporaryDirectory(dir=directory) as tmp:
            path = Path(tmp)
            save_file(tensors, str(path / 'gates.safetensors'), metadata=metadata)
            manifest = {
                'format': 1,
                'base': model._deletion_base,
                'dtype': str(next(iter(layers.values())).weight.dtype).split('.')[-1],
                'shapes': {
                    n: list(t.shape)
                    for n, t in tensors.items()
                }
            }
            with zipfile.ZipFile(path / 'hard-mask.zip', 'w', compression=zipfile.ZIP_DEFLATED) as archive:
                for name, tensor in tensors.items():
                    archive.writestr(name, np.packbits((tensor > 0).numpy()).tobytes())
                archive.writestr('manifest.json', json.dumps(manifest))
            for file in path.iterdir():
                file.replace(directory / file.name)

    @staticmethod
    def from_pretrained(model, model_id, **kwargs):
        directory = Path(model_id)
        layers = targets(model)
        base = fingerprint(layers)
        if not kwargs.get('is_trainable'):
            apply_mask(layers, base, directory)
            return model
        checkpoint_file = directory / 'gates.safetensors'
        if not checkpoint_file.is_file():
            raise ValueError('Training requires gates.safetensors. A hard mask is inference-only.')
        with safe_open(str(checkpoint_file), framework='pt') as f:
            metadata = f.metadata() or {}
            if metadata.get('base') != base or set(f.keys()) != layers.keys():
                raise ValueError('Deletion checkpoint does not match target weights')
            if not metadata.get('effective_steps', '').isdigit():
                raise ValueError('Invalid or missing effective step count in gates.safetensors')
            steps = int(metadata['effective_steps'])
            logits = {name: f.get_tensor(name) for name in layers}
        for name, tensor in logits.items():
            if tensor.shape != layers[name].weight.shape or tensor.dtype != torch.float32:
                raise ValueError(f'Invalid gate tensor for {name}')
        model._deletion_loaded_from = directory.resolve()
        return install(model, layers, base, logits, steps)


def squared_norm(logits, weight, alpha):
    return (weight.float() * soft_mask(logits, alpha)).square().sum()


class DeletionCallback(TrainerCallback):

    def on_init_end(self, args, state, control, model, **kwargs):
        self.model = model
        self.gates = model._deletion_gates.values()
        self.has_signal = False
        self.base_loss = self.trainer.compute_loss
        self.trainer.compute_loss = self.compute_loss
        if getattr(model, '_deletion_loaded_from', None):
            self.trainer._load_from_checkpoint = self.check_preloaded

    def check_preloaded(self, resume_from_checkpoint, model=None):
        # Swift loaded the gates before creating this trainer. HF still restores
        # the optimizer, scheduler, RNG and TrainerState separately.
        if Path(resume_from_checkpoint).resolve() != self.model._deletion_loaded_from:
            raise ValueError('Resume directory differs from the preloaded gate checkpoint')

    def compute_loss(self, model, inputs, *args, **kwargs):
        if not model.training:
            return self.base_loss(model, inputs, *args, **kwargs)
        state = self.trainer.state
        progress = min(1., self.model._deletion_steps / max(1, state.max_steps - 1))
        for gate in self.gates:
            gate.alpha = 1000. + 9000. * progress
        batch = inputs[0] if isinstance(inputs, list) else inputs
        signal = 'grpo_batch' not in batch or bool(batch['grpo_batch'].advantages.detach().ne(0).any())
        self.has_signal |= signal
        loss = self.base_loss(model, inputs, *args, **kwargs)
        if not signal or progress == 1.:
            return loss
        # Recompute each temporary FP32 masked weight separately during backward.
        norms = [checkpoint(squared_norm, g.logits, g.weight, g.alpha, use_reentrant=False) for g in self.gates]
        penalty = -1e-5 * (1. - progress) * torch.stack(norms).sum()
        if isinstance(loss, tuple):
            return (loss[0] + penalty, *loss[1:])
        return loss + penalty

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        # Clear gradients for an entirely idle accumulation window so AdamW
        # cannot move gates through momentum or weight decay.
        if not self.has_signal:
            for gate in self.gates:
                gate.logits.grad = None
        self.has_signal = self.has_signal and any(gate.logits.grad is not None for gate in self.gates)

    def on_step_end(self, args, state, control, **kwargs):
        updated = self.has_signal and not self.trainer.accelerator.optimizer_step_was_skipped
        if updated:
            self.model._deletion_steps += 1
        self.trainer.custom_metrics['train']['deletion/update_rate'].update(float(updated))
        self.has_signal = False


def prepare_deletion(args, model):
    if args.tuner_type != 'deletion':
        return model
    training = args.training_args
    if training.world_size != 1 or training.fsdp or training.deepspeed:
        raise ValueError('Deletion Tuning requires single-process training without FSDP or DeepSpeed')
    if training.load_best_model_at_end:
        raise ValueError('Load the selected Deletion Tuning checkpoint explicitly with --adapters')
    if getattr(args, 'rlhf_type', None) not in (None, 'grpo') or args.task_type != 'causal_lm':
        raise ValueError('Deletion Tuning supports causal LM SFT and GRPO')
    if getattr(args, 'rlhf_type', None) == 'grpo' and (args.use_vllm or args.beta or args.use_gym_env):
        raise ValueError('Use --use_vllm false --beta 0 and a reward function without Gym')
    if not args.resume_from_checkpoint or args.resume_only_model:
        # Loading --adapters starts a fresh optimizer and annealing schedule.
        model._deletion_steps = 0
    if training.gradient_checkpointing:
        options = dict(training.gradient_checkpointing_kwargs or {})
        if options.get('use_reentrant'):
            raise ValueError('Deletion Tuning requires non-reentrant gradient checkpointing')
        training.gradient_checkpointing_kwargs = dict(options, use_reentrant=False)
    if 'deletion' not in training.callbacks:
        training.callbacks.append('deletion')
    return model


tuners_map['deletion'] = DeletionTuner
callbacks_map['deletion'] = DeletionCallback
model_prepare_hooks['deletion'] = prepare_deletion
