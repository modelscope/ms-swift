# Copyright (c) ModelScope Contributors. All rights reserved.
import math
import torch
import torch.distributed as dist
from torch.nn import CrossEntropyLoss
from torch.utils.data import Sampler
from typing import Any, Iterator

from swift.dataloader import DataLoaderDispatcher
from .sequence_parallel import sequence_parallel


class GatherTensor(torch.autograd.Function):
    """Gather tensor from sequence group (autograd supported)"""

    @staticmethod
    def forward(ctx, tensor, dim=0, position_ids=None):
        ctx.dim = dim
        if position_ids is not None:
            position_ids = sequence_parallel.pad(position_ids, padding_value=-1, position_ids=position_ids)
        ctx.position_ids = position_ids
        return sequence_parallel.gather(tensor, dim=dim, position_ids=position_ids)

    @staticmethod
    def backward(ctx, grad_output):
        grad_input = sequence_parallel.split(grad_output, dim=ctx.dim, position_ids=ctx.position_ids)
        return grad_input, None, None


class GatherLoss(torch.autograd.Function):
    """Gather loss from sequence group"""

    @staticmethod
    def forward(ctx, loss, labels, gather_idx=None, position_ids=None):
        """
        Args:
            loss: loss tensor after splitting
            labels: labels tensor after splitting
            gather_idx: gather the tensors on this dim
        """
        # change from label.shape to loss, because label may be None
        ctx.scatter_shape = loss.shape[gather_idx or 0]
        ctx.gather_idx = gather_idx or 0
        if position_ids is not None:
            position_ids = sequence_parallel.pad(position_ids, padding_value=-1, position_ids=position_ids)
        ctx.position_ids = position_ids
        output = sequence_parallel.gather(loss, dim=ctx.gather_idx, position_ids=position_ids)
        if labels is not None:
            labels_output = sequence_parallel.gather(labels, dim=ctx.gather_idx, position_ids=position_ids)
        else:
            labels_output = None
        return output, labels_output

    @staticmethod
    def backward(ctx, *grad_output):
        _grad = grad_output[0] * sequence_parallel.world_size
        if sequence_parallel.rp_world_size > 1:
            _grad = sequence_parallel.split(_grad, dim=ctx.gather_idx, position_ids=ctx.position_ids).contiguous()
        else:
            _grad = _grad.split(
                ctx.scatter_shape, dim=ctx.gather_idx)[dist.get_rank(sequence_parallel.sp_group)].contiguous()
        return _grad, None, None, None


class ChunkedCrossEntropyLoss(torch.autograd.Function):

    @staticmethod
    def forward(ctx, logits, labels, chunk_size):
        ctx.save_for_backward(logits, labels)
        ctx.chunk_size = chunk_size

        losses = []
        for i in range(math.ceil(logits.shape[0] / chunk_size)):
            l_start = i * chunk_size
            l_end = min((i + 1) * chunk_size, logits.shape[0])
            logits_chunk = logits[l_start:l_end]
            labels_chunk = labels[l_start:l_end]
            loss_fct = CrossEntropyLoss(reduction='none')
            loss_chunk = loss_fct(logits_chunk, labels_chunk)
            losses.append(loss_chunk)
            del logits_chunk
            del labels_chunk
        all_losses = torch.cat(losses)
        # Autocast may compute CE in FP32 even when the saved logits are low precision.
        ctx.loss_dtype = all_losses.dtype
        return all_losses

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        logits, labels = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        grad_logits = torch.empty_like(logits)

        for i in range(math.ceil(logits.shape[0] / chunk_size)):
            l_start = i * chunk_size
            l_end = min((i + 1) * chunk_size, logits.shape[0])
            logits_chunk = logits[l_start:l_end].detach()
            labels_chunk = labels[l_start:l_end]
            grad_chunk = grad_logits[l_start:l_end]
            if grad_chunk.dtype == ctx.loss_dtype:
                torch.softmax(logits_chunk, dim=-1, out=grad_chunk)
            else:
                grad_chunk = torch.softmax(logits_chunk, dim=-1, dtype=ctx.loss_dtype)
            targets = labels_chunk.clamp_min(0).unsqueeze(-1)
            grad_output_chunk = grad_outputs[0][l_start:l_end].masked_fill(labels_chunk == -100, 0).unsqueeze(-1)
            grad_chunk.mul_(grad_output_chunk)
            grad_chunk.scatter_add_(1, targets, -grad_output_chunk)
            if grad_chunk.dtype != grad_logits.dtype:
                grad_logits[l_start:l_end] = grad_chunk

        return grad_logits, None, None


class SequenceParallelSampler(Sampler):
    """Shard the dataset over the data-parallel group.

    With ``round_up=False`` this mirrors ``BatchSamplerShard`` so an SP run sees the same per-step
    sample set as a non-SP run; ``round_up=True`` keeps full coverage for evaluation.
    """

    def __init__(self, sp_instance, dataset, shuffle: bool = True, seed=None, *, round_up: bool) -> None:
        self.sp_instance = sp_instance
        rank = dist.get_rank(sp_instance.device_mesh['data'].get_group())
        world_size = sp_instance.device_mesh['data'].size()
        self.rank = rank
        self.world_size = world_size

        self.dataset = dataset
        self.shuffle = shuffle
        assert seed is not None
        self.seed = seed
        self.epoch = 0
        self.round_up = round_up

        # Each sample is replicated over the sequence-parallel group.
        self.global_world_size = world_size * sp_instance.world_size
        if self.round_up:
            self.num_samples = math.ceil(len(self.dataset) / world_size)
            self.total_size = self.num_samples * self.world_size
        else:
            self.total_size = (len(self.dataset) // self.global_world_size) * self.global_world_size
            self.num_samples = self.total_size // world_size

    def __iter__(self) -> Iterator[int]:
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            shuffle_size = len(self.dataset) if self.round_up else self.total_size
            indices = torch.randperm(shuffle_size, generator=g)
        else:
            indices = torch.arange(len(self.dataset))

        shard = indices[self.rank:self.total_size:self.world_size].tolist()
        # Rounding up adds fewer than world_size entries, so each rank needs at most one repeated index.
        if self.round_up and len(shard) < self.num_samples:
            position = self.rank + len(shard) * self.world_size
            shard.append(indices[position % len(indices)].item())
        return iter(shard)

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch


class SequenceParallelDispatcher(DataLoaderDispatcher):
    """Dispatcher for sequence parallel training"""

    def __init__(self, dataloader, sp_instance, device=None, skip_batches: int = 0):
        super().__init__(dataloader)
        self.sp_instance = sp_instance
        self.device = device
        self.skip_batches = skip_batches

    @property
    def rank(self):
        return self.sp_instance.dp_rank if dist.is_initialized() else 0

    @property
    def world_size(self):
        return self.sp_instance.dp_world_size if dist.is_initialized() else 1

    @property
    def group(self):
        return self.sp_instance.dp_group if dist.is_initialized() else 1
