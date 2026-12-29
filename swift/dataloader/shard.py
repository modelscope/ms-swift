# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from typing import Optional

from swift.utils import to_device


class BatchSamplerShard:

    def __init__(
        self,
        total_samples: int,
        batch_size: int,
        shuffle: bool,
        drop_last: bool,
        data_seed: Optional[int],
        tp_size: int = 1,
        group_by_length: bool = False,
        lengths=None,
    ):
        self.tp_size = tp_size
        self._global_total_samples = total_samples
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.base_seed = data_seed or 0
        self.curr_seed = self.base_seed
        self.group_by_length = group_by_length
        if group_by_length and not shuffle:
            raise ValueError('shuffle must be True when group_by_length is True')
        self.lengths = lengths
        if self.lengths is not None:
            self.lengths = [max(length) if isinstance(length, list) else length for length in self.lengths]

    @property
    def rank(self):
        return (dist.get_rank() // self.tp_size) if dist.is_initialized() else 0

    @property
    def world_size(self):
        return (dist.get_world_size() // self.tp_size) if dist.is_initialized() else 1

    @property
    def total_samples(self):
        """This rank's share of the samples, resolved as LAZILY as rank/world_size are.

        Dividing in __init__ instead silently assumed the process group was already up by then, which
        is not true for every caller: swift.dev's run_sft builds the dataloader before it builds the
        model, and building the model is what initializes the group, so world_size answered 1 and each
        rank kept the FULL count. That has two consequences, neither of which looks like a sharding
        bug: __len__ reports world_size x too many micro-batches (so an epoch-driven step budget and
        the lr schedule derived from it are inflated by that factor), and __iter__ strides past the end
        of the dataset into `IndexError: Invalid key: N is out of bounds` once a run actually consumes
        its whole shard -- a short run stops before reaching it and looks fine.

        The value is identical to the old one whenever the group IS up at construction time, which
        covers legacy (mixin.py builds this inside get_train_dataloader) and the subclass that pins
        world_size to a passed-in DP size.
        """
        return self._global_total_samples // self.world_size

    def __iter__(self):
        world_size = self.world_size
        total_size = self.total_samples * world_size
        if total_size == 0:
            return
        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.curr_seed)
            if self.group_by_length:
                from transformers.trainer_pt_utils import get_length_grouped_indices
                total_idx = get_length_grouped_indices(self.lengths, self.batch_size * world_size, generator=generator)
            else:
                total_idx = torch.randperm(total_size, generator=generator).tolist()
            # Length grouping orders the full dataset. Shard only the evenly divisible prefix.
            total_idx = total_idx[self.rank:total_size:world_size]
        else:
            total_idx = range(self.rank, total_size, world_size)

        batch = []
        # Last batch if not complete will be dropped.
        for idx in total_idx:
            batch.append(idx)
            if len(batch) == self.batch_size:
                yield batch
                batch = []
        if not self.drop_last and len(batch) > 0:
            yield batch
        return

    def set_epoch(self, epoch: int):
        self.curr_seed = self.base_seed + epoch

    def __len__(self) -> int:
        if self.drop_last:
            return self.total_samples // self.batch_size
        else:
            return (self.total_samples + self.batch_size - 1) // self.batch_size


class DataLoaderShard(DataLoader):

    def __init__(self, dataset, device=None, **dataloader_params):
        self.device = device
        super().__init__(dataset, **dataloader_params)

    def set_epoch(self, epoch: int):
        if self.batch_sampler is not None and hasattr(self.batch_sampler, 'set_epoch'):
            self.batch_sampler.set_epoch(epoch)
        elif hasattr(self.batch_sampler, 'batch_sampler') and hasattr(self.batch_sampler.batch_sampler, 'set_epoch'):
            self.batch_sampler.batch_sampler.set_epoch(epoch)
        elif self.sampler is not None and hasattr(self.sampler, 'set_epoch'):
            self.sampler.set_epoch(epoch)

    def __iter__(self):
        for item in super().__iter__():
            if self.device:
                item = to_device(item, self.device)
            yield item
