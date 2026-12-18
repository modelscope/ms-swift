# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
from collections import namedtuple
from functools import partial
from megatron.core import mpu
from megatron.core.utils import get_attr_wrapped_model
from torch.distributed.nn import all_reduce

from swift.rlhf_trainers import DPOTrainer
from swift.utils import get_current_device, get_logger
from .rlhf_mixin import MegatronRLHFTrainer

logger = get_logger()


class DummyDPOTrainer(DPOTrainer):
    # For reusing the dpo_loss function implemented in Swift's DPOTrainer.
    def __init__(self, args):
        self.accelerator = namedtuple('Accelerator', ['device'])(device=get_current_device())
        self.f_alpha_divergence_coef = 1.
        self.f_divergence_params = {'alpha_divergence_coef': self.f_alpha_divergence_coef}
        self.reference_free = args.reference_free
        self.label_smoothing = args.label_smoothing
        self.f_divergence_type = args.f_divergence_type
        self.loss_type = args.loss_type
        self.beta = args.beta


class MegatronDPOTrainer(MegatronRLHFTrainer):

    def __init__(self, args, template):
        super().__init__(args, template)
        self.dummy_dpo_trainer = DummyDPOTrainer(args)
        # Average number of pairs per packed sequence, set in `setup_training` when packing is used.
        self.pairs_per_pack = None

    def setup_training(self, train_dataset, val_dataset):
        packed_idx = getattr(train_dataset, 'packed_idx', None)
        if packed_idx:
            # With packing, a micro-batch holds a variable number of pairs. Averaging the loss inside each
            # micro-batch would give a pair in a pack of N pairs a weight of 1/N. Instead, `loss_func` sums
            # the per-pair losses and divides by the average number of pairs per pack, so every pair gets the
            # same weight and the loss scale stays close to the per-pair mean.
            self.pairs_per_pack = sum(len(idx) for idx in packed_idx) / len(packed_idx)
            logger.info(f'DPO packing: {self.pairs_per_pack:.2f} pairs per pack on average; '
                        'the loss of each pack is the sum of its pair losses divided by this value.')
        elif self.args.packing:
            logger.warning('DPO packing: the number of pairs per pack is unknown (e.g. streaming), '
                           'falling back to the mean loss of each pack, which weights pairs unevenly.')
        return super().setup_training(train_dataset, val_dataset)

    def loss_func(self, output_tensor: torch.Tensor, *, labels: torch.Tensor, packed_seq_params):
        ref_output_tensor = output_tensor[:output_tensor.shape[0] // 2].detach()
        output_tensor = output_tensor[output_tensor.shape[0] // 2:]
        args = self.args
        num_samples = labels.shape[0] if packed_seq_params is None else packed_seq_params.seq_lens.shape[0]

        logps = self.get_logps(output_tensor, labels, packed_seq_params)
        ref_logps = self.get_logps(ref_output_tensor, labels, packed_seq_params)
        loss, chosen_rewards, rejected_rewards = self.dummy_dpo_trainer.dpo_loss(
            logps[:num_samples // 2],
            logps[num_samples // 2:],
            ref_logps[:num_samples // 2],
            ref_logps[num_samples // 2:],
        )
        pairs_per_pack = self.pairs_per_pack
        if args.rpo_alpha and pairs_per_pack is not None:
            # NLL of each chosen response, averaged over its own tokens, so it is weighted per pair like the DPO
            # term. `get_logps` of a tensor of -1 counts the label tokens of each sequence.
            loss_mask = labels != -100
            num_tokens = self.get_logps(-loss_mask.to(output_tensor.dtype), labels, packed_seq_params)
            nll_loss = -logps[:num_samples // 2] / num_tokens[:num_samples // 2].clamp(min=1)
            loss = loss + args.rpo_alpha * nll_loss
        elif args.rpo_alpha:
            loss_mask = labels != -100
            if args.padding_free:
                num_tokens = packed_seq_params.cu_seqlens_q[num_samples // 2] // args.context_parallel_size
                loss_mask[:, num_tokens:] = 0
            else:
                loss_mask[num_samples // 2:] = 0
            nll_loss = torch.concat([torch.sum(output_tensor * loss_mask)[None], loss_mask.sum()[None]])
            if args.context_parallel_size > 1:
                nll_loss = all_reduce(nll_loss, group=mpu.get_context_parallel_group())
            nll_loss = nll_loss[0] / nll_loss[1]
            loss = loss + args.rpo_alpha * nll_loss
        loss_mean = loss.mean()
        if pairs_per_pack is not None:
            loss = loss.sum() / pairs_per_pack
        else:
            loss = loss_mean
        metric = {
            'loss': loss_mean.detach().clone(),
            'logps/chosen': logps[:num_samples // 2].mean(),
            'logps/rejected': logps[num_samples // 2:].mean(),
            'rewards/chosen': chosen_rewards.mean(),
            'rewards/rejected': rejected_rewards.mean(),
            'rewards/accuracies': (chosen_rewards > rejected_rewards).float().mean(),
            'rewards/margins': (chosen_rewards - rejected_rewards).mean(),
        }
        if args.rpo_alpha:
            metric['nll_loss'] = nll_loss.detach().mean()
        metric = self._all_reduce_metric(metric)
        # fix megatron-lm bug
        loss = loss / mpu.get_context_parallel_world_size()
        return loss, metric

    def forward_step(self, data_iterator, model):
        unwrapped_model = get_attr_wrapped_model(model, 'get_input_tensor', return_model_obj=True)
        input_tensor = unwrapped_model.get_input_tensor()
        vp_stage = unwrapped_model.vp_stage
        data = self.get_batch(data_iterator, vp_stage)
        data.pop('loss_scale', None)
        # ref_model
        with torch.no_grad(), self.null_ref_context() as ref_models:
            ref_model = ref_models[vp_stage or 0]
            if input_tensor is not None:
                ref_model.set_input_tensor(input_tensor[:input_tensor.shape[0] // 2].detach())
            ref_output_tensor = ref_model(**data)

        if input_tensor is not None:
            unwrapped_model.set_input_tensor(input_tensor[input_tensor.shape[0] // 2:])
        output_tensor = model(**data)
        return torch.concat([ref_output_tensor, output_tensor], dim=0), partial(
            self.loss_func, labels=data.get('labels'), packed_seq_params=data.get('packed_seq_params'))
