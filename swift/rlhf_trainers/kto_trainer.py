# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
import torch.nn as nn
import trl
from contextlib import nullcontext
from packaging import version
from peft import PeftModel
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import PreTrainedModel
from transformers.integrations import is_deepspeed_zero3_enabled
from typing import Dict, Optional, Union

from swift.trainers import SwiftMixin, disable_gradient_checkpointing
from swift.utils import get_logger
from .rlhf_mixin import RLHFTrainerMixin

logger = get_logger()

if version.parse(trl.__version__) >= version.parse('0.26.0'):
    from trl.experimental.kto import KTOTrainer as HFKTOTrainer
else:
    from trl import KTOTrainer as HFKTOTrainer

del HFKTOTrainer.__init__


class ReferenceLogpsDataset(Dataset):

    def __init__(self, dataset, columns: Dict[str, list]):
        self.dataset = dataset
        self.columns = columns

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        if isinstance(idx, str):
            return self.dataset[idx]
        return {**self.dataset[idx], **{k: v[idx] for k, v in self.columns.items()}}


class KTOTrainer(RLHFTrainerMixin, SwiftMixin, HFKTOTrainer):

    def __init__(self,
                 model: Optional[Union[PreTrainedModel, nn.Module, str]] = None,
                 ref_model: Optional[Union[PreTrainedModel, nn.Module, str]] = None,
                 *_args,
                 **kwargs):
        args = kwargs['args']
        args.disable_dropout = True
        self.desirable_weight = args.desirable_weight
        self.undesirable_weight = args.undesirable_weight
        self.precompute_ref_log_probs = args.precompute_ref_log_probs
        if self.precompute_ref_log_probs and (is_deepspeed_zero3_enabled() or args.fsdp or args.use_liger_kernel
                                              or ref_model is None and not isinstance(model, PeftModel)):
            raise ValueError('precompute_ref_log_probs=True does not support DeepSpeed ZeRO-3, FSDP or Liger kernels, '
                             'and needs a PEFT model or a separate ref_model.')
        # The train set is precomputed in get_train_dataloader; eval computes reference log probs every step.
        self._precomputed_train_ref_log_probs = self._precomputed_eval_ref_log_probs = True
        if hasattr(args, 'loss_type'):
            self.loss_type = args.loss_type
        else:
            self.loss_type = 'kto'

        self.ref_adapter_name = getattr(args, 'ref_adapter_name', None)
        self.model_adapter_name = None
        # Not all losses require a KL calculation
        self.calculate_KL = True
        if self.loss_type in ['apo_zero_unpaired']:
            self.calculate_KL = False
        super().__init__(model, ref_model, *_args, **kwargs)

    def get_train_dataloader(self, *args, **kwargs):
        if self.precompute_ref_log_probs and not isinstance(self.train_dataset, ReferenceLogpsDataset):
            self.train_dataset = self._precompute_ref_logps(self.train_dataset)
        return super().get_train_dataloader(*args, **kwargs)

    @torch.no_grad()
    def _precompute_ref_logps(self, dataset):
        dataloader = self.accelerator.prepare(
            DataLoader(
                dataset,
                batch_size=self.args.per_device_train_batch_size,
                collate_fn=self.data_collator,
                num_workers=self.args.dataloader_num_workers))
        model = self.model if self.ref_model is None else self.ref_model
        keys = {'completion_': 'reference_logps', 'KL_completion_': 'reference_KL_logps'}
        if not self.calculate_KL:
            keys.pop('KL_completion_')
        columns = {key: [] for key in keys.values()}
        # self.model is not prepared yet: apply the autocast and fp32 outputs of its prepared forward.
        with self.null_ref_context() if self.ref_model is None else nullcontext(), self.accelerator.autocast():
            for batch in tqdm(dataloader, desc='Reference log probs'):
                for prefix, key in keys.items():
                    model_kwargs, labels = self._get_model_kwargs(batch, prefix)
                    logits = model(**model_kwargs).logits
                    if self.accelerator.native_amp:
                        logits = logits.float()
                    logps = self.get_batch_logps(model_kwargs, logits, labels)[0]
                    columns[key] += self.accelerator.gather_for_metrics(logps).tolist()
        return ReferenceLogpsDataset(dataset, columns)

    # Code borrowed from huggingface/trl
    def forward(
        self, model: nn.Module, batch: Dict[str, Union[list, torch.LongTensor]]
    ) -> tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        KL_logps = self._compute_kl_logps(model, batch)
        model_kwargs, labels = self._get_model_kwargs(batch, 'completion_')
        if self.aux_loss_enabled:
            model_kwargs['output_router_logits'] = True

        outputs = model(**model_kwargs)
        completion_logits = outputs.logits

        completion_logps, completion_logits = self.get_batch_logps(model_kwargs, completion_logits, labels)

        if completion_logps.shape[0] != len(batch['label']):
            raise ValueError('There is a mismatch between the number of examples in this batch and the number of '
                             'examples for which an output sequence was predicted.')

        chosen_idx = [i for i in range(completion_logps.shape[0]) if batch['label'][i] is True]
        rejected_idx = [i for i in range(completion_logps.shape[0]) if batch['label'][i] is False]

        chosen_logps = completion_logps[chosen_idx, ...]
        rejected_logps = completion_logps[rejected_idx, ...]

        chosen_logits = completion_logits[chosen_idx]
        rejected_logits = completion_logits[rejected_idx]

        if self.aux_loss_enabled:
            return (chosen_logps, rejected_logps, chosen_logits, rejected_logits, KL_logps, outputs.aux_loss)
        else:
            return (chosen_logps, rejected_logps, chosen_logits, rejected_logits, KL_logps)

    def _get_model_kwargs(self, inputs, prefix: str):
        model_kwargs = {k[len(prefix):]: v for k, v in inputs.items() if k.startswith(prefix)}
        use_logits_to_keep = self.get_use_logits_to_keep(self.template.sequence_parallel_size == 1)
        if use_logits_to_keep:
            self.prepare_logits_to_keep(model_kwargs)
        labels = model_kwargs['labels']
        if not self.is_encoder_decoder:
            model_kwargs.pop('labels')
        return model_kwargs, labels

    def get_batch_logps(
        self,
        inputs,
        logits: torch.FloatTensor,
        labels: torch.LongTensor,
    ) -> torch.FloatTensor:
        text_position_ids = inputs.pop('text_position_ids', None)
        if text_position_ids is None:
            text_position_ids = inputs.get('position_ids')
        if logits.shape[1] != labels.shape[1]:
            # for llava, the model returns logits for the entire sequence, including the image tokens
            # (placed before the text tokens)
            logits = logits[:, -labels.shape[1]:]

        if not self.is_encoder_decoder and self.template.sequence_parallel_size == 1:
            # Shift so that tokens < n predict n
            labels = torch.roll(labels, shifts=-1, dims=1)
        per_token_logps, sum_logits, loss_mask = self.get_per_token_logps(
            logits, labels, label_pad_token_id=self.label_pad_token_id, reduction='sum')
        if self.template.padding_free:
            cu_seqlens = self.get_cu_seqlens(text_position_ids, inputs.get('logits_to_keep'))
            completion_lengths = cu_seqlens[1:] - cu_seqlens[:-1]
            packed_values = torch.stack((per_token_logps.flatten(), sum_logits.to(per_token_logps.dtype).flatten()),
                                        dim=-1)
            all_logps, all_logits = self._packed_sequence_sum(packed_values, completion_lengths).unbind(dim=-1)
        else:
            all_logps = per_token_logps.sum(-1)
            all_logits = sum_logits.sum(-1)
        return all_logps, all_logits

    # Code borrowed from huggingface/trl (compat trl<0.17)
    def _compute_kl_logps(self, model, batch):
        """Compute KL log probabilities for a given batch."""
        KL_logps = None
        if self.calculate_KL:
            KL_model_kwargs, labels = self._get_model_kwargs(batch, 'KL_completion_')
            with torch.no_grad(), disable_gradient_checkpointing(model, self.args.gradient_checkpointing_kwargs):
                KL_logits = model(**KL_model_kwargs).logits
            KL_logps, _ = self.get_batch_logps(KL_model_kwargs, KL_logits, labels)
        return KL_logps
