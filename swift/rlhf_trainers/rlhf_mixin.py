# Copyright (c) ModelScope Contributors. All rights reserved.
import inspect
import torch
import torch.nn as nn
from accelerate.utils import is_peft_model
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from functools import partial
from torch.utils.data import DataLoader
from transformers import PreTrainedModel
from trl.models.utils import prepare_deepspeed
from trl.trainer import disable_dropout_in_model
from typing import Dict, List, Optional, Tuple, Union

from swift.rlhf_trainers.utils import selective_log_softmax
from swift.sequence_parallel import GatherLoss, sequence_parallel
from swift.utils import HfConfigFactory


class RLHFTrainerMixin:

    def __init__(self,
                 model: Optional[Union[PreTrainedModel, nn.Module]] = None,
                 ref_model: Optional[Union[PreTrainedModel, nn.Module]] = None,
                 *_args,
                 **kwargs):
        self.ref_model = ref_model
        self._stored_metrics = defaultdict(lambda: defaultdict(list))
        args = kwargs['args']
        self.beta = getattr(args, 'beta', 0.0)
        if getattr(args, 'disable_dropout', False):
            disable_dropout_in_model(model)
            if self.ref_model is not None:
                disable_dropout_in_model(self.ref_model)

        self.is_encoder_decoder = kwargs['template'].is_encoder_decoder
        self._peft_has_been_casted_to_bf16 = False
        self.generate_during_eval = getattr(args, 'generate_during_eval', False)
        if self.is_encoder_decoder:
            self.decoder_start_token_id = HfConfigFactory.get_config_attr(model.config, 'decoder_start_token_id')
            self.pad_token_id = HfConfigFactory.get_config_attr(model.config, 'pad_token_id')
        # not use
        self.is_vision_model = False
        self.label_pad_token_id = -100
        self.use_dpo_data_collator = True
        self.maybe_activation_offload_context = nullcontext()
        super().__init__(model, *_args, **kwargs)
        self.aux_loss_enabled = model.model_info.is_moe_model and args.router_aux_loss_coef > 0
        self.aux_loss_coef = args.router_aux_loss_coef
        if ref_model is not None:
            if self.is_deepspeed_enabled:
                self.ref_model = prepare_deepspeed(self.ref_model, self.accelerator)
            elif self.is_fsdp_enabled:
                from .utils import prepare_fsdp
                self.ref_model = prepare_fsdp(self.ref_model, self.accelerator)
            else:
                self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)

        self.padding_value = self.tokenizer.pad_token_id

    def create_loss_and_eval_metric(self, args):
        return {}

    def _prepare_inputs(self, inputs):
        inputs = super()._prepare_inputs(inputs)
        if self.template.sequence_parallel_size > 1:
            sequence_parallel.prepare_inputs(inputs)
        return inputs

    def get_train_dataloader(self, *args, **kwargs):
        # KTO precomputes reference logps here, before any compute_loss, so the upcast must cover it too.
        with self._fp32_preference_logits(self.model):
            train_dataloader = super().get_train_dataloader(*args, **kwargs)
        base_dataloader = train_dataloader.base_dataloader if hasattr(
            train_dataloader, 'base_dataloader') and isinstance(train_dataloader.base_dataloader,
                                                                DataLoader) else train_dataloader
        if base_dataloader.worker_init_fn is not None and not isinstance(
                base_dataloader.worker_init_fn, partial) and 'num_workers' in inspect.signature(
                    base_dataloader.worker_init_fn).parameters:
            base_dataloader.worker_init_fn = partial(
                base_dataloader.worker_init_fn,
                num_workers=self.args.dataloader_num_workers,
                rank=self.args.process_index)
        return train_dataloader

    def get_eval_dataloader(self, *args, **kwargs):
        with self._fp32_preference_logits(self.model):
            return super().get_eval_dataloader(*args, **kwargs)

    def concatenated_forward(
        self, model: nn.Module, batch: Dict[str, Union[List, torch.LongTensor]]
    ) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        model_kwargs = batch.copy()
        labels = model_kwargs.pop('labels', None)
        if self.is_encoder_decoder:
            model_kwargs['labels'] = labels

        if self.aux_loss_enabled:
            model_kwargs['output_router_logits'] = True
        outputs = model(**model_kwargs, use_cache=False)
        model_kwargs['labels'] = labels
        model_kwargs['chosen_labels'] = torch.zeros(model_kwargs['labels'].shape[0] // 2)  # just get shape
        if outputs.logits.shape[1] != labels.shape[1]:
            # for llava, the model returns logits for the entire sequence, including the image tokens
            # (placed before the text tokens)
            outputs.logits = outputs.logits[:, -labels.shape[1]:]
        for key in ['input_ids', 'attention_mask', 'labels']:
            model_kwargs[f'concatenated_{key}'] = model_kwargs.pop(key, None)
        if self.__class__.__name__ == 'ORPOTrainer':  # Pass-through labels
            model_kwargs['concatenated_input_ids'] = model_kwargs['concatenated_labels']

        @contextmanager
        def _patch_concatenated_forward():
            _old_concatenated_inputs = self.concatenated_inputs
            _old_model_call = model.__class__.__call__
            self.concatenated_inputs = lambda *args, **kwargs: model_kwargs
            model.__class__.__call__ = lambda *args, **kwargs: outputs
            try:
                yield
            finally:
                self.concatenated_inputs = _old_concatenated_inputs
                model.__class__.__call__ = _old_model_call

        with _patch_concatenated_forward():
            return super().concatenated_forward(model, model_kwargs)

    #: Families whose loss subtracts two SEQUENCE-level logp sums. At seq 512 a sum is ~-296, where
    #: the bf16 ulp is 2.0, so the difference cancels catastrophically. Keyed by trainer class, not
    #: args.rlhf_type: TrainerFactory.get_training_args drops fields absent from the TrainingArguments
    #: signature, and rlhf_type is not one of them. SimPO is carried by CPOTrainer; RewardTrainer is
    #: excluded because its loss differences scalar scores, not sequence sums.
    _FP32_LOGITS_TRAINERS = ('DPOTrainer', 'KTOTrainer', 'CPOTrainer', 'ORPOTrainer')

    @contextmanager
    def _fp32_preference_logits(self, model):
        """Upcast policy AND reference logits to fp32 inside the preference loss.

        Both sides are required: a bf16 reference sum cancels just as badly as the policy one. With
        fp32 logits, selective_log_softmax (swift's and TRL's) takes its stable gather+logsumexp
        branch, so the per-token logps and every later sequence sum stay fp32.
        """
        if self.__class__.__name__ not in self._FP32_LOGITS_TRAINERS:
            yield
            return

        def upcast(module, args, output):
            logits = getattr(output, 'logits', None)
            if logits is not None and logits.dtype in (torch.float16, torch.bfloat16):
                # ModelOutput.__setattr__ writes through to the dict, so attribute and item agree.
                output.logits = logits.float()
            return output

        handles = [m.register_forward_hook(upcast) for m in (model, self.ref_model) if m is not None]
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        with self._fp32_preference_logits(model):
            res = super().compute_loss(model, inputs, return_outputs=return_outputs)
        # compat transformers>=4.46.*
        if num_items_in_batch is not None and self.model_accepts_loss_kwargs:
            loss = res[0] if return_outputs else res
            loss = loss / self.args.gradient_accumulation_steps
            return (loss, res[1:]) if return_outputs else loss
        return res

    def prediction_step(self, model, inputs, prediction_loss_only=False, *args, **kwargs):
        # A trainer may score eval batches itself instead of routing them through compute_loss (DPO's
        # prediction_step calls get_batch_loss_metrics directly); the eval-side sequence logp sums
        # cancel in bf16 exactly like the training ones, so the upcast is entered here for all families.
        with self._fp32_preference_logits(model):
            return super().prediction_step(model, inputs, prediction_loss_only, *args, **kwargs)

    def _get_train_sampler(self, train_dataset=None):
        if train_dataset is None:
            train_dataset = self.train_dataset
        if getattr(self.args, 'train_dataloader_shuffle', True) or train_dataset is None:
            # shuffle=True keeps HF Trainer's own sampler strategy untouched, so an existing run's
            # read order is not silently changed by this override.
            get_train_sampler = super()._get_train_sampler
            parameters = inspect.signature(get_train_sampler).parameters
            kwargs = {'train_dataset': train_dataset} if 'train_dataset' in parameters else {}
            return get_train_sampler(**kwargs)
        # `--train_dataloader_shuffle false` used to be silently DEAD on the RLHF path: the SFT
        # trainers consume it in DataLoaderMixin's BatchSamplerShard, but this trainer family never
        # reaches that mixin, so HF Trainer's default RandomSampler shuffled the data whatever the
        # flag said. Honor the flag by reading the dataset in its own order, as SFT does.
        get_train_sampler = super()._get_train_sampler
        parameters = inspect.signature(get_train_sampler).parameters
        kwargs = {'train_dataset': train_dataset} if 'train_dataset' in parameters else {}
        sampler = get_train_sampler(**kwargs)
        # GRPO's RepeatSampler carries the num_generations copies of each prompt and owns its shuffle
        # flag; replacing it would put unrelated prompts into one advantage group.
        if hasattr(sampler, 'shuffle'):
            sampler.shuffle = False
            return sampler
        from torch.utils.data import SequentialSampler
        return SequentialSampler(train_dataset)

    @staticmethod
    def _packed_sequence_sum(values: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Sum contiguous packed token values without reading sequence lengths on the host."""
        segment_ids = torch.repeat_interleave(
            torch.arange(lengths.shape[0], device=lengths.device), lengths, output_size=values.shape[0])
        # Match torch.sum's effective accumulation precision for low-precision inputs.
        accumulation_values = values.float() if values.dtype in (torch.float16, torch.bfloat16) else values
        result = accumulation_values.new_zeros((lengths.shape[0], *values.shape[1:]))
        result.index_add_(0, segment_ids, accumulation_values)
        return result.to(values.dtype)

    def get_per_token_logps(
        self,
        logits: torch.FloatTensor,
        labels: torch.LongTensor,
        label_pad_token_id=-100,
        reduction='mean',
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if logits.shape[:-1] != labels.shape:
            raise ValueError(f'Logits (batch and sequence length dim) {logits.shape[:-1]}'
                             'and labels must have the same shape {labels.shape}')
        loss_mask = labels != label_pad_token_id
        labels = labels.clone()
        labels[~loss_mask] = 0
        if reduction == 'mean':
            reduce_logits = logits.mean(-1)
        elif reduction == 'sum':
            reduce_logits = logits.sum(-1)
        else:
            raise ValueError(f'Invalid reduction: {reduction}')
        if self.template.sequence_parallel_size == 1:
            # https://github.com/huggingface/trl/pull/2799
            # Reduce peak vram consumption with efficient selective log_softmax
            per_token_logps = selective_log_softmax(logits, labels)
            per_token_logps[~loss_mask] = 0
            reduce_logits[~loss_mask] = 0
            return per_token_logps, reduce_logits, loss_mask
        else:
            labels = labels.to(logits.device)
            loss_mask = loss_mask.to(logits.device)
            mean_logits = reduce_logits
            per_token_logps = selective_log_softmax(logits, labels)
            position_ids = sequence_parallel.real_position_ids
            total_per_token_logps, total_loss_mask = GatherLoss.apply(per_token_logps, loss_mask, 1, position_ids)
            total_mean_logits = sequence_parallel.gather(mean_logits, dim=1, position_ids=position_ids)
            if position_ids is not None and position_ids.min() == -1:
                _pos_mask = position_ids >= 0
                total_per_token_logps = total_per_token_logps[_pos_mask].contiguous()
                total_mean_logits = total_mean_logits[_pos_mask].contiguous()
                total_loss_mask = total_loss_mask[_pos_mask].contiguous()

            total_loss_mask = total_loss_mask.bool()
            total_per_token_logps = total_per_token_logps * (total_loss_mask)

            if total_per_token_logps.dim() == 1:
                total_per_token_logps = total_per_token_logps.unsqueeze(0)
                total_mean_logits = total_mean_logits.unsqueeze(0)
                total_loss_mask = total_loss_mask.unsqueeze(0)
            return total_per_token_logps, total_mean_logits, total_loss_mask

    @contextmanager
    def null_ref_context(self):
        """Context manager for handling null reference model (that is, peft adapter manipulation)."""
        with self.accelerator.unwrap_model(self.model).disable_adapter() if is_peft_model(
                self.model) and not self.ref_adapter_name else nullcontext():
            if self.ref_adapter_name:
                self.model.set_adapter(self.ref_adapter_name)
            yield
            if self.ref_adapter_name:
                self.model.set_adapter(self.model_adapter_name or 'default')
