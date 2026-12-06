# Copyright (c) ModelScope Contributors. All rights reserved.

from __future__ import annotations
import os
from typing import Any, Dict, List, Optional, Union

from transformers import PreTrainedModel
from twinkle import DeviceMesh, Platform, remote_class, remote_function
from twinkle.data_format import InputFeature, Trajectory
from twinkle.hub import HubOperation
from twinkle.model.transformers.transformers import TransformersModel as TwinkleTransformersModel
from twinkle.model.transformers.transformers import _default_adapter_name
from twinkle.processor import InputProcessor
from twinkle.utils import get_logger

logger = get_logger()

# Feature keys a sentence-transformers ``Transformer`` module consumes from the encoded batch.
# Everything else (labels, dataset-specific fields) is dropped before the ST forward.
_ST_FEATURE_KEYS = ("input_ids", "attention_mask", "token_type_ids", "position_ids")


@remote_class()
class SentenceTransformerModel(TwinkleTransformersModel):
    """Train a ``sentence-transformers`` model on twinkle's embedding pipeline.

    Why a dedicated class instead of the plain embedding task:
      - The HF embedding path (``task='embedding'``) keeps a causal-LM backbone, swaps ``lm_head``
        for identity, extracts per-token ``features`` and pools them in
        ``InputProcessor.postprocess_tensor_sp``. A ``SentenceTransformer`` is instead a *pipeline*
        of modules (``Transformer -> Pooling -> Normalize`` and optionally ``Router``/``Dense``) that
        already performs its own pooling and normalization, producing ``features['sentence_embedding']``
        of shape ``[B, D]``. Re-pooling it would be wrong, so this model bypasses the per-token pooling.
      - So the only thing that differs from the base transformers model is *model construction* and the
        *forward output* (write ``outputs['embeddings']`` directly). Optimizer / scheduler / loss /
        metric / step / grad-clip are inherited unchanged.

    Contract kept identical to the HF embedding path so the rest of the stack is reused verbatim:
      - the recipe wires the embedding ``InputProcessor`` (produces ``input_ids``/``attention_mask`` for
        the flattened anchor+positive+negative batch) and an embedding loss (e.g. ``InfoNCE``) via
        ``set_processor`` / ``set_loss``;
      - forward writes the L2-normalized ``outputs['embeddings']`` ``[B, D]`` that the loss reads.

    Scope: targets the standard (non-sequence-parallel, non-packed) embedding-training path, which is
    how sentence-transformers models are trained. Sequence parallel and padding-free packing are not
    composed with a whole-sentence pooling head, so they are explicitly rejected rather than silently
    mis-pooled.
    """

    def __init__(
        self,
        model_id: Optional[str] = None,
        *,
        config: Any = None,
        device_mesh: Optional[DeviceMesh] = None,
        mixed_precision: str = "bf16",
        strategy: str = "accelerate",
        ddp_config: Optional[Dict[str, Any]] = None,
        fsdp_config: Optional[Dict[str, Any]] = None,
        grad_scaler_config: Optional[Dict[str, Any]] = None,
        memory_efficient_init: bool = False,
        model_arch: Optional[Dict[str, Any]] = None,
        sentence_transformer_kwargs: Optional[Dict[str, Any]] = None,
        gradient_checkpointing: bool = True,
        gradient_checkpointing_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        self._reject_router_replay(kwargs)
        # Mirror TwinkleTransformersModel.__init__ plumbing, but build a SentenceTransformer instead of
        # an AutoModelFor* backbone. super(PreTrainedModel, self) intentionally skips PreTrainedModel's
        # config-requiring __init__ (same as the parent) and initializes the remaining mixins.
        os.environ["TOKENIZERS_PARALLELISM"] = "true"
        self._try_init_process_group()
        super(PreTrainedModel, self).__init__()
        self._default_tokenizer = None
        # @remote_class injects the global default mesh when the caller passes none.
        self.device_mesh = device_mesh
        self.mixed_precision = mixed_precision
        self._fsdp_config = dict(fsdp_config or {})
        self._ddp_config = ddp_config or {}
        self._memory_efficient_init = memory_efficient_init
        # The inherited _construct_default_optimizer_group reads this (same contract as the parent's
        # ctor arg); a sentence encoder accumulates per token like any causal-LM-shaped model.
        self._acc_strategy = kwargs.pop("acc_strategy", "token")
        # This __init__ mirrors the parent's plumbing but skips its __init__, so model_arch must be set
        # here too: _patch_frozen_towers reads self.model_arch on every add_adapter_to_model, and the
        # all-linear narrowing reads its language_model role. Same role normalization as the parent.
        self.model_arch = dict(model_arch or {})
        for _role in ('language_model', 'vision_tower', 'aligner'):
            _value = self.model_arch.get(_role)
            self.model_arch[_role] = [_value] if isinstance(_value, str) else list(_value or [])
        # This pipeline bypasses the causal-LM router replay hooks.
        self._router_replay_enabled = False
        self._router_replay_applied = False
        self._decide_strategy(strategy)
        self.grad_scaler_config = grad_scaler_config
        if model_id is not None:
            model_id = HubOperation.download_model(model_id)
        self.model_id = model_id
        self.tokenizer_id = kwargs.get("tokenizer_id", self.model_id)

        self.model = self._build_sentence_transformer(model_id, sentence_transformer_kwargs or {})
        # hf_config is read by the processor/loss for e.g. pad-token / dtype; expose the backbone's.
        self.hf_config = getattr(config, "name_or_path", None) and config or self._backbone_config()
        # The builder threads --gradient_checkpointing straight here; the old unconditional enable
        # made "false" a silently dead flag on this path (the flag fell into **kwargs) while the
        # multi-tenant subclass's positional call crashed against a no-arg method.
        if gradient_checkpointing:
            self._enable_gradient_checkpointing(gradient_checkpointing_kwargs)

        self.sp_strategy = None
        self._model_wrapped = False
        self.optimizer_group = {_default_adapter_name: self._construct_default_optimizer_group()}
        self.optimizer_group[_default_adapter_name].adapter_name = _default_adapter_name
        self.active_group = _default_adapter_name

    # --- construction helpers -------------------------------------------------

    @staticmethod
    def _reject_router_replay(kwargs: Dict[str, Any]) -> None:
        """Reject replay controls that the sentence-transformers forward does not implement."""
        enabled = kwargs.pop('enable_router_replay', False)
        mode = kwargs.pop('router_replay_mode', None)
        action = kwargs.pop('router_replay_action', None)
        if enabled or mode not in (None, 'disabled') or action is not None:
            raise ValueError('Routing replay is not implemented for the sentence-transformers pipeline; '
                             "use router_replay_mode='disabled' and enable_router_replay=False.")

    def _build_sentence_transformer(self, model_id: Optional[str], st_kwargs: Dict[str, Any]):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                "SentenceTransformerModel requires the `sentence-transformers` package. "
                "Install it with `pip install sentence-transformers`."
            ) from e
        if model_id is None:
            raise ValueError(
                "SentenceTransformerModel requires `model_id`; a sentence-transformers "
                "model is loaded via SentenceTransformer(model_id), not built from config."
            )
        st_kwargs.setdefault("trust_remote_code", True)
        return SentenceTransformer(model_id, **st_kwargs)

    def _first_module(self):
        """The leading ``Transformer`` module that owns the HF backbone (``auto_model``)."""
        return self.model[0]

    def _backbone_config(self):
        auto_model = getattr(self._first_module(), "auto_model", None)
        return getattr(auto_model, "config", None)

    def _enable_gradient_checkpointing(self, gradient_checkpointing_kwargs: Optional[Dict[str, Any]] = None):
        # SentenceTransformer has no top-level gradient_checkpointing_enable; drive the backbone.
        # Accepts the kwargs the multi-tenant subclass passes positionally, and forwards them the
        # way TransformersModel does (e.g. use_reentrant).
        auto_model = getattr(self._first_module(), "auto_model", None)
        if auto_model is not None and hasattr(auto_model, "gradient_checkpointing_enable"):
            auto_model.gradient_checkpointing_enable(**(gradient_checkpointing_kwargs or {}))

    def gradient_checkpointing_disable(self):
        """Symmetric with :meth:`_enable_gradient_checkpointing` -- a ``SentenceTransformer`` has no
        top-level toggle, so drive the backbone. The builder calls this for ``gradient_checkpointing=False``
        (twinkle enables it unconditionally at construction); a plain transformers build instead disables
        it on ``model.model`` directly, which here is the pipeline, not an HF backbone."""
        auto_model = getattr(self._first_module(), "auto_model", None)
        if auto_model is not None and hasattr(auto_model, "gradient_checkpointing_disable"):
            auto_model.gradient_checkpointing_disable()

    # --- forward --------------------------------------------------------------

    def _encode_sentence_embeddings(self, inputs: Dict[str, Any]):
        """Run the ST module pipeline and return ``[B, D]`` sentence embeddings.

        The ST ``Transformer`` module reads ``input_ids``/``attention_mask`` from the features dict and
        the pipeline writes ``sentence_embedding``; pooling + normalization happen inside ST.
        """
        if self.sp_strategy is not None:
            raise NotImplementedError(
                "SentenceTransformerModel does not support sequence parallelism: "
                "a whole-sentence pooling head cannot see a sequence shard."
            )
        position_ids = inputs.get("position_ids")
        if position_ids is not None and self._is_packed_position_ids(position_ids):
            raise NotImplementedError(
                "SentenceTransformerModel does not support padding-free packing: "
                "the pooling head expects one sequence per batch row."
            )
        features = {k: inputs[k] for k in _ST_FEATURE_KEYS if k in inputs}
        out_features = self.model(features)
        return out_features["sentence_embedding"]

    @staticmethod
    def _is_packed_position_ids(position_ids) -> bool:
        # Padding-free packing concatenates every sequence into a SINGLE [1, total] row whose position
        # ids restart at 0 per sequence, so only a single-row layout can be a packed one -- detect it by
        # an internal restart. A normal [B, T] batch (B > 1) is never packed: each row is one sequence
        # that legitimately starts at position 0, so scanning across rows would false-positive on that.
        if position_ids.dim() == 2:
            if position_ids.shape[0] != 1:
                return False
            flat = position_ids.squeeze(0)
        else:
            flat = position_ids
        return bool((flat[1:] == 0).any()) if flat.numel() > 1 else False

    def _prepare_forward(self, inputs, adapter_name):
        """Shared front half of forward/forward_only: wrap, encode inputs, split off labels."""
        optimizer_config = self.optimizer_group[adapter_name]
        self._lazy_wrap_model()
        if not inputs:
            raise ValueError("inputs empty, check your DataLoader outputs")
        if (isinstance(inputs, dict) and self._not_encoded(inputs)) or (
            isinstance(inputs, list) and self._not_encoded(inputs[0])
        ):
            assert optimizer_config.template is not None, (
                "Use set_template to add a template when trying to input `List[Trajectory]`"
            )
            if isinstance(inputs, dict):
                inputs = [inputs]
            inputs = optimizer_config.template.batch_encode(inputs)  # noqa
        processor: InputProcessor = optimizer_config.processor
        assert isinstance(processor, InputProcessor), "Set a correct `InputProcessor` before forwarding"
        inputs = processor(inputs, sp_strategy=self.sp_strategy, model=self.model, hf_config=self.hf_config)
        return optimizer_config, inputs

    def forward(self, *, inputs: Union[InputFeature, List[InputFeature], List[Trajectory]], **kwargs):
        self._reject_router_replay(kwargs)
        adapter_name = kwargs.pop("adapter_name", self._get_default_group())
        kwargs.pop("task", None)  # a sentence encoder is always the embedding task
        self.model.train()
        optimizer_config, inputs = self._prepare_forward(inputs, adapter_name)
        labels = inputs.pop("labels", None)
        optimizer_config.accumulate_metrics(True)

        embeddings = self._encode_sentence_embeddings(inputs)

        inputs["labels"] = labels
        outputs = {"embeddings": embeddings, "logits": None, "past_key_values": None}
        # Set the flag explicitly (the base does this in _finalize_forward_outputs): forward_only
        # now records last_forward_training=False, so a training forward after an interleaved eval
        # must reset it to True or calculate_loss would read the stale eval_status.
        optimizer_config.last_forward_training = True
        optimizer_config.train_status.inputs = inputs
        optimizer_config.train_status.outputs = outputs
        optimizer_config.train_status.forward_kwargs = kwargs
        optimizer_config.train_status.loss_value = outputs.get("aux_loss", 0)
        return {"embeddings": embeddings}

    @remote_function(dispatch="slice_dp", collect='tensor_dict')
    def forward_only(self, *, inputs: Union[InputFeature, List[InputFeature], List[Trajectory]], **kwargs):
        import torch

        self._reject_router_replay(kwargs)
        adapter_name = kwargs.pop("adapter_name", self._get_default_group())
        kwargs.pop("task", None)
        self.model.eval()
        optimizer_config, inputs = self._prepare_forward(inputs, adapter_name)
        labels = inputs.pop("labels", None)
        optimizer_config.accumulate_metrics(False)
        with torch.inference_mode():
            embeddings = self._encode_sentence_embeddings(inputs)
        # Record into eval_status so the final_eval calculate_loss/calculate_metric can read this
        # forward. The base TransformersModel fills eval_status in _finalize_forward_outputs, which
        # this override bypasses; without it calculate_loss hits empty inputs/outputs (defect87).
        # Keep labels: the embedding loss (InfoNCE) reads inputs['labels'] to locate each positive.
        inputs["labels"] = labels
        outputs = {"embeddings": embeddings, "logits": None, "past_key_values": None}
        optimizer_config.last_forward_training = False
        optimizer_config.eval_status.inputs = inputs
        optimizer_config.eval_status.outputs = outputs
        optimizer_config.eval_status.forward_kwargs = kwargs
        optimizer_config.eval_status.loss_value = outputs.get("aux_loss", 0)
        return {"embeddings": embeddings}

    def _forward_backward_single(self, *, inputs, loss_key, loss_weight, normalize_globally,
                                 sync_gradients, increment_step, **kwargs):
        self._reject_router_replay(kwargs)
        self._reject_micro_batching(kwargs)
        return super()._forward_backward_single(
            inputs=inputs, loss_key=loss_key, loss_weight=loss_weight,
            normalize_globally=normalize_globally, sync_gradients=sync_gradients,
            increment_step=increment_step, **kwargs)

    @staticmethod
    def _reject_micro_batching(kwargs: Dict[str, Any]) -> None:
        """Reject micro-batch options this pipeline cannot honor, instead of dropping them.

        ST runs the InputProcessor inside forward (_prepare_forward), so the base micro-batch
        planner would read input_ids before encoding exists (KeyError); a whole-sentence pooling
        head also cannot be split at sample level. The embedding task declares that in twinkle's
        registry (``micro_batchable=False``), so a supported recipe never passes these; a value
        that still arrives means the caller asked for micro-batching on purpose -- fail loudly
        rather than silently train a different batching than configured. Only non-default values
        are rejected: the recipe forwards its micro-batch options verbatim, defaults included.
        """
        enabled = {
            'micro_batch_size': kwargs.pop('micro_batch_size', None) is not None,
            'dynamic_batching': bool(kwargs.pop('dynamic_batching', False)),
            'max_tokens_per_micro_batch': kwargs.pop('max_tokens_per_micro_batch', None) is not None,
            'packing_algorithm': kwargs.pop('packing_algorithm', None) is not None,
            'micro_batch_order': kwargs.pop('micro_batch_order', 'none') != 'none',
        }
        requested = sorted(name for name, value in enabled.items() if value)
        if requested:
            raise ValueError(
                f'The sentence-transformers pipeline runs each dataloader batch as one forward and '
                f'cannot micro-batch; the following options were set: {requested}. The embedding '
                "task declares micro_batchable=False, so a supported recipe does not pass them; "
                'drop them at the call site.')

    # --- persistence ----------------------------------------------------------

    def save(self, name: Optional[str] = None, output_dir: Optional[str] = None, interval: int = 1, **kwargs):
        """Save in native sentence-transformers format (a directory loadable by ``SentenceTransformer``).

        Only the model is written (rank-0), matching how sentence-transformers checkpoints are consumed;
        optimizer/scheduler resume is out of scope for this encoder recipe.
        """
        adapter_name = kwargs.pop("adapter_name", self._get_default_group())
        optimizer_config = self.optimizer_group[adapter_name]
        if name is None:
            name = f"checkpoint-step-{optimizer_config.cur_step}"
        if output_dir is None:
            output_dir = "output"
        checkpoint_dir = os.path.join(output_dir, name)
        if interval and optimizer_config.cur_step % interval != 0:
            return checkpoint_dir
        if Platform.get_rank() <= 0:
            unwrap = getattr(self.strategy, "unwrap_model", None)
            st_model = unwrap(self.model) if callable(unwrap) else self.model
            # write_dir yields the real dir locally; a remote output_dir stages,
            # uploads and drops the staging copy.
            from swift.dev.utils.storage import write_dir

            with write_dir(checkpoint_dir) as local:
                self._save_merged_st(st_model, local)
            logger.info(f"Saved SentenceTransformer checkpoint to: {checkpoint_dir}")
        return checkpoint_dir

    def _save_merged_st(self, st_model, checkpoint_dir) -> None:
        """Write a checkpoint loadable by the official ``SentenceTransformer``.

        A LoRA-wrapped model carries ``.base_layer``/``lora_A``/``lora_B`` keys;
        ``SentenceTransformer.save`` would persist those verbatim and a later official reload
        mismatches every LoRA-targeted parameter (loads random weights -> collapsed embeddings).
        Merge the adapter into the *saved* weights only: while saving, every LoRA layer reports
        the state dict of its merged base layer, so the deliverable has plain merged keys while the
        live training model keeps its adapter for subsequent updates. Nothing is merged in place
        (a merge/subtract round trip is not exact in bf16) and the model is not copied as a whole:
        ``save`` runs between training steps, so a whole-model copy doubles the device memory. The
        cost is one merged base layer on CPU at a time. PEFT may wrap the whole pipeline
        (``st_model`` is a ``PeftModel``) or just the leading module's backbone.
        """
        import copy
        from contextlib import ExitStack, contextmanager

        import torch
        from peft import PeftModel
        from peft.tuners.lora.layer import LoraLayer

        @contextmanager
        def merged_lora_layer(layer):
            """Have one LoRA layer report ``<name>.weight`` as its merged base weight.

            The merged copy is built when the layer's state dict is asked for and dropped once it
            is written: holding every copy for the whole ``save`` would put a second full model on
            the CPU."""
            def state_dict(*args, destination=None, prefix="", keep_vars=False):
                merged = copy.deepcopy(layer).cpu()
                # PEFT's own merge math (scaling, fan_in_fan_out, every LoRA variant), on the copy only.
                merged.merge()
                return torch.nn.Module.state_dict(
                    merged.get_base_layer(), *args, destination=destination, prefix=prefix, keep_vars=keep_vars)

            layer.state_dict = state_dict
            try:
                yield
            finally:
                del layer.state_dict

        with ExitStack() as stack:
            for _, layer in st_model.named_modules():
                if isinstance(layer, LoraLayer):
                    stack.enter_context(merged_lora_layer(layer))
            pipeline = st_model.get_base_model() if isinstance(st_model, PeftModel) else st_model
            first_module = pipeline[0] if hasattr(pipeline, "__getitem__") else None
            backbone = getattr(first_module, "auto_model", None)
            if isinstance(backbone, PeftModel):
                # The leading module saves its backbone with ``save_pretrained``, which on a PeftModel
                # writes the adapter only; route it to the (merged-on-save) base model meanwhile.
                stack.callback(delattr, backbone, "save_pretrained")
                backbone.save_pretrained = backbone.get_base_model().save_pretrained
            pipeline.save(checkpoint_dir)
