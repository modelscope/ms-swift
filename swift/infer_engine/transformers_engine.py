# Copyright (c) ModelScope Contributors. All rights reserved.
import asyncio
import hashlib
import inspect
import json
import os
import pickle
import time
import torch
import torch.nn.functional as F
import transformers
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from packaging import version
from peft import PeftModel
from PIL import Image
from queue import Queue
from threading import RLock, Thread
from torch import nn
from tqdm import tqdm
from transformers import GenerationConfig, LogitsProcessorList
from transformers.utils import is_torch_npu_available
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional, Union

from swift.metrics import Metric
from swift.model import get_model_processor
from swift.template import Template
from swift.template.utils import StopWordsCriteria
from swift.tuners import Swift, SwiftModel
from swift.utils import get_last_valid_indices, patch_kernels, safe_snapshot_download, to_device
from .infer_engine import InferEngine
from .protocol import (ChatCompletionResponse, ChatCompletionResponseChoice, ChatCompletionResponseStreamChoice,
                       ChatCompletionStreamResponse, ChatMessage, DeltaMessage, EmbeddingResponse,
                       EmbeddingResponseData, InferRequest, RequestConfig, random_uuid)
from .utils import AdapterRequest, InferStreamer, LogitsStreamer, TokensIteratorStreamer, prepare_generation_config

_TRANSFORMERS_GE_5_2 = version.parse(transformers.__version__) >= version.parse('5.2.0')
_kernels_patched = False


class _GenerationConfig(GenerationConfig):

    def __repr__(self) -> str:
        parameters = inspect.signature(self.to_json_string).parameters
        kwargs = {}
        if 'ignore_metadata' in parameters:
            kwargs['ignore_metadata'] = True
        gen_kwargs = json.loads(self.to_json_string(**kwargs))
        gen_kwargs.pop('transformers_version', None)
        return f'GenerationConfig({gen_kwargs})'


class TransformersEngine(InferEngine):

    def __init__(
            self,
            model: Union[str, nn.Module],
            *,
            template: Optional[Template] = None,
            adapters: Optional[List[str]] = None,
            adapter_names: Optional[List[str]] = None,
            max_batch_size: int = 1,  # 0/1: no limit
            reranker_use_activation: bool = True,
            # model kwargs
            torch_dtype: Optional[torch.dtype] = None,
            model_type: Optional[str] = None,
            attn_impl: Optional[str] = None,
            experts_impl: Optional[str] = None,
            device_map: Optional[Union[str, Dict[str, Any]]] = None,
            task_type: Optional[str] = None,
            quantization_config=None,
            model_kwargs: Optional[Dict[str, Any]] = None,
            template_type: Optional[str] = None,
            # hub kwargs
            use_hf: Optional[bool] = None,
            revision: Optional[str] = None,
            hub_token: Optional[str] = None,
            **kwargs):
        if isinstance(adapters, str):
            adapters = [adapters]
        self.adapters = adapters or []
        self.max_batch_size = max_batch_size
        self.reranker_use_activation = reranker_use_activation

        self.torch_dtype = torch_dtype
        self.model_type = model_type
        self.attn_impl = attn_impl
        self.experts_impl = experts_impl
        self.device_map = device_map
        self.task_type = task_type
        self.quantization_config = quantization_config
        self.model_kwargs = model_kwargs

        self.use_hf = use_hf
        self.revision = revision
        self.hub_token = hub_token
        global _kernels_patched
        if _TRANSFORMERS_GE_5_2 and not _kernels_patched:
            if use_hf is not None and 'USE_HF' not in os.environ:
                os.environ['USE_HF'] = str(use_hf)
            patch_kernels()
            _kernels_patched = True
        if isinstance(model, str):
            self.model, processor = self._get_model_processor(model, **kwargs)
            template = self._get_template(processor, template_type=template_type)
        elif isinstance(model, nn.Module):
            self.model = model
            if template is None:
                raise ValueError('`template` is required when `model` is a nn.Module')
        super().__init__(template)
        if isinstance(adapter_names, str):
            adapter_names = [adapter_names]
        if adapter_names and len(adapter_names) != len(self.adapters):
            raise ValueError(f'The length of adapter_names ({len(adapter_names)}) must match the length of '
                             f'adapters ({len(self.adapters)})')
        for i, adapter in enumerate(self.adapters):
            adapter_name = None if adapter_names is None else adapter_names[i]
            self._add_adapter(
                safe_snapshot_download(adapter, use_hf=self.use_hf, hub_token=self.hub_token),
                adapter_name=adapter_name)
        self.engine = self.model  # dummy
        self.generation_config = getattr(self.model, 'generation_config', None)
        self._queue = Queue()
        self._task_pool = {}
        self._adapters_pool = {}
        self._adapter_lock = RLock()
        self._task_thread = None

    def _get_model_processor(self, model_id_or_path, **kwargs):
        return get_model_processor(
            model_id_or_path,
            torch_dtype=self.torch_dtype,
            model_type=self.model_type,
            use_hf=self.use_hf,
            hub_token=self.hub_token,
            revision=self.revision,
            device_map=self.device_map,
            quantization_config=self.quantization_config,
            attn_impl=self.attn_impl,
            experts_impl=self.experts_impl,
            task_type=self.task_type,
            model_kwargs=self.model_kwargs,
            **kwargs)

    def _start_infer_worker(self):
        self._task_thread = Thread(target=self._infer_worker, daemon=True)
        self._task_thread.start()

    def _fetch_infer_requests(self):
        while not self._queue.empty():
            infer_request, kwargs, queue = self._queue.get()
            info = hashlib.sha256(pickle.dumps((kwargs['request_config'], kwargs['adapter_request']))).hexdigest()
            if info not in self._task_pool:
                self._task_pool[info] = kwargs, []
            self._task_pool[info][1].append((infer_request, queue))
        if len(self._task_pool) == 0:
            return
        key, (kwargs, data) = next(iter(self._task_pool.items()))
        max_batch_size = self.max_batch_size
        if max_batch_size <= 0:
            max_batch_size = len(data)
        data, remain_data = data[:max_batch_size], data[max_batch_size:]
        if remain_data:
            self._task_pool[key] = kwargs, remain_data
        else:
            self._task_pool.pop(key)
        kwargs = kwargs.copy()
        kwargs['infer_requests'] = [d[0] for d in data]
        queue_list = [d[1] for d in data]
        return kwargs, queue_list

    def _infer_worker(self):
        while True:
            time.sleep(0.01)
            item = self._fetch_infer_requests()
            if item is not None:
                kwargs, queue_list = item
                request_config = kwargs['request_config']
                try:
                    res_list_or_gen = self._infer(**kwargs)
                    if request_config.stream:
                        finished = False
                        while not finished:
                            try:
                                res_list = next(res_list_or_gen)
                            except StopIteration:
                                finished = True
                                res_list = [None] * len(queue_list)
                            for (queue, loop), res in zip(queue_list, res_list):
                                # A missing chunk is not the end-of-stream sentinel.
                                if res is not None or finished:
                                    asyncio.run_coroutine_threadsafe(queue.put(res), loop)
                    else:
                        for (queue, loop), res in zip(queue_list, res_list_or_gen):
                            asyncio.run_coroutine_threadsafe(queue.put(res), loop)
                except Exception as e:
                    for queue, loop in queue_list:
                        asyncio.run_coroutine_threadsafe(queue.put(e), loop)

    def _add_adapter(self, adapter_path: str, adapter_name: Optional[str] = None) -> None:
        self.model = Swift.from_pretrained(self.model, adapter_path, adapter_name)
        if getattr(getattr(self, 'template', None), 'use_model', False):
            self.template.model = self.model
        # `decision` task_type: overlay a trained scoring_head shipped beside the adapter
        from swift.model.decision_head import maybe_load_trained_scoring_head
        maybe_load_trained_scoring_head(self.model, adapter_path)

    def _prepare_generation_config(self, request_config: RequestConfig) -> _GenerationConfig:
        generation_config = prepare_generation_config(self.generation_config, request_config, self.tokenizer)
        generation_config.return_dict_in_generate = True
        if request_config.logprobs:
            generation_config.output_logits = True
        generation_config.num_return_sequences = request_config.n
        return _GenerationConfig(**generation_config.to_dict())

    def _add_stop_words(self, generation_config: _GenerationConfig, request_config: RequestConfig) -> None:
        template_meta = self.template.template_meta
        stop_words = (request_config.stop or []) + template_meta.stop_words
        generation_config.stop_words = self._get_stop_words(stop_words)

    @staticmethod
    def preprocess_logits(batched_logits: Optional[List[torch.Tensor]], batched_generate_ids: torch.Tensor,
                          top_logprobs: Optional[int]):
        top_logprobs = top_logprobs or 1
        batch_size = batched_generate_ids.shape[0]
        if batched_logits is None:
            return None
        batched_logprobs = []
        for i in range(batch_size):
            logprobs_list = []
            generate_ids = batched_generate_ids[i]
            for j, logits in enumerate(batched_logits):
                token = generate_ids[j].item()
                logprobs = torch.log_softmax(logits[i], -1)
                tokens = [token] + logprobs.argsort(descending=True, dim=-1)[:top_logprobs].tolist()
                logprobs_list.append({token: logprobs[token].item() for token in tokens})
            batched_logprobs.append(logprobs_list)
        return batched_logprobs

    @staticmethod
    def _update_batched_logprobs(batched_logprobs: List[torch.Tensor], logits_streamer: Optional[LogitsStreamer],
                                 generate_ids: torch.Tensor, top_logprobs: int) -> None:
        seq_len = generate_ids.shape[1] - len(batched_logprobs[0])
        if logits_streamer is None or seq_len == 0:
            return

        res = []
        for i in range(seq_len):
            res.append(logits_streamer.queue.get())
        new_batched_logprobs = TransformersEngine.preprocess_logits(res, generate_ids[:, -seq_len:], top_logprobs)
        for logprobs, new_logprobs in zip(batched_logprobs, new_batched_logprobs):
            logprobs += new_logprobs

    def _infer_stream(self, inputs: Dict[str, Any], *, generation_config: GenerationConfig,
                      adapter_request: Optional[AdapterRequest], request_config: RequestConfig,
                      template_inputs) -> Iterator[List[Optional[ChatCompletionStreamResponse]]]:
        if generation_config.num_beams != 1:
            error_msg = 'Streaming generation does not support beam search.'
            raise ValueError(error_msg)
        streamer = TokensIteratorStreamer()
        generate_kwargs = {
            'generation_config': generation_config,
            'streamer': streamer,
            **inputs,
        }
        lock = getattr(self, '_adapter_lock', None)
        with nullcontext() if lock is None else lock:
            self._get_adapter_names(adapter_request)
        num_prompt_tokens = self._get_num_tokens(inputs)

        logits_streamer = None
        if generation_config.output_logits:
            logits_streamer = LogitsStreamer()
            generate_kwargs['logits_processor'] = LogitsProcessorList([logits_streamer])

        thread_error = None

        def _model_generate(**kwargs):
            nonlocal thread_error
            try:
                device = getattr(self.model, 'device', None)
                if is_torch_npu_available() and (isinstance(device, int) or getattr(device, 'type', None) == 'npu'):
                    torch.npu.set_device(device)
                with self._adapter_context(adapter_request):
                    self.template.generate(self.model, **kwargs)
            except Exception as exc:
                thread_error = exc
            finally:
                streamer.end()

        generate_kwargs = self.template.prepare_generate_kwargs(generate_kwargs, model=self.model)
        # Generation runs ahead in another thread; keep independent stop-word state.
        stream_stop_criteria = [
            StopWordsCriteria(criteria.tokenizer, criteria.stop_words, **criteria.tokenizer_kwargs)
            for criteria in generate_kwargs.get('stopping_criteria', []) if isinstance(criteria, StopWordsCriteria)
        ]
        eos_token_ids = generation_config.eos_token_id
        if isinstance(eos_token_ids, int):
            eos_token_ids = [eos_token_ids]
        eos_token_ids = set(eos_token_ids or [])
        thread = Thread(target=_model_generate, kwargs=generate_kwargs)
        batch_size = inputs['attention_mask'].shape[0]
        prompt_token_counts = [self._get_num_tokens(inputs, batch_idx=i) for i in range(batch_size)]
        thread.start()
        all_is_finished = False
        is_finished = [False] * batch_size
        infer_streamers = [InferStreamer(self.template, template_inputs=template_inputs[i]) for i in range(batch_size)]
        request_id_list = [f'chatcmpl-{random_uuid()}' for _ in range(batch_size)]
        token_idxs = [0] * batch_size

        raw_batched_generate_ids = None  # or torch.Tensor: [batch_size, seq_len]
        num_stream_input_tokens = 0
        batched_logprobs = [[] for _ in range(batch_size)]
        while not all_is_finished:
            try:
                batched_tokens = next(streamer)
                if raw_batched_generate_ids is None and batched_tokens.ndim == 2:
                    # HF first streams the prompt (or encoder-decoder start token).
                    num_stream_input_tokens = batched_tokens.shape[1]
                if batched_tokens.ndim == 1:
                    batched_tokens = batched_tokens[:, None]

                raw_batched_generate_ids = torch.concat(
                    [batched_tokens]
                    if raw_batched_generate_ids is None else [raw_batched_generate_ids, batched_tokens],
                    dim=1)
            except StopIteration:
                all_is_finished = True
                thread.join()
                if thread_error is not None:
                    raise thread_error

            batched_generate_ids = self.template.get_generate_ids(raw_batched_generate_ids, num_prompt_tokens)
            self._update_batched_logprobs(batched_logprobs, logits_streamer, batched_generate_ids,
                                          request_config.top_logprobs)
            new_token_ids = raw_batched_generate_ids[:, num_stream_input_tokens:]
            num_generated_tokens = new_token_ids.shape[1]
            stop_results = [criteria(new_token_ids, None) for criteria in stream_stop_criteria if num_generated_tokens]

            res = []
            for i in range(batched_generate_ids.shape[0]):
                if is_finished[i]:
                    res.append(None)
                    continue
                generate_ids = batched_generate_ids[i]
                eos_finished = num_generated_tokens > 0 and new_token_ids[i, -1].item() in eos_token_ids
                stop_finished = eos_finished or any(stopped[i] for stopped in stop_results)
                is_finished[i] = all_is_finished or stop_finished

                # ignore pad_token
                masks = generate_ids != self.tokenizer.pad_token_id
                if eos_finished:
                    # A terminating EOS still counts as a generated token when EOS == PAD.
                    masks[-1] = True
                generate_ids = generate_ids[masks].tolist()
                logprobs_list = None
                if batched_logprobs[i]:
                    logprobs_list = [logprobs for m, logprobs in zip(masks, batched_logprobs[i]) if m.item()]

                delta_text = infer_streamers[i].get_printable_text(generate_ids, is_finished[i])
                if not delta_text and not is_finished[i]:
                    res.append(None)
                    continue
                logprobs = self._get_logprobs(logprobs_list, generate_ids[token_idxs[i]:], request_config.top_logprobs)
                token_idxs[i] = len(generate_ids)

                usage_info = self._get_usage_info(prompt_token_counts[i], num_generated_tokens)
                toolcall = None
                if is_finished[i]:
                    toolcall = self._get_toolcall(
                        self.template.decode_generate_ids(generate_ids, template_inputs=template_inputs[i]),
                        template_inputs=template_inputs[i])
                finish_reason = self._get_finish_reason(generation_config.max_new_tokens, usage_info.completion_tokens,
                                                        is_finished[i])
                if stop_finished:
                    finish_reason = 'stop'

                choices = [
                    ChatCompletionResponseStreamChoice(
                        index=0,
                        delta=DeltaMessage(role='assistant', content=delta_text, tool_calls=toolcall),
                        finish_reason=finish_reason,
                        logprobs=logprobs)
                ]
                res.append(
                    ChatCompletionStreamResponse(
                        model=self.model_name, choices=choices, usage=usage_info, id=request_id_list[i]))
            if any(res):
                yield res

    def _get_adapter_names(self, adapter_request: Optional[AdapterRequest]) -> Optional[List[str]]:
        if adapter_request is None:
            if self._adapters_pool:
                return ['__base__']
            return
        adapter_name = adapter_request.name
        if adapter_name not in self._adapters_pool:
            self._add_adapter(adapter_request.path, adapter_name)
            self._adapters_pool[adapter_name] = adapter_request
        return [adapter_name]

    @contextmanager
    def _adapter_context(self, adapter_request: Optional[AdapterRequest]):
        lock = getattr(self, '_adapter_lock', None)
        with nullcontext() if lock is None else lock:
            adapter_names = self._get_adapter_names(adapter_request)
            if adapter_names is None:
                yield
                return

            model = self.model
            target_adapter = None if adapter_names[0] == '__base__' else adapter_names[0]

            if isinstance(model, SwiftModel):
                prev_adapters = list(model.active_adapters)
                target_adapters = [] if target_adapter is None else [target_adapter]
                changed = set(prev_adapters) != set(target_adapters)
                if changed:
                    model.set_active_adapters(target_adapters)
                try:
                    yield
                finally:
                    if changed:
                        model.set_active_adapters(prev_adapters)
                return

            if isinstance(model, PeftModel):
                if target_adapter is None:
                    if getattr(model, '_adapters_disabled', False):
                        yield
                    else:
                        with model.disable_adapter():
                            yield
                    return

                prev_adapter = getattr(model, 'active_adapter', None)
                prev_adapters = list(getattr(model, 'active_adapters', ()))
                was_disabled = getattr(model, '_adapters_disabled', False)
                if not was_disabled and hasattr(model, 'get_model_status'):
                    try:
                        was_disabled = model.get_model_status().enabled is False
                    except Exception:
                        pass

                adapter_changed = prev_adapters != [target_adapter] or prev_adapter != target_adapter
                if was_disabled:
                    if hasattr(model, 'enable_adapter_layers'):
                        model.enable_adapter_layers()
                    if hasattr(model, '_adapters_disabled'):
                        model._adapters_disabled = False
                if adapter_changed:
                    model.set_adapter(target_adapter)
                try:
                    yield
                finally:
                    if adapter_changed:
                        if len(prev_adapters) > 1 and hasattr(model.base_model, 'set_adapter'):
                            model.base_model.set_adapter(prev_adapters)
                            if prev_adapter is not None:
                                model.active_adapter = prev_adapter
                        elif isinstance(prev_adapter, str) and prev_adapter in getattr(model, 'peft_config', {}):
                            model.set_adapter(prev_adapter)
                    if was_disabled:
                        if hasattr(model, 'disable_adapter_layers'):
                            model.disable_adapter_layers()
                        if hasattr(model, '_adapters_disabled'):
                            model._adapters_disabled = True
                return

            if target_adapter is None:
                if hasattr(model, 'disable_adapter'):
                    with model.disable_adapter():
                        yield
                elif hasattr(model, 'disable_adapters') and hasattr(model, 'enable_adapters'):
                    model.disable_adapters()
                    try:
                        yield
                    finally:
                        model.enable_adapters()
                else:
                    yield
                return

            if hasattr(model, 'set_adapter'):
                prev_adapter = getattr(model, 'active_adapter', None)
                adapter_changed = prev_adapter != target_adapter
                if adapter_changed:
                    model.set_adapter(target_adapter)
                try:
                    yield
                finally:
                    if adapter_changed and prev_adapter is not None:
                        model.set_adapter(prev_adapter)
                return

            yield

    def _infer_forward(self, inputs: Dict[str, Any], adapter_request: Optional[AdapterRequest],
                       request_config: RequestConfig, **kwargs):
        top_logprobs = request_config.top_logprobs or 20
        inputs.pop('labels', None)
        with self._adapter_context(adapter_request):
            output = self.model(**inputs)
        if hasattr(output, 'logits'):
            logits = output.logits
        elif 'last_hidden_state' in output:
            # embeddings
            logits = output['last_hidden_state']
        else:
            raise NotImplementedError('Only support `logits` or `hidden_state` in output.')
        task_type = self.template.task_type
        if task_type == 'seq_cls':
            preds, logprobs = self.template.decode_seq_cls(logits, top_logprobs)
        elif task_type == 'prm':
            preds = self.template.decode_prm(inputs['input_ids'], logits)
            logprobs = [None] * len(preds)
        elif task_type == 'embedding':
            preds = logits
            logprobs = [None] * len(preds)
        elif task_type in ('reranker', 'generative_reranker'):
            if task_type == 'generative_reranker':
                attention_mask = inputs.get('attention_mask')
                last_valid_indices = -1 if attention_mask is None else get_last_valid_indices(attention_mask)
                batch_indices = torch.arange(logits.shape[0], device=logits.device)
                logits = logits[batch_indices, last_valid_indices]
            preds = logits.float()
            if self.reranker_use_activation:
                preds = F.sigmoid(preds)
            preds = preds.tolist()
            logprobs = [None] * len(preds)
        elif task_type == 'decision':
            preds, logprobs = self.template._decode_decision(output, top_logprobs)
        else:
            raise ValueError(f'Unsupported task_type: {task_type}')

        res = []
        for i, pred in enumerate(preds):
            usage_info = self._get_usage_info(self._get_num_tokens(inputs, batch_idx=i), 1)
            if task_type == 'embedding':
                res.append(
                    EmbeddingResponse(
                        model=self.model_name, usage=usage_info, data=[EmbeddingResponseData(embedding=pred.tolist())]))
            else:
                choices = [
                    ChatCompletionResponseChoice(
                        index=0,
                        message=ChatMessage(role='assistant', content=pred, tool_calls=None),
                        finish_reason='stop',
                        logprobs=logprobs[i])
                ]
                res.append(ChatCompletionResponse(model=self.model_name, choices=choices, usage=usage_info))
        return res

    def _infer_full(self, inputs: Dict[str, Any], *, generation_config: GenerationConfig,
                    adapter_request: Optional[AdapterRequest], request_config: RequestConfig,
                    template_inputs) -> List[ChatCompletionResponse]:
        # bos_token TODO: encoder-decoder
        generate_kwargs = {'generation_config': generation_config, **inputs}
        num_prompt_tokens = self._get_num_tokens(inputs)
        with self._adapter_context(adapter_request):
            generate_kwargs = self.template.prepare_generate_kwargs(generate_kwargs, model=self.model)
            output = dict(self.template.generate(self.model, **generate_kwargs))
        output.pop('past_key_values', None)
        output.pop('cache', None)
        batched_generate_ids = output['sequences']
        batched_generate_ids = self.template.get_generate_ids(batched_generate_ids, num_prompt_tokens)
        self.template.debug_logger({'generate_ids': batched_generate_ids})  # debug
        batched_logprobs = self.preprocess_logits(
            output.get('logits'), batched_generate_ids, request_config.top_logprobs)

        res = []
        num_return_sequences = generation_config.num_return_sequences
        for i in range(inputs['attention_mask'].shape[0]):
            choices = []
            usage_info = self._get_usage_info(self._get_num_tokens(inputs, batch_idx=i), 0)
            for j in range(num_return_sequences):
                batched_index = i * num_return_sequences + j
                generate_ids = batched_generate_ids[batched_index]

                # ignore pad_token
                masks = generate_ids != self.tokenizer.pad_token_id
                generate_ids = generate_ids[masks].tolist()
                logprobs_list = None
                if batched_logprobs is not None:
                    logprobs_list = [
                        logprobs for m, logprobs in zip(masks, batched_logprobs[batched_index]) if m.item()
                    ]

                logprobs = self._get_logprobs(logprobs_list, generate_ids, request_config.top_logprobs)
                usage_info = self._update_usage_info(usage_info, len(generate_ids))
                response = self.template.decode_generate_ids(generate_ids, template_inputs=template_inputs[i])
                finish_reason = self._get_finish_reason(generation_config.max_new_tokens, len(generate_ids), True)
                toolcall = self._get_toolcall(response, template_inputs=template_inputs[i])
                token_ids = generate_ids if request_config.return_details else None
                choices.append(
                    ChatCompletionResponseChoice(
                        index=j,
                        message=ChatMessage(role='assistant', content=response, tool_calls=toolcall),
                        finish_reason=finish_reason,
                        logprobs=logprobs,
                        token_ids=token_ids))
            prompt_token_ids = None
            images_size = None
            if request_config.return_details:
                if 'input_ids' in inputs:
                    non_pad_indices = (inputs['input_ids'][i] != self.tokenizer.pad_token_id).nonzero()
                    if non_pad_indices.numel() > 0:
                        idx = non_pad_indices.min().item()
                        prompt_token_ids = inputs['input_ids'][i][idx:].tolist()
                if all(isinstance(image, Image.Image) for image in template_inputs[i].images):
                    images_size = [image.size for image in template_inputs[i].images]
            res.append(
                ChatCompletionResponse(
                    model=self.model_name,
                    choices=choices,
                    usage=usage_info,
                    prompt_token_ids=prompt_token_ids,
                    images_size=images_size))
        return res

    async def infer_async(
        self,
        infer_request: InferRequest,
        request_config: Optional[RequestConfig] = None,
        *,
        adapter_request: Optional[AdapterRequest] = None,
        pre_infer_hook=None,
    ) -> Union[ChatCompletionResponse, AsyncIterator[ChatCompletionStreamResponse]]:
        if request_config is None:
            request_config = RequestConfig()
        queue = asyncio.Queue()
        self._queue.put((infer_request, {
            'request_config': request_config,
            'adapter_request': adapter_request,
            'pre_infer_hook': pre_infer_hook
        }, (queue, asyncio.get_running_loop())))
        await asyncio.sleep(0)
        if self._task_thread is None:
            self._start_infer_worker()
        if request_config.stream:

            async def _gen_wrapper():
                while True:
                    item = await queue.get()
                    await asyncio.sleep(0)
                    if item is None:
                        break
                    if isinstance(item, Exception):
                        raise item
                    yield item
                    choices = getattr(item, 'choices', None)
                    if choices and all(choice.finish_reason is not None for choice in choices):
                        break

            return _gen_wrapper()
        else:
            item = await queue.get()
            if isinstance(item, Exception):
                raise item
            return item

    # Ensure `template._post_encode` has no gradient.
    @torch.inference_mode()
    def _infer(
        self,
        infer_requests: List[InferRequest],
        request_config: RequestConfig,
        *,
        adapter_request: Optional[AdapterRequest] = None,
        pre_infer_hook=None,
    ) -> Union[List[ChatCompletionResponse], Iterator[List[Optional[ChatCompletionStreamResponse]]]]:
        self.model.eval()
        request_config = deepcopy(request_config)
        if self.template.use_model:
            self.template.model = self.model

        if self.model_info.task_type == 'causal_lm':
            self.template.set_mode('transformers')

        batched_inputs, error_list = self._batch_encode(infer_requests, strict=getattr(self, 'strict', True))
        if len(batched_inputs) > 0:
            template_inputs = [inputs.pop('template_inputs') for inputs in batched_inputs]
            inputs = to_device(self.template.data_collator(batched_inputs), self.model.device)
            self.template.debug_logger(inputs)  # debug
            if self.model_meta.is_multimodal:
                with self._adapter_context(adapter_request):
                    _, inputs = self.template.pre_forward_hook(self.model, None, inputs)
            if self.model_info.task_type == 'causal_lm':
                self.set_default_max_tokens(request_config, inputs)
                generation_config = self._prepare_generation_config(request_config)
                self._add_stop_words(generation_config, request_config)
            else:
                generation_config = request_config

            kwargs = {
                'inputs': inputs,
                'generation_config': generation_config,
                'adapter_request': adapter_request,
                'request_config': request_config,
                'template_inputs': template_inputs,
            }
            if pre_infer_hook:
                kwargs = pre_infer_hook(kwargs)
        else:
            kwargs = {}
        if request_config.stream:

            def _gen_wrapper():
                if len(kwargs) > 0:
                    for res in self._infer_stream(**kwargs):
                        yield self._add_error_list(res, error_list)
                else:
                    yield self._add_error_list([], error_list)

            return _gen_wrapper()
        else:
            if len(kwargs) > 0:
                infer_func = self._infer_forward if self.template.task_type in {
                    'seq_cls', 'prm', 'embedding', 'reranker', 'generative_reranker', 'decision'
                } else self._infer_full
                res = infer_func(**kwargs)
            else:
                res = []
            return self._add_error_list(res, error_list)

    def infer(
        self,
        infer_requests: List[InferRequest],
        request_config: Optional[RequestConfig] = None,
        metrics: Optional[List[Metric]] = None,
        *,
        use_tqdm: Optional[bool] = None,
        adapter_request: Optional[AdapterRequest] = None
    ) -> List[Union[ChatCompletionResponse, Iterator[ChatCompletionStreamResponse]]]:
        if request_config is None:
            request_config = RequestConfig()
        if request_config.stream:
            return super().infer(
                infer_requests, request_config, metrics, use_tqdm=use_tqdm, adapter_request=adapter_request)
        # Has higher stability than calling super().infer
        if use_tqdm is None:
            use_tqdm = not request_config.stream and len(infer_requests) > 1
        prog_bar = tqdm(total=len(infer_requests), dynamic_ncols=True, disable=not use_tqdm)
        # If self.max_batch_size <= 0, then process all infer_requests at once.
        max_batch_size = self.max_batch_size
        if max_batch_size <= 0:
            max_batch_size = len(infer_requests)
        res = []
        i = 0
        while i < len(infer_requests):
            infer_requests_samples = infer_requests[i:i + max_batch_size]
            res += self._infer(infer_requests_samples, request_config, adapter_request=adapter_request)
            i += max_batch_size
            prog_bar.update(len(infer_requests_samples))
        prog_bar.close()
        self._update_metrics(res, metrics)
        return res
