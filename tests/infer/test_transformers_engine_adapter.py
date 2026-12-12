# Copyright (c) ModelScope Contributors. All rights reserved.
import sys
import tempfile
import torch
import torch.nn as nn
import unittest
from contextlib import ExitStack, contextmanager
from peft import LoraConfig, TaskType, get_peft_model
from threading import RLock, Thread
from transformers import GenerationConfig, PretrainedConfig
from types import SimpleNamespace
from unittest.mock import patch

from swift.infer_engine import AdapterRequest, InferRequest, RequestConfig, TransformersEngine
from swift.tuners import AdapterConfig, Swift


@contextmanager
def _guard_incompatible_torchao():
    """Avoid PEFT's torchao version check breaking plain nn.Linear tests when an older torchao is pre-installed."""
    try:
        from peft import import_utils as peft_import_utils
        from peft.tuners.lora import torchao as peft_lora_torchao  # noqa: F401
    except ImportError:
        yield
        return
    try:
        peft_import_utils.is_torchao_available()
    except ImportError:
        with ExitStack() as stack:
            for name, module in list(sys.modules.items()):
                if name.startswith('peft') and hasattr(module, 'is_torchao_available'):
                    stack.enter_context(patch.object(module, 'is_torchao_available', return_value=False))
            yield
    else:
        yield


class _DummyVLM(nn.Module):

    def __init__(self):
        super().__init__()
        self.config = PretrainedConfig(return_dict=True, model_type='dummy_vlm')
        self.generation_config = GenerationConfig()
        self.vision_qkv = nn.Linear(8, 8, bias=False)
        self.lm_proj = nn.Linear(8, 8, bias=False)
        with torch.no_grad():
            nn.init.eye_(self.vision_qkv.weight)
            nn.init.eye_(self.lm_proj.weight)
            self.lm_proj.weight[1] *= 2.0
        self.observer = None

    @property
    def device(self):
        return self.lm_proj.weight.device

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        return {'input_ids': input_ids, **kwargs}

    def forward(self, input_ids=None, attention_mask=None, pixel_values=None, inputs_embeds=None, **kwargs):
        if self.observer is not None:
            self.observer()
        if inputs_embeds is not None:
            hidden = inputs_embeds
        else:
            batch_size = input_ids.shape[0]
            if pixel_values is not None:
                # Packed 2D vision patches (num_patches, hidden_dim), independent of batch_size.
                vision_hidden = self.vision_qkv(pixel_values)
                hidden = vision_hidden.mean(dim=0, keepdim=True).expand(batch_size, -1)
            else:
                hidden = torch.ones((batch_size, 8), dtype=torch.float32)
        return SimpleNamespace(logits=self.lm_proj(hidden))

    def generate(self, input_ids, generation_config, attention_mask=None, pixel_values=None, streamer=None, **kwargs):
        num_return_sequences = getattr(generation_config, 'num_return_sequences', 1)
        expanded = input_ids.repeat_interleave(num_return_sequences, dim=0)
        tokens = []
        try:
            if streamer is not None:
                streamer.put(expanded)
            for _ in range(getattr(generation_config, 'max_new_tokens', 1)):
                logits = self.forward(
                    input_ids=expanded, attention_mask=attention_mask, pixel_values=pixel_values).logits
                next_tok = logits.argmax(dim=-1, keepdim=True)
                tokens.append(next_tok)
                if streamer is not None:
                    streamer.put(next_tok.squeeze(-1))
        finally:
            if streamer is not None:
                streamer.end()
        return {'sequences': torch.cat([expanded, *tokens], dim=1)}


def _set_peft_lora_weights(peft_model, adapter_name: str, primary_idx: int, vision_tag_idx: int):
    with torch.no_grad():
        vision_layer = peft_model.base_model.model.vision_qkv
        vision_layer.lora_A[adapter_name].weight.fill_(0.25)
        vision_layer.lora_B[adapter_name].weight.zero_()
        vision_layer.lora_B[adapter_name].weight[primary_idx].fill_(1.0)
        vision_layer.lora_B[adapter_name].weight[vision_tag_idx].fill_(0.5)

        lm_layer = peft_model.base_model.model.lm_proj
        lm_layer.lora_A[adapter_name].weight.fill_(0.25)
        lm_layer.lora_B[adapter_name].weight.zero_()
        lm_layer.lora_B[adapter_name].weight[primary_idx].fill_(0.5)


def _build_peft_vlm():
    base = _DummyVLM()
    cfg = LoraConfig(r=2, lora_alpha=2, target_modules=['vision_qkv', 'lm_proj'], task_type=TaskType.CAUSAL_LM)
    model = get_peft_model(base, cfg, adapter_name='a1')
    model.add_adapter('a2', cfg)
    _set_peft_lora_weights(model, 'a1', primary_idx=3, vision_tag_idx=4)
    _set_peft_lora_weights(model, 'a2', primary_idx=6, vision_tag_idx=7)
    model.set_adapter('a1')
    model.eval()
    return model


def _build_engine(model, *, task_type='causal_lm', preloaded_pool=True, thread_errors=None, is_multimodal=False):
    engine = object.__new__(TransformersEngine)
    engine.model = model
    engine.engine = model
    engine.model_name = 'dummy-vlm'
    engine.max_model_len = 64
    engine.max_tokens_offset = 0
    engine.generation_config = GenerationConfig()
    engine.processor = SimpleNamespace(pad_token_id=0, eos_token_id=99)
    engine.model_info = SimpleNamespace(task_type=task_type)
    engine.model_meta = SimpleNamespace(is_multimodal=is_multimodal)
    engine._adapter_lock = RLock()
    if preloaded_pool:
        engine._adapters_pool = {
            'a1': AdapterRequest('a1', '/unused/a1'),
            'a2': AdapterRequest('a2', '/unused/a2'),
        }
    else:
        engine._adapters_pool = {}

    def _template_generate(m, *args, **kwargs):
        try:
            return m.generate(*args, **kwargs)
        except Exception as exc:
            if thread_errors is not None:
                thread_errors.append(exc)
            raise

    def _pre_forward_hook(m, args, kwargs):
        pixel_values = kwargs.pop('pixel_values', None)
        if pixel_values is not None:
            base = m.base_model.model if hasattr(m, 'base_model') else m
            vision_hidden = base.vision_qkv(pixel_values)
            batch_size = kwargs['input_ids'].shape[0]
            kwargs['inputs_embeds'] = vision_hidden.mean(dim=0, keepdim=True).expand(batch_size, -1)
        return args, kwargs

    engine.template = SimpleNamespace(
        use_model=False,
        tokenizer=SimpleNamespace(
            pad_token_id=0,
            eos_token_id=99,
            decode=lambda ids, **kw: ','.join(str(i) for i in (ids if isinstance(ids, list) else [ids])),
        ),
        template_meta=SimpleNamespace(stop_words=[]),
        agent_template=SimpleNamespace(get_toolcall=lambda text: None),
        set_mode=lambda mode: None,
        encode=lambda req, return_template_inputs=True: {
            'input_ids': torch.tensor([1, 2]),
            'attention_mask': torch.tensor([1, 1]),
            'pixel_values': torch.ones((12, 8)),
            'template_inputs': SimpleNamespace(images=[]),
        },
        data_collator=lambda items: {
            'input_ids': torch.stack([it['input_ids'] for it in items], dim=0),
            'attention_mask': torch.stack([it['attention_mask'] for it in items], dim=0),
            'pixel_values': items[0]['pixel_values'],
        },
        pre_forward_hook=_pre_forward_hook,
        prepare_generate_kwargs=lambda kwargs, **kw: kwargs,
        generate=_template_generate,
        get_generate_ids=lambda ids, length: ids[:, length:],
        decode_generate_ids=lambda ids, **kw: ''.join(str(i) for i in ids),
        debug_logger=lambda data: None,
        task_type=task_type,
    )
    return engine


class TestTransformersEngineAdapterContext(unittest.TestCase):

    def setUp(self):
        ctx = _guard_incompatible_torchao()
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)

    def test_vlm_packed_patches_full_generation_adapters_and_base(self):
        model = _build_peft_vlm()
        engine = _build_engine(model)
        a1 = engine._adapters_pool['a1']
        a2 = engine._adapters_pool['a2']
        inputs = {
            'input_ids': torch.tensor([[1, 2]]),
            'attention_mask': torch.tensor([[1, 1]]),
            'pixel_values': torch.ones((12, 8)),
        }
        for num_return_sequences in (1, 2):
            gen_cfg = GenerationConfig(
                max_new_tokens=2, num_return_sequences=num_return_sequences, do_sample=num_return_sequences > 1)
            for adapter_req, expected_text in ((a1, '33'), (a2, '66'), (None, '11')):
                with self.subTest(n=num_return_sequences, adapter=getattr(adapter_req, 'name', None)):
                    responses = engine._infer_full(
                        inputs,
                        generation_config=gen_cfg,
                        adapter_request=adapter_req,
                        request_config=RequestConfig(n=num_return_sequences),
                        template_inputs=[SimpleNamespace(images=[])])
                    self.assertEqual(len(responses), 1)
                    self.assertEqual(len(responses[0].choices), num_return_sequences)
                    self.assertTrue(all(c.message.content == expected_text for c in responses[0].choices))
                    self.assertEqual(model.active_adapter, 'a1')
                    self.assertFalse(getattr(model, '_adapters_disabled', False))

    def test_multi_item_batch_full_generation_text_and_vlm(self):
        model = _build_peft_vlm()
        engine = _build_engine(model)
        a1 = engine._adapters_pool['a1']
        a2 = engine._adapters_pool['a2']
        text_inputs = {
            'input_ids': torch.tensor([[1, 2], [2, 3]]),
            'attention_mask': torch.tensor([[1, 1], [1, 1]]),
        }
        vlm_inputs = {**text_inputs, 'pixel_values': torch.ones((12, 8))}
        gen_cfg = GenerationConfig(max_new_tokens=2, num_return_sequences=2, do_sample=True)
        for label, batch_inputs in (('text', text_inputs), ('vlm', vlm_inputs)):
            for adapter_req, expected_text in ((a1, '33'), (a2, '66'), (None, '11')):
                with self.subTest(mode=label, adapter=getattr(adapter_req, 'name', None)):
                    responses = engine._infer_full(
                        batch_inputs,
                        generation_config=gen_cfg,
                        adapter_request=adapter_req,
                        request_config=RequestConfig(n=2),
                        template_inputs=[SimpleNamespace(images=[]),
                                         SimpleNamespace(images=[])])
                    self.assertEqual(len(responses), 2)
                    for resp in responses:
                        self.assertEqual([c.message.content for c in resp.choices], [expected_text, expected_text])
                    self.assertEqual(model.active_adapter, 'a1')

    def test_infer_forward_vlm_and_batch_numerical_parity(self):
        model = _build_peft_vlm()
        engine = _build_engine(model, task_type='embedding')
        a1 = engine._adapters_pool['a1']
        a2 = engine._adapters_pool['a2']
        inputs_b1 = {
            'input_ids': torch.tensor([[1, 2]]),
            'attention_mask': torch.tensor([[1, 1]]),
            'pixel_values': torch.ones((12, 8)),
        }
        inputs_b2 = {
            'input_ids': torch.tensor([[1, 2], [3, 4]]),
            'attention_mask': torch.tensor([[1, 1], [1, 1]]),
            'pixel_values': torch.ones((12, 8)),
        }

        with torch.inference_mode():
            model.set_adapter('a1')
            expected_a1 = model(**inputs_b1).logits[0].tolist()
            model.set_adapter('a2')
            expected_a2 = model(**inputs_b1).logits[0].tolist()
            with model.disable_adapter():
                expected_base = model(**inputs_b1).logits[0].tolist()
            model.set_adapter('a1')

        # Ensure vision LoRA weights themselves distinguish a1, a2, and base.
        self.assertNotEqual(expected_a1, expected_base)
        self.assertNotEqual(expected_a2, expected_base)
        self.assertNotEqual(expected_a1, expected_a2)
        self.assertGreater(expected_a1[4], expected_base[4])
        self.assertGreater(expected_a2[7], expected_base[7])

        for batch_size, batch_inputs in ((1, inputs_b1), (2, inputs_b2)):
            for adapter_req, expected_vec in ((a1, expected_a1), (a2, expected_a2), (None, expected_base)):
                with self.subTest(batch_size=batch_size, adapter=getattr(adapter_req, 'name', None)):
                    responses = engine._infer_forward(
                        dict(batch_inputs), adapter_request=adapter_req, request_config=RequestConfig())
                    self.assertEqual(len(responses), batch_size)
                    for resp in responses:
                        self.assertTrue(
                            torch.allclose(torch.tensor(resp.data[0].embedding), torch.tensor(expected_vec)))
                    self.assertEqual(model.active_adapter, 'a1')
                    self.assertFalse(getattr(model, '_adapters_disabled', False))

    def test_infer_stream_vlm_and_batch_adapter_binding_and_restoration(self):
        thread_errors = []
        model = _build_peft_vlm()
        engine = _build_engine(model, thread_errors=thread_errors)
        a1 = engine._adapters_pool['a1']
        a2 = engine._adapters_pool['a2']
        observed = []
        model.base_model.model.observer = lambda: observed.append(
            (model.active_adapter, getattr(model, '_adapters_disabled', False)))

        inputs = {
            'input_ids': torch.tensor([[1, 2], [3, 4]]),
            'attention_mask': torch.tensor([[1, 1], [1, 1]]),
            'pixel_values': torch.ones((12, 8)),
        }
        gen_cfg = GenerationConfig(max_new_tokens=3, num_beams=1, num_return_sequences=1, output_logits=False)
        for adapter_req, expected_text, expected_state in (
            (a1, '333', ('a1', False)),
            (a2, '666', ('a2', False)),
            (None, '111', ('a1', True)),
        ):
            observed.clear()
            thread_errors.clear()
            with self.subTest(adapter=getattr(adapter_req, 'name', None)):
                chunks = list(
                    engine._infer_stream(
                        inputs,
                        generation_config=gen_cfg,
                        adapter_request=adapter_req,
                        request_config=RequestConfig(stream=True),
                        template_inputs=[SimpleNamespace(images=[]),
                                         SimpleNamespace(images=[])]))
                self.assertEqual(thread_errors, [])
                self.assertEqual(observed, [expected_state] * 3)
                for idx in range(2):
                    text = ''.join(c[idx].choices[0].delta.content for c in chunks if c[idx] is not None)
                    self.assertEqual(text, expected_text)
                self.assertEqual(model.active_adapter, 'a1')
                self.assertFalse(getattr(model, '_adapters_disabled', False))

    def test_dynamic_adapter_loading_from_disk_and_restoration_on_error(self):
        ref_model = _build_peft_vlm()
        inputs = {
            'input_ids': torch.tensor([[1, 2]]),
            'attention_mask': torch.tensor([[1, 1]]),
            'pixel_values': torch.ones((12, 8)),
        }
        with torch.inference_mode():
            ref_model.set_adapter('a1')
            expected_a1 = ref_model(**inputs).logits[0].tolist()
            ref_model.set_adapter('a2')
            expected_a2 = ref_model(**inputs).logits[0].tolist()
            with ref_model.disable_adapter():
                expected_base = ref_model(**inputs).logits[0].tolist()

        with tempfile.TemporaryDirectory() as tmpdir:
            dir_a1 = f'{tmpdir}/a1'
            dir_a2 = f'{tmpdir}/a2'
            ref_model.save_pretrained(dir_a1, selected_adapters=['a1'])
            ref_model.save_pretrained(dir_a2, selected_adapters=['a2'])

            engine = _build_engine(_DummyVLM(), task_type='embedding', preloaded_pool=False)
            # No adapter loaded yet -> base model runs untouched.
            base_first = engine._infer_forward(dict(inputs), adapter_request=None, request_config=RequestConfig())
            self.assertIsInstance(engine.model, _DummyVLM)
            self.assertTrue(torch.allclose(torch.tensor(base_first[0].data[0].embedding), torch.tensor(expected_base)))

            req_a1 = AdapterRequest('a1', dir_a1)
            req_a2 = AdapterRequest('a2', dir_a2)
            out_a1 = engine._infer_forward(dict(inputs), adapter_request=req_a1, request_config=RequestConfig())
            self.assertTrue(torch.allclose(torch.tensor(out_a1[0].data[0].embedding), torch.tensor(expected_a1)))
            self.assertEqual(engine.model.active_adapter, 'a1')

            out_a2 = engine._infer_forward(dict(inputs), adapter_request=req_a2, request_config=RequestConfig())
            self.assertTrue(torch.allclose(torch.tensor(out_a2[0].data[0].embedding), torch.tensor(expected_a2)))
            self.assertEqual(engine.model.active_adapter, 'a1')

            out_base = engine._infer_forward(dict(inputs), adapter_request=None, request_config=RequestConfig())
            self.assertTrue(torch.allclose(torch.tensor(out_base[0].data[0].embedding), torch.tensor(expected_base)))
            self.assertEqual(engine.model.active_adapter, 'a1')
            self.assertFalse(getattr(engine.model, '_adapters_disabled', False))

            # Active adapter is restored even if model forward raises.
            def _boom():
                raise RuntimeError('forward failure')

            engine.model.base_model.model.observer = _boom
            with self.assertRaisesRegex(RuntimeError, 'forward failure'):
                engine._infer_forward(dict(inputs), adapter_request=req_a2, request_config=RequestConfig())
            self.assertEqual(engine.model.active_adapter, 'a1')
            self.assertFalse(getattr(engine.model, '_adapters_disabled', False))

    def test_pre_wrapped_peft_model_no_pool_and_disabled_state_restored(self):
        model = _build_peft_vlm()
        engine = _build_engine(model, task_type='embedding', preloaded_pool=False)
        inputs = {
            'input_ids': torch.tensor([[1, 2]]),
            'attention_mask': torch.tensor([[1, 1]]),
            'pixel_values': torch.ones((12, 8)),
        }
        with torch.inference_mode():
            model.set_adapter('a1')
            expected_a1 = model(**inputs).logits[0].tolist()
            model.set_adapter('a2')
            expected_a2 = model(**inputs).logits[0].tolist()
            model.set_adapter('a1')

        # Empty _adapters_pool + adapter_request=None must preserve the pre-loaded active adapter.
        resp = engine._infer_forward(dict(inputs), adapter_request=None, request_config=RequestConfig())
        self.assertTrue(torch.allclose(torch.tensor(resp[0].data[0].embedding), torch.tensor(expected_a1)))

        # If adapters were explicitly disabled, requesting a2 enables it for the call and restores disabled state.
        engine._adapters_pool['a2'] = AdapterRequest('a2', '/unused/a2')
        model.disable_adapter_layers()
        model._adapters_disabled = True
        resp_a2 = engine._infer_forward(
            dict(inputs), adapter_request=engine._adapters_pool['a2'], request_config=RequestConfig())
        self.assertTrue(torch.allclose(torch.tensor(resp_a2[0].data[0].embedding), torch.tensor(expected_a2)))
        self.assertEqual(model.active_adapter, 'a1')
        self.assertTrue(model._adapters_disabled)
        self.assertIs(model.get_model_status().enabled, False)

    def test_swift_model_adapter_context_switch_and_base(self):
        base = _DummyVLM()
        cfg = AdapterConfig(dim=8, target_modules=['vision_qkv'], hidden_pos=0, adapter_length=4)
        model = Swift.prepare_model(base, {'s1': cfg, 's2': cfg})
        with torch.no_grad():
            for name, p_idx in (('s1', 3), ('s2', 6)):
                adapter_mod = getattr(model.base_model.vision_qkv, f'adapter_{name}')
                adapter_mod.linear1.weight.zero_()
                adapter_mod.linear1.bias.zero_()
                adapter_mod.linear2.weight.zero_()
                adapter_mod.linear2.bias.zero_()
                adapter_mod.linear2.bias[p_idx].fill_(4.0)
        model.set_active_adapters(['s1'])
        model.eval()

        inputs = {
            'input_ids': torch.tensor([[1, 2]]),
            'attention_mask': torch.tensor([[1, 1]]),
            'pixel_values': torch.ones((12, 8)),
        }
        with torch.inference_mode():
            model.set_active_adapters(['s1'])
            expected_s1 = model(**inputs).logits[0].tolist()
            model.set_active_adapters(['s2'])
            expected_s2 = model(**inputs).logits[0].tolist()
            model.set_active_adapters([])
            expected_base = model(**inputs).logits[0].tolist()
            model.set_active_adapters(['s1'])

        engine = _build_engine(model, task_type='embedding', preloaded_pool=False)
        req_s1 = AdapterRequest('s1', '/unused/s1')
        req_s2 = AdapterRequest('s2', '/unused/s2')
        engine._adapters_pool = {'s1': req_s1, 's2': req_s2}

        for adapter_req, expected_vec in ((req_s1, expected_s1), (req_s2, expected_s2), (None, expected_base)):
            with self.subTest(adapter=getattr(adapter_req, 'name', None)):
                responses = engine._infer_forward(
                    dict(inputs), adapter_request=adapter_req, request_config=RequestConfig())
                self.assertTrue(
                    torch.allclose(torch.tensor(responses[0].data[0].embedding), torch.tensor(expected_vec)))
                self.assertEqual(model.active_adapters, {'s1'})

    def test_multimodal_pre_forward_hook_uses_requested_adapter(self):
        model = _build_peft_vlm()
        engine = _build_engine(model, task_type='embedding', is_multimodal=True)
        a1 = engine._adapters_pool['a1']
        a2 = engine._adapters_pool['a2']
        ref_inputs = {
            'input_ids': torch.tensor([[1, 2]]),
            'attention_mask': torch.tensor([[1, 1]]),
            'pixel_values': torch.ones((12, 8)),
        }
        with torch.inference_mode():
            model.set_adapter('a1')
            expected_a1 = model(**ref_inputs).logits[0].tolist()
            model.set_adapter('a2')
            expected_a2 = model(**ref_inputs).logits[0].tolist()
            with model.disable_adapter():
                expected_base = model(**ref_inputs).logits[0].tolist()
            model.set_adapter('a1')

        req = InferRequest(messages=[{'role': 'user', 'content': 'describe'}])
        for adapter_req, expected_vec in ((a1, expected_a1), (a2, expected_a2), (None, expected_base)):
            with self.subTest(adapter=getattr(adapter_req, 'name', None)):
                responses = engine._infer([req], RequestConfig(), adapter_request=adapter_req)
                self.assertTrue(
                    torch.allclose(torch.tensor(responses[0].data[0].embedding), torch.tensor(expected_vec)))
                self.assertEqual(model.active_adapter, 'a1')
                self.assertFalse(getattr(model, '_adapters_disabled', False))

    def test_infer_stream_cpu_model_on_npu_host_and_worker_error_no_hang(self):
        model = _build_peft_vlm()
        engine = _build_engine(model)
        a2 = engine._adapters_pool['a2']
        inputs = {
            'input_ids': torch.tensor([[1, 2]]),
            'attention_mask': torch.tensor([[1, 1]]),
            'pixel_values': torch.ones((12, 8)),
        }
        gen_cfg = GenerationConfig(max_new_tokens=2, num_beams=1, num_return_sequences=1, output_logits=False)

        def _run_stream_with_timeout(target_engine, adapter_req):
            outcome = {'chunks': None, 'error': None}

            def _runner():
                try:
                    outcome['chunks'] = list(
                        target_engine._infer_stream(
                            inputs,
                            generation_config=gen_cfg,
                            adapter_request=adapter_req,
                            request_config=RequestConfig(stream=True),
                            template_inputs=[SimpleNamespace(images=[])]))
                except Exception as exc:
                    outcome['error'] = exc

            worker = Thread(target=_runner, daemon=True)
            worker.start()
            worker.join(timeout=3.0)
            self.assertFalse(worker.is_alive(), '_infer_stream hung waiting on streamer')
            return outcome

        # 1. CPU-resident model on an NPU-enabled host must not call torch.npu.set_device(cpu) or hang.
        set_device_calls = []

        def _fake_set_device(dev):
            set_device_calls.append(dev)
            if not isinstance(dev, int) and getattr(dev, 'type', None) != 'npu':
                raise RuntimeError(f'Expected a npu device, but got: {dev}')

        fake_npu = SimpleNamespace(set_device=_fake_set_device)
        with patch(
                'swift.infer_engine.transformers_engine.is_torch_npu_available', return_value=True), patch.object(
                    torch, 'npu', fake_npu, create=True):
            outcome = _run_stream_with_timeout(engine, a2)
            self.assertIsNone(outcome['error'])
            self.assertEqual(set_device_calls, [])
            text = ''.join(c[0].choices[0].delta.content for c in outcome['chunks'] if c[0] is not None)
            self.assertEqual(text, '66')
            self.assertEqual(model.active_adapter, 'a1')

            # 2. Real NPU device or integer NPU device index still calls torch.npu.set_device(device).
            for npu_dev in (SimpleNamespace(type='npu'), 0):
                set_device_calls.clear()
                npu_stub = SimpleNamespace(device=npu_dev, generate=model.generate)
                npu_engine = _build_engine(npu_stub, preloaded_pool=False)
                outcome_npu = _run_stream_with_timeout(npu_engine, None)
                self.assertIsNone(outcome_npu['error'])
                self.assertEqual(set_device_calls, [npu_dev])

        # 3. Worker-thread error before streamer.end() must propagate promptly and restore active adapter.
        def _failing_generate(m, *args, **kwargs):
            raise RuntimeError('stream worker boom')

        engine.template.generate = _failing_generate
        outcome_err = _run_stream_with_timeout(engine, a2)
        self.assertIsInstance(outcome_err['error'], RuntimeError)
        self.assertEqual(str(outcome_err['error']), 'stream worker boom')
        self.assertEqual(model.active_adapter, 'a1')
        self.assertFalse(getattr(model, '_adapters_disabled', False))


if __name__ == '__main__':
    unittest.main()
