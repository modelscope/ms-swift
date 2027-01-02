# Copyright (c) ModelScope Contributors. All rights reserved.
import importlib
import sys
import torch
import unittest
from contextlib import contextmanager
from dataclasses import dataclass
from transformers import GenerationConfig
from types import MethodType, ModuleType, SimpleNamespace
from unittest.mock import patch

from swift.arguments.base_args.generation_args import GenerationArguments
from swift.infer_engine import InferRequest, RequestConfig, TransformersEngine, prepare_generation_config
from swift.infer_engine.protocol import ChatCompletionRequest
from swift.pipelines.infer.deploy import SwiftDeploy
from swift.template.base import Template


@dataclass
class _DummyArgs(GenerationArguments):
    task_type: str = 'seq_cls'


class _DummySeqClsModel(torch.nn.Module):

    def __init__(self, logits: torch.Tensor):
        super().__init__()
        self._logits = logits
        self.device = logits.device

    def forward(self, **kwargs):
        return SimpleNamespace(logits=self._logits)


def _make_seq_cls_template(problem_type: str):
    template = SimpleNamespace(
        task_type='seq_cls',
        use_model=False,
        config=SimpleNamespace(problem_type=problem_type),
        encode=lambda infer_request, return_template_inputs=True: {
            'input_ids': torch.tensor([1, 2, 3]),
            'attention_mask': torch.tensor([1, 1, 1]),
            'template_inputs': None,
        },
        data_collator=lambda batch: {
            'input_ids': torch.stack([b['input_ids'] for b in batch]),
            'attention_mask': torch.stack([b['attention_mask'] for b in batch]),
        },
        debug_logger=lambda data: None,
        _get_seq_cls_logprobs=Template._get_seq_cls_logprobs,
    )
    template.decode_seq_cls = MethodType(Template.decode_seq_cls, template)
    return template


@contextmanager
def _import_vllm_engine():
    try:
        from swift.infer_engine.vllm_engine import VllmEngine
    except ImportError:
        vllm_mod = ModuleType('vllm')
        vllm_mod.AsyncEngineArgs = object
        vllm_mod.AsyncLLMEngine = object
        vllm_mod.EngineArgs = object
        vllm_mod.LLMEngine = object
        vllm_mod.SamplingParams = object
        pooling_mod = ModuleType('vllm.pooling_params')
        pooling_mod.PoolingParams = object
        sampling_mod = ModuleType('vllm.sampling_params')
        sampling_mod.StructuredOutputsParams = object
        stub_modules = {
            'vllm': vllm_mod,
            'vllm.pooling_params': pooling_mod,
            'vllm.sampling_params': sampling_mod,
            'vllm.reasoning': None,
            'vllm.v1': None,
            'vllm.v1.engine': None,
        }
        with patch.dict(sys.modules, stub_modules):
            sys.modules.pop('swift.infer_engine.vllm_engine', None)
            try:
                module = importlib.import_module('swift.infer_engine.vllm_engine')
                yield module.VllmEngine
            finally:
                sys.modules.pop('swift.infer_engine.vllm_engine', None)
    else:
        yield VllmEngine


class TestSeqClsTopLogprobs(unittest.TestCase):

    def test_get_request_config_across_task_types(self):
        for top_logprobs in (22, 5, 0):
            args = _DummyArgs(
                task_type='seq_cls',
                top_logprobs=top_logprobs,
                stream=True,
                temperature=0.7,
                max_new_tokens=64,
                logprobs=True,
                stop_words=['END'],
                structured_outputs_regex=r'\d+',
            )
            config = args.get_request_config()
            self.assertEqual(config, RequestConfig(top_logprobs=top_logprobs))
            self.assertFalse(config.stream)
            self.assertIsNone(config.temperature)
            self.assertIsNone(config.max_tokens)
            self.assertFalse(config.logprobs)
            self.assertEqual(config.stop, [])
            self.assertIsNone(config.structured_outputs_regex)

        default_seq_cls = _DummyArgs(task_type='seq_cls', top_logprobs=None, stream=True)
        self.assertIsNone(default_seq_cls.get_request_config())

        causal_args = _DummyArgs(
            task_type='causal_lm',
            max_new_tokens=32,
            temperature=0.3,
            top_p=0.9,
            top_k=40,
            num_beams=2,
            stop_words=['<stop>'],
            stream=True,
            repetition_penalty=1.1,
            logprobs=True,
            top_logprobs=5,
            structured_outputs_regex='[a-z]+',
        )
        self.assertEqual(
            causal_args.get_request_config(),
            RequestConfig(
                max_tokens=32,
                temperature=0.3,
                top_p=0.9,
                top_k=40,
                num_beams=2,
                stop=['<stop>'],
                stream=True,
                repetition_penalty=1.1,
                logprobs=True,
                top_logprobs=5,
                structured_outputs_regex='[a-z]+',
            ))

        for other_task in ('embedding', 'reranker', 'generative_reranker', 'decision', 'prm', None):
            args = _DummyArgs(task_type=other_task, top_logprobs=22)
            self.assertIsNone(args.get_request_config())

        self.assertIsNone(GenerationArguments(top_logprobs=22).get_request_config())

    def test_transformers_engine_seq_cls_respects_top_logprobs(self):
        num_labels = 22
        logits = torch.linspace(-2.0, 2.0, steps=num_labels, dtype=torch.float32).unsqueeze(0)
        cases = [
            ('multi_label_classification', 22, 22),
            ('single_label_classification', 5, 5),
            ('multi_label_classification', 0, 0),
            ('multi_label_classification', None, 20),
        ]
        for problem_type, requested_top, expected_len in cases:
            with self.subTest(problem_type=problem_type, requested_top=requested_top):
                engine = object.__new__(TransformersEngine)
                engine.model = _DummySeqClsModel(logits)
                engine.model_name = 'test-seq-cls'
                engine.model_info = SimpleNamespace(task_type='seq_cls')
                engine.model_meta = SimpleNamespace(is_multimodal=False)
                engine.template = _make_seq_cls_template(problem_type)
                engine._adapters_pool = {}
                engine.max_batch_size = 1

                # Even when stream=True (e.g. CLI default), seq_cls must stay non-streaming
                # and preserve top_logprobs through TransformersEngine.infer().
                args = _DummyArgs(task_type='seq_cls', top_logprobs=requested_top, stream=True)
                request_config = args.get_request_config()
                responses = engine.infer(
                    [InferRequest(messages=[{
                        'role': 'user',
                        'content': 'classify this'
                    }])],
                    request_config=request_config,
                    use_tqdm=False,
                )
                self.assertEqual(len(responses), 1)
                top_entries = responses[0].choices[0].logprobs['content'][0]['top_logprobs']
                self.assertEqual(len(top_entries), expected_len)
                if expected_len > 0:
                    indices = [entry['index'] for entry in top_entries]
                    self.assertEqual(indices, list(range(num_labels - 1, num_labels - 1 - expected_len, -1)))

        # Directly verify RequestConfig(top_logprobs=0) does not fall back to 20.
        direct_engine = object.__new__(TransformersEngine)
        direct_engine.model = _DummySeqClsModel(logits)
        direct_engine.model_name = 'test-seq-cls'
        direct_engine.model_info = SimpleNamespace(task_type='seq_cls')
        direct_engine.model_meta = SimpleNamespace(is_multimodal=False)
        direct_engine.template = _make_seq_cls_template('multi_label_classification')
        direct_engine._adapters_pool = {}
        direct_engine.max_batch_size = 1
        direct_resp = direct_engine.infer(
            [InferRequest(messages=[{
                'role': 'user',
                'content': 'classify this'
            }])],
            request_config=RequestConfig(top_logprobs=0),
            use_tqdm=False,
        )
        self.assertEqual(direct_resp[0].choices[0].logprobs['content'][0]['top_logprobs'], [])

    def test_vllm_engine_seq_cls_respects_top_logprobs(self):
        num_labels = 22
        logits = torch.linspace(-2.0, 2.0, steps=num_labels, dtype=torch.float32)
        result = SimpleNamespace(outputs=SimpleNamespace(data=logits), prompt_token_ids=[1, 2, 3])
        with _import_vllm_engine() as vllm_engine_cls:
            engine = object.__new__(vllm_engine_cls)
            engine.task_type = 'seq_cls'
            engine.model_name = 'test-seq-cls'
            engine.template = _make_seq_cls_template('multi_label_classification')

            for requested_top, expected_len in ((22, 22), (5, 5), (0, 0), (None, 20)):
                with self.subTest(requested_top=requested_top):
                    args = _DummyArgs(task_type='seq_cls', top_logprobs=requested_top, stream=True)
                    request_config = args.get_request_config() or RequestConfig()
                    response = engine._create_seq_cls_response(result, request_config, 'req-1')
                    top_entries = response.choices[0].logprobs['content'][0]['top_logprobs']
                    self.assertEqual(len(top_entries), expected_len)
                    if expected_len > 0:
                        indices = [entry['index'] for entry in top_entries]
                        self.assertEqual(indices, list(range(num_labels - 1, num_labels - 1 - expected_len, -1)))

            zero_resp = engine._create_seq_cls_response(result, RequestConfig(top_logprobs=0), 'req-zero')
            self.assertEqual(zero_resp.choices[0].logprobs['content'][0]['top_logprobs'], [])

    def test_deploy_set_request_config_applies_seq_cls_top_logprobs_only(self):
        deploy = object.__new__(SwiftDeploy)
        deploy.args = _DummyArgs(
            task_type='seq_cls',
            top_logprobs=22,
            temperature=0.7,
            max_new_tokens=128,
            stream=True,
        )

        _, default_rc = ChatCompletionRequest(model='test', messages=[{'role': 'user', 'content': 'hello'}]).parse()
        deploy._set_request_config(default_rc)
        self.assertEqual(default_rc.top_logprobs, 22)
        self.assertIsNone(default_rc.temperature)
        self.assertIsNone(default_rc.max_tokens)
        self.assertFalse(default_rc.stream)

        for explicit_top in (5, 0):
            _, explicit_rc = ChatCompletionRequest(
                model='test',
                messages=[{
                    'role': 'user',
                    'content': 'hello'
                }],
                top_logprobs=explicit_top,
            ).parse()
            deploy._set_request_config(explicit_rc)
            self.assertEqual(explicit_rc.top_logprobs, explicit_top)

    def test_sft_prepare_generation_config_untouched_for_default_seq_cls(self):
        origin = GenerationConfig(do_sample=True, temperature=0.7)
        args = _DummyArgs(task_type='seq_cls', top_logprobs=None)
        tokenizer = SimpleNamespace(eos_token_id=2, pad_token_id=0)
        self.assertIs(prepare_generation_config(origin, args.get_request_config(), tokenizer), origin)


if __name__ == '__main__':
    unittest.main()
