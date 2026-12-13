# Copyright (c) ModelScope Contributors. All rights reserved.
"""Eval suite fixtures: the fast tier runs the real Evaluator/EvalScope chain against a scripted
sampler and a hermetic local Chinese general_qa jsonl (jieba scoring path, fully offline)."""
from __future__ import annotations

import json
import os
import pytest
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

#: One real checkpoint for the slow tier; model_type/template are never hardcoded -- swift
#: auto-resolves both from the model id exactly as ``swift eval`` does.
MODEL = os.environ.get('EVAL_TEST_MODEL', 'Qwen/Qwen2.5-0.5B-Instruct')
#: vLLM args shared by every slow run: eager mode skips CUDA-graph capture; utilisation 0.5 (not the
#: 0.9 default) leaves room for a previous module's engine that has not fully released the GPU.
ENGINE_ARGS: Dict[str, Any] = {
    'gpu_memory_utilization': 0.5,
    'enforce_eager': True,
    'max_model_len': 4096,
}
#: Bringing up vLLM + downloading a benchmark is minutes, not seconds; give the subprocess room.
EVAL_TIMEOUT = float(os.environ.get('EVAL_TEST_TIMEOUT', '1800'))

#: Chinese question/answer rows for the hermetic ``general_qa`` benchmark. The scripted sampler returns the
#: matching answer verbatim, so BLEU/Rouge score 1.0 deterministically regardless of eval concurrency/order.
QA_PAIRS: Tuple[Tuple[str, str], ...] = (
    ('二加二等于几？', '四'),
    ('法国的首都是哪里？', '巴黎'),
    ('天空是什么颜色？', '蓝色'),
)


def build_configs(*, eval_overrides: Optional[Dict[str, Any]] = None, sampler: str = 'vllm', model: str = MODEL):
    """The dev Configs run_eval needs; returns (model, template, eval, infer) configs so a test can
    drive build_engine_args off the same parsed backend the recipe would see."""
    from swift.dev.config import EvalConfig, InferConfig, ModelConfig, TemplateConfig
    model_config = ModelConfig(model=model, torch_dtype='bfloat16')
    template_config = TemplateConfig()
    eval_config = EvalConfig(**(eval_overrides or {}))
    infer_config = InferConfig(sampler=sampler)
    return model_config, template_config, eval_config, infer_config


def write_qa_jsonl(path: str, pairs: Sequence[Tuple[str, str]] = QA_PAIRS) -> str:
    """Write a hermetic ``general_qa`` dataset (``{'question','answer'}`` per line) and return its path."""
    with open(path, 'w', encoding='utf-8') as handle:
        for question, answer in pairs:
            handle.write(json.dumps({'question': question, 'answer': answer}, ensure_ascii=False) + '\n')
    return path


@pytest.fixture
def hermetic_qa_dataset(tmp_path):
    """``(dataset_name, dataset_args, qa_pairs)`` for an offline ``general_qa`` run over a local jsonl."""
    jsonl = write_qa_jsonl(str(tmp_path / 'qa.jsonl'))
    dataset_args = {'general_qa': {'local_path': jsonl}}
    return 'general_qa', dataset_args, QA_PAIRS


class ScriptedSampler:
    """A canned-answer sampler matching questions against QA_PAIRS (scores 1.0 deterministically);
    records per-call trajectory counts: continuous work submits one at a time, batched may coalesce."""

    #: ``model_id`` / ``template`` / ``device_mesh`` are read by the Evaluator and the batcher.
    model_id = 'scripted'
    template = None
    device_mesh = None

    def __init__(self, *, pairs: Sequence[Tuple[str, str]] = QA_PAIRS):
        self._pairs = list(pairs)
        #: number of trajectories each ``sample`` call received, in call order.
        self.calls: List[int] = []
        #: the per-request kwargs each ``sample`` call received (e.g. ``adapter_path`` for a live LoRA).
        self.seen_kwargs: List[Dict[str, Any]] = []
        self.shutdown_called = False

    def _answer_for(self, trajectory: Any) -> str:
        content = _last_user_content(trajectory)
        for question, answer in self._pairs:
            if question in content:
                return answer
        return self._pairs[0][1]

    def sample(self, trajectories, *, sampling_params=None, **kwargs):
        from twinkle.data_format import SampledSequence, SampleResponse
        self.calls.append(len(trajectories))
        self.seen_kwargs.append(dict(kwargs))
        responses = []
        for trajectory in trajectories:
            answer = self._answer_for(trajectory)
            responses.append(
                SampleResponse(
                    sequences=[SampledSequence(stop_reason='stop', tokens=[1, 2, 3], decoded=answer)],
                    prompt_token_ids=[9, 9]))
        return responses

    def shutdown(self):
        self.shutdown_called = True


def _set_continuous(continuous: bool) -> None:
    """The flag lives on the sample function and is process-global; delete (not set False) to restore
    the getattr default regardless of run order."""
    if continuous:
        ScriptedSampler.sample._enable_continous_work = True
    elif getattr(ScriptedSampler.sample, '_enable_continous_work', False):
        del ScriptedSampler.sample._enable_continous_work


def make_scripted_sampler(*, continuous: bool) -> ScriptedSampler:
    """Build a :class:`ScriptedSampler` with the class-level continuous flag matching ``continuous``."""
    _set_continuous(continuous)
    return ScriptedSampler()


def _last_user_content(trajectory: Any) -> str:
    """The text of the last user message in a twinkle trajectory dict (what ``to_twinkle_trajectory`` builds)."""
    messages = trajectory.get('messages', []) if isinstance(trajectory, dict) else []
    for message in reversed(messages):
        if isinstance(message, dict) and message.get('role') == 'user':
            content = message.get('content')
            return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
    return ''


def real_template():
    """The model's real twinkle chat template (tokenizer only), for tests that need decoding;
    downloads/caches just the tokenizer."""
    from swift.dev.builder import build_template, load_model_processor
    from swift.dev.config import ModelConfig, TemplateConfig
    _, processor = load_model_processor(ModelConfig(model=MODEL), load_model=False)
    return build_template(TemplateConfig(), processor)


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    """Parse a ``.jsonl`` file into a list of dicts (empty list if the file is absent)."""
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run_eval_cli(args: Sequence[str],
                 *,
                 timeout: float = EVAL_TIMEOUT,
                 env: Optional[Dict[str, str]] = None) -> subprocess.CompletedProcess:
    """Run the real ``swift eval`` command (USE_SWIFT_V5=1); prefer this interpreter's console script,
    fall back to ``python -m swift.dev.cli.eval``. Returns the completed process with captured output."""
    run_env = dict(os.environ)
    run_env['USE_SWIFT_V5'] = '1'
    run_env.update(env or {})
    # Prefer THIS interpreter's console script: a bare `swift` on PATH may belong to a foreign
    # environment (a different conda without ray/evalscope), which then fails on its own imports.
    bindir = os.path.dirname(sys.executable)
    swift_bin = os.path.join(bindir, 'swift')
    if not os.path.isfile(swift_bin) or not os.access(swift_bin, os.X_OK):
        found = shutil.which('swift')
        if found and os.path.dirname(found) == bindir:
            swift_bin = found
        else:
            swift_bin = None
    if swift_bin:
        cmd = [swift_bin, 'eval', *args]
    else:
        cmd = [sys.executable, '-m', 'swift.dev.cli.eval', *args]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=run_env)
