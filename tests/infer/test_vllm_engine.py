import pytest

pytest.importorskip('vllm')

from swift.infer_engine.vllm_engine import VllmEngine  # noqa: E402

try:
    from vllm.tasks import POOLING_TASKS  # noqa: E402
except ImportError:
    POOLING_TASKS = None


class _Template:

    def prepare_pooling_params(self, pooling_kwargs):
        return pooling_kwargs


class _Engine:

    def __init__(self):
        self.pooling_params = []

    def add_request(self, request_id, llm_inputs, pooling_params):
        self.pooling_params.append(pooling_params)
        return request_id


def _new_engine(task_type, use_activation):
    engine = object.__new__(VllmEngine)
    engine.task_type = task_type
    engine.reranker_use_activation = use_activation
    engine.use_async_engine = False
    engine.default_adapter_request = None
    engine._adapters_pool = {}
    engine.template = _Template()
    engine.engine = _Engine()
    return engine


@pytest.mark.parametrize('task_type', ['reranker', 'generative_reranker'])
def test_reranker_uses_supported_pooling_task(task_type):
    engine = _new_engine(task_type, True)
    engine._add_request({'input_ids': [1, 2]}, None, 'request')
    pooling_params = engine.engine.pooling_params[0]
    expected = 'score' if POOLING_TASKS is None or 'score' in POOLING_TASKS else 'classify'
    assert pooling_params.task == expected


@pytest.mark.parametrize('use_activation', [True, False])
def test_reranker_forwards_activation(use_activation):
    engine = _new_engine('reranker', use_activation)
    engine._add_request({'input_ids': [1, 2]}, None, 'request')
    pooling_params = engine.engine.pooling_params[0]
    actual = getattr(pooling_params, 'use_activation', None)
    if actual is None:
        actual = getattr(pooling_params, 'activation', None)
    assert actual is use_activation
