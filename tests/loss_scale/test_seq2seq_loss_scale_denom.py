import torch
from types import SimpleNamespace
from unittest import mock

from swift.trainers import seq2seq_trainer as st


def _make_trainer(num_processes: int = 8, sp_size: int = 1, is_moe: bool = False):
    trainer = object.__new__(st.Seq2SeqTrainer)
    trainer.label_smoother = None
    trainer.model_accepts_loss_kwargs = True
    trainer.args = SimpleNamespace(
        average_tokens_across_devices=True,
        enable_dft_loss=False,
        enable_channel_loss=False,
        use_liger_kernel=False,
        router_aux_loss_coef=0.1 if is_moe else None,
        tuner_backend='peft',
    )
    trainer.accelerator = SimpleNamespace(
        num_processes=num_processes,
        unwrap_model=lambda m: m,
    )
    trainer.model = SimpleNamespace(
        training=False,
        model_info=SimpleNamespace(is_moe_model=is_moe),
    )
    trainer.custom_metrics = {
        'train': {
            'aux_loss': mock.Mock()
        },
        'eval': {
            'aux_loss': mock.Mock()
        },
    }
    trainer.template = SimpleNamespace(
        sequence_parallel_size=sp_size,
        padding_free=False,
        compute_sft_loss=lambda model, inputs, **kwargs: model(**inputs),
    )
    trainer._compute_acc = mock.Mock()
    return trainer


class _DummyModel:

    def __init__(self, logits: torch.Tensor | None, aux_loss: torch.Tensor | None = None):
        self._logits = logits
        self._aux_loss = aux_loss

    def _get_name(self) -> str:
        return 'Qwen2ForCausalLM'

    def __call__(self, **inputs):
        out = SimpleNamespace(logits=self._logits, loss=None)
        if self._aux_loss is not None:
            out.aux_loss = self._aux_loss
            out.get = lambda k, default=None: self._aux_loss if k == 'aux_loss' else default
        else:
            out.get = lambda k, default=None: default
        return out


def test_compute_loss_does_not_scale_by_num_processes_when_num_items_in_batch_is_none():
    trainer = _make_trainer(num_processes=8, sp_size=1)
    logits = torch.tensor([[[2.0, 0.5, -1.0], [0.1, 1.5, 0.2], [-0.5, 0.3, 1.8], [0.0, 0.0, 0.0]]])
    labels = torch.tensor([[-100, 0, 1, -100]])
    loss_scale = torch.ones_like(labels, dtype=torch.float32)

    expected_per_token = st.per_token_loss_func(SimpleNamespace(logits=logits), labels)
    expected_local_mean = expected_per_token.sum() / (labels != -100).sum()

    model = _DummyModel(logits)
    loss_none = trainer.compute_loss(
        model,
        {
            'labels': labels.clone(),
            'loss_scale': loss_scale.clone()
        },
        num_items_in_batch=None,
    )
    assert torch.isclose(
        loss_none, expected_local_mean,
        atol=1e-6), (f'Expected local mean {expected_local_mean.item()}, got {loss_none.item()} '
                     f'(8x bug would be {(expected_local_mean * 8).item()})')

    global_tokens = torch.tensor(20)
    loss_global = trainer.compute_loss(
        model,
        {
            'labels': labels.clone(),
            'loss_scale': loss_scale.clone()
        },
        num_items_in_batch=global_tokens,
    )
    expected_global = (expected_per_token.sum() / global_tokens) * 8
    assert torch.isclose(loss_global, expected_global, atol=1e-6)


def test_compute_loss_sp_reduces_denom_over_sp_group_when_num_items_in_batch_is_none():
    trainer = _make_trainer(num_processes=8, sp_size=2)
    labels = torch.tensor([[-100, 0, 1, -100]])
    gathered_per_token = torch.tensor([1.0, 2.0, 3.0, 4.0])
    fake_sp_group = object()

    def _fake_all_reduce(tensor, op=None, group=None):
        assert group is fake_sp_group, f'Expected sp_group, got {group}'
        tensor.mul_(2)

    model = _DummyModel(logits=None)
    with (
            mock.patch.object(st, 'per_token_loss_func_sp', return_value=gathered_per_token.clone()),
            mock.patch.object(
                type(st.sequence_parallel),
                'sp_group',
                new_callable=mock.PropertyMock,
                return_value=fake_sp_group,
            ),
            mock.patch.object(st.dist, 'all_reduce', side_effect=_fake_all_reduce) as all_reduce_mock,
    ):
        loss = trainer.compute_loss(
            model,
            {'labels': labels.clone()},
            num_items_in_batch=None,
        )

    all_reduce_mock.assert_called_once()
    assert torch.isclose(loss, torch.tensor(10.0 / 4.0), atol=1e-6)


def test_compute_loss_moe_aux_loss_not_rescaled_when_num_items_in_batch_is_none():
    trainer = _make_trainer(num_processes=8, sp_size=1, is_moe=True)
    logits = torch.tensor([[[2.0, 0.5, -1.0], [0.1, 1.5, 0.2], [-0.5, 0.3, 1.8], [0.0, 0.0, 0.0]]])
    labels = torch.tensor([[0, 1, 2, -100]])
    loss_scale = torch.ones_like(labels, dtype=torch.float32)
    aux_loss = torch.tensor(2.0)

    expected_per_token = st.per_token_loss_func(SimpleNamespace(logits=logits), labels)
    expected_local_mean = expected_per_token.sum() / (labels != -100).sum()
    expected_total = expected_local_mean + 0.1 * aux_loss

    model = _DummyModel(logits, aux_loss=aux_loss)
    loss = trainer.compute_loss(
        model,
        {
            'labels': labels.clone(),
            'loss_scale': loss_scale.clone()
        },
        num_items_in_batch=None,
    )
    assert torch.isclose(loss, expected_total, atol=1e-6)
