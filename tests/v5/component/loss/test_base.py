# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest

from swift.loss import BaseLoss, loss_map


class _Trainer:
    pass


class BaseMegatronTrainer:
    """A stand-in named after the real trainer: the flag is set by *name*, from the MRO."""


class _MegatronTrainer(BaseMegatronTrainer):
    pass


def test_base_loss_is_abstract():
    with pytest.raises(TypeError, match='abstract'):
        BaseLoss(args=None, trainer=_Trainer())


def test_base_loss_keeps_the_args_and_the_trainer():
    args = object()
    trainer = _Trainer()
    loss = loss_map['cross_entropy'](args=args, trainer=trainer)
    assert loss.args is args
    assert loss.trainer is trainer


def test_is_megatron_is_detected_from_the_trainer_mro():
    assert loss_map['cross_entropy'](args=None, trainer=_Trainer()).is_megatron is False
    assert loss_map['cross_entropy'](args=None, trainer=_MegatronTrainer()).is_megatron is True


def test_loss_map_still_registers_the_long_standing_names():
    """Registry keys are CLI surface: long-standing names must not disappear or be renamed.
    Membership, not equality -- loss_map grows as losses are added."""
    assert set(loss_map) >= {
        'cross_entropy',
        'cosine_similarity',
        'contrastive',
        'online_contrastive',
        'infonce',
        'pointwise_reranker',
        'listwise_reranker',
    }


def test_every_registered_loss_is_instantiable_the_way_the_mixin_builds_it():
    for name, cls in loss_map.items():
        loss = cls(args=None, trainer=_Trainer())
        assert isinstance(loss, BaseLoss), name
