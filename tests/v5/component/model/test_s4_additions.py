# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import pytest
from types import SimpleNamespace

from swift.dev.model.loader.base import (MODEL_MAPPING, get_model_loader, match_model_type,
                                         match_model_types_by_architectures, resolve_template)

# Registry reachability


def test_every_registered_family_and_alias_resolves():
    """Each of the loader files' families is live in MODEL_MAPPING and resolves. A dead key here
    is a family silently unreachable from the CLI."""
    assert len(MODEL_MAPPING) > 100, f'registry unexpectedly small: {len(MODEL_MAPPING)}'
    for model_type in MODEL_MAPPING:
        assert get_model_loader(model_type) is MODEL_MAPPING[model_type], model_type
    with pytest.raises(ValueError, match='not registered'):
        get_model_loader('no_such_family_xyz')


def test_ambiguous_architecture_returns_every_candidate():
    """qwen2 and qwen2_gte declare the same architecture, so the reverse lookup must return
    BOTH -- the caller then demands an explicit model_type instead of silently picking one."""
    assert get_model_loader('qwen2').architectures == ['Qwen2ForCausalLM']
    assert get_model_loader('qwen2_gte').architectures == ['Qwen2ForCausalLM']
    assert match_model_types_by_architectures(['Qwen2ForCausalLM']) == ['qwen2', 'qwen2_gte']


def test_hy4_flash_resolves_to_multimodal_loader():
    assert match_model_type('Tencent-Hunyuan/Hy4-flash') == 'hy_v4_flash'
    assert match_model_types_by_architectures(['HYV4FlashForConditionalGeneration']) == ['hy_v4_flash']
    loader = get_model_loader('hy_v4_flash')
    assert loader.is_multimodal
    assert loader.model_cls.endswith(':HYV4FlashForConditionalGeneration')
    assert resolve_template('hy_v4_flash') == 'hy_v4_flash'


def test_hy4_flash_preserves_engram_on_config_reload():
    from swift.dev.model.loader.base import LoaderModelInfo

    hy4 = pytest.importorskip('transformers.models.hy_v4_flash')
    config = hy4.HYV4FlashConfig(text_config={
        'engram_layer_ids': [2],
        'engram_layer_head_vocab_sizes': {
            '2': [[17] * 8, [19] * 8]
        }
    })
    loader = get_model_loader('hy_v4_flash')(LoaderModelInfo(model_type='hy_v4_flash', model_dir='m'))
    processed = loader.process_config(config)
    reloaded = hy4.HYV4FlashConfig.from_dict(processed.to_dict())
    assert reloaded.text_config.ple_layer_ids == [2]


def test_thinking_variants_route_by_checkpoint_name():
    """Thinking/Instruct variants share an architecture, so the family is selected by checkpoint name
    only; a variant must not declare the architecture (it would make the reverse lookup ambiguous),
    and each id must land on exactly the family the split declares."""
    routes = {
        'Qwen/Qwen3-VL-2B-Instruct': ('qwen3_vl', 'qwen3_vl'),
        'Qwen/Qwen3-VL-2B-Thinking': ('qwen3_vl_thinking', 'qwen3_vl_thinking'),
        'Qwen/Qwen3-VL-30B-A3B-Instruct': ('qwen3_vl_moe', 'qwen3_vl'),
        'Qwen/Qwen3-VL-30B-A3B-Thinking': ('qwen3_vl_moe_thinking', 'qwen3_vl_thinking'),
    }
    for model_id, (family, template) in routes.items():
        assert match_model_type(model_id) == family, model_id
        assert resolve_template(family) == template, family
    for family in ('qwen3_vl_thinking', 'qwen3_vl_moe_thinking'):
        assert get_model_loader(family).architectures == [], family
        # the MoE variant speaks the very template the dense one declares
        assert resolve_template(family) == 'qwen3_vl_thinking', family


# Family declarations


def test_reward_families_declare_the_seq_cls_head():
    """A reward family is a seq_cls head with num_labels=1 -- declared on the family so the
    head is built 1-wide without the user passing num_labels."""
    for model_type in ('qwen2_reward', 'internlm2_reward', 'qwen2_5_prm'):
        assert get_model_loader(model_type).is_reward is True, model_type
    assert get_model_loader('qwen2').is_reward is False


def test_bert_bge_families_declare_their_tasks():
    """The encoder families declare their task shape -- embedding for the gte pooler,
    reranker for the score head, plain bert carrying no default task."""
    assert get_model_loader('modern_bert_gte').task_type == 'embedding'
    assert get_model_loader('bge_reranker').task_type == 'reranker'
    assert get_model_loader('bert').task_type is None


def test_mamba_declares_its_version_gate():
    """The mamba family carries its hard requirement (transformers>=4.39.0 -- the version
    that ships MambaForCausalLM) so a too-old install fails the gate, not the forward."""
    assert get_model_loader('mamba').requires == ['transformers>=4.39.0']


@pytest.mark.parametrize('model_type', ['deepseek', 'chatglm4', 'baichuan_m1'])
def test_remote_code_families_declare_trust_remote_code(model_type):
    """Checkpoints whose code lives beside the config declare trust_remote_code; plain
    families stay False so a user's --trust_remote_code decision is never silently overridden."""
    assert get_model_loader(model_type).trust_remote_code is True
    assert get_model_loader('qwen2').trust_remote_code is False


def test_dynamic_module_loaders_declare_trust_remote_code():
    """Every ``@register_model`` class that calls ``get_class_from_dynamic_module`` executes the
    checkpoint's own code, so it must declare ``trust_remote_code = True`` -- the base then defaults
    the flag on for its config / processor / model loads."""
    import ast
    import pathlib

    import swift.dev.model.loader as loader_pkg

    flagged = []
    for path in sorted(pathlib.Path(loader_pkg.__file__).parent.glob('*.py')):
        for cls in (n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef)):
            registered = any(
                isinstance(d, ast.Name) and d.id == 'register_model'
                or isinstance(d, ast.Attribute) and d.attr == 'register_model' for d in cls.decorator_list)
            # ``get_class_from_dynamic_module(...)`` however it is spelled: a bare name, or ``transformers.``/
            # ``swift.dev.utils.`` in front of it
            uses_dynamic_module = any(
                isinstance(n, ast.Call) and (
                    isinstance(n.func, ast.Name) and n.func.id == 'get_class_from_dynamic_module'
                    or isinstance(n.func, ast.Attribute) and n.func.attr == 'get_class_from_dynamic_module')
                for n in ast.walk(cls))
            if not (registered and uses_dynamic_module):
                continue
            declared = [
                n.value.value if isinstance(n.value, ast.Constant) else getattr(n.value, 'value', None)
                for n in cls.body if isinstance(n, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == 'trust_remote_code' for t in n.targets)
            ]
            flagged.append((path.stem, cls.name, declared[0] if declared else None))
    assert flagged, 'no loader loads remote code dynamically any more: this test lost its subject'
    assert ('baichuan', 'BaichuanM1Loader', True) in flagged, flagged
    assert all(trust is True for *_, trust in flagged), flagged


@pytest.mark.parametrize(('model_type', 'expected'), [('qwen2', None), ('deepseek', True)])
def test_sampler_trust_remote_code_follows_only_a_declaring_loader(monkeypatch, model_type, expected):
    """A loader that declares trust_remote_code pins it True on every engine; a loader that
    does not leaves the key out, so each engine keeps its own default (VLLM True, transformers
    False) instead of being fed the loader's class default False."""
    from swift.dev.builder.sampler import build_sampler
    from swift.dev.config import ModelConfig

    captured = {}

    class Sampler:

        def __init__(self, model, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr('twinkle.sampler.TransformersSampler', Sampler)
    build_sampler(ModelConfig(model='m', model_type=model_type), backend='transformers')
    assert captured['engine_args'].get('trust_remote_code') is expected


# telechat copies special-token ids onto the processor


def test_telechat_copies_special_token_ids_from_generation_config(monkeypatch):
    """The TeleChat processor does not expose the chat control ids; the loader copies
    bos/eos/pad/user/bot off generation_config onto the processor after the base build."""
    import swift.dev.model.loader.telechat as telechat_module
    from swift.dev.model.loader.base import LoaderModelInfo, ModelLoader

    token_ids = {
        'bos_token_id': 1,
        'eos_token_id': 2,
        'pad_token_id': 3,
        'user_token_id': 100001,
        'bot_token_id': 100002
    }
    monkeypatch.setattr(ModelLoader, 'build_processor', lambda self, model_dir, config, **kw: SimpleNamespace())
    monkeypatch.setattr(telechat_module, 'GenerationConfig',
                        SimpleNamespace(from_pretrained=lambda model_dir: SimpleNamespace(**token_ids)))
    loader = get_model_loader('telechat')(LoaderModelInfo(model_type='telechat', model_dir='m'))
    processor = loader.build_processor('m', config=SimpleNamespace())
    for key, value in token_ids.items():
        assert getattr(processor, key) == value, key


# attn backend + load-kwarg seam


def test_resolve_megatron_attn_backend_maps_known_impls():
    """Megatron attention backends resolve by name; an unknown name is refused with the
    supported set instead of reaching mcore as a silently-wrong string."""
    from swift.dev.utils.naming import resolve_megatron_attn_backend
    assert resolve_megatron_attn_backend('flash').name == 'flash'
    assert resolve_megatron_attn_backend(None).name == 'flash'  # the unset default IS flash
    with pytest.raises(NotImplementedError, match='[Uu]nknown attn_impl'):
        resolve_megatron_attn_backend('bogus')


def test_set_load_kwarg_rejects_disagreement():
    """The load-kwargs seam -- a set value lands, None is a no-op (the default never
    overwrites a user's model_kwargs), and a DISAGREEMENT with model_kwargs is refused rather than
    silently last-wins (the seam max_memory/attn_implementation/torch_dtype all flow through)."""
    from swift.dev.builder.model import _set_load_kwarg

    kwargs: dict = {}
    _set_load_kwarg(kwargs, 'max_memory', {0: '10GiB'})
    assert kwargs['max_memory'] == {0: '10GiB'}
    _set_load_kwarg(kwargs, 'max_memory', None)
    assert kwargs['max_memory'] == {0: '10GiB'}, 'None must be a no-op, not an unset'
    with pytest.raises(ValueError, match='conflicts'):
        _set_load_kwarg(kwargs, 'max_memory', {0: '20GiB'})


# rope_scaling dual form


def _fake_loader_returning(config):
    """A ModelLoader stand-in whose build hooks hand back a real HF config object.

    It subclasses ModelLoader rather than duck-typing it: ``_build_hf_config`` calls
    ``type(loader)._compat_rope_scaling``, a family hook the base class carries, so a bare
    namespace would not have it.
    """
    from swift.dev.model.loader.base import ModelLoader

    class _FakeLoader(ModelLoader):

        def build_config(self, model_dir, **kwargs):
            return config

        def process_config(self, cfg):
            return cfg

    return _FakeLoader(None)  # model_info describes a checkpoint; these hooks never read it


def test_rope_scaling_name_maps_to_type_dict():
    """A bare strategy name maps to {'type': name}; a dict passes through; an unknown name
    is refused with the supported set (both forms end on the config)."""
    from transformers import Qwen2Config

    from swift.dev.builder.model import _build_hf_config
    from swift.dev.config import ModelConfig

    base = Qwen2Config(max_position_embeddings=512)

    model_config = ModelConfig(model='m', model_type='qwen2', rope_scaling='linear', max_model_len=1024)
    config = _build_hf_config(model_config, model_loader=_fake_loader_returning(base))
    assert config.rope_scaling['type'] == 'linear'

    model_config = ModelConfig(
        model='m', model_type='qwen2', rope_scaling={
            'type': 'yarn',
            'factor': 2.0
        }, max_model_len=1024)
    config = _build_hf_config(model_config, model_loader=_fake_loader_returning(base))
    assert config.rope_scaling['type'] == 'yarn'
    # the origin is DERIVED from the checkpoint when the dict omits it (the budget math needs it)
    assert config.rope_scaling['original_max_position_embeddings'] == 512

    model_config = ModelConfig(model='m', model_type='qwen2', rope_scaling='bogus', max_model_len=1024)
    with pytest.raises(ValueError, match='linear, dynamic, yarn'):
        _build_hf_config(model_config, model_loader=_fake_loader_returning(base))


# TrainableModel protocol across backends


def test_transformers_backend_satisfies_the_trainable_protocol():
    """Every backend model is a TrainableModel with a forward; the unsloth / sentence-transformers
    halves are pinned in their own env-guarded tests."""
    from swift.dev.model import TransformersModel
    from swift.dev.model.base import TrainableModel

    assert issubclass(TransformersModel, TrainableModel)
    assert callable(TransformersModel.forward)


@pytest.mark.requires_unsloth
def test_unsloth_backend_satisfies_the_trainable_protocol():
    from swift.dev.model import UnslothModel
    from swift.dev.model.base import TrainableModel

    assert issubclass(UnslothModel, TrainableModel)


@pytest.mark.requires_st
def test_sentence_transformers_backend_satisfies_the_trainable_protocol():
    from swift.dev.model import SentenceTransformerModel
    from swift.dev.model.base import TrainableModel

    assert issubclass(SentenceTransformerModel, TrainableModel)


# mixed precision derivation


def test_mixed_precision_follows_torch_dtype():
    """mixed_precision_for is the single source both backends read -- bf16 stays bf16,
    fp16 stays fp16, and an unset dtype derives the autocast default bf16."""
    from swift.dev.utils.naming import mixed_precision_for

    assert mixed_precision_for('bfloat16') == 'bf16'
    assert mixed_precision_for('float16') == 'fp16'
    assert mixed_precision_for(None) == 'bf16'  # the unset default


# adapter init / targeting


def test_all_linear_single_element_folds_to_the_bare_string():
    """['all-linear'] folds to 'all-linear' -- peft accepts the bare string but a 1-element
    list is a different (regex-list) meaning, so the fold is semantic, not cosmetic."""
    from swift.dev.builder.adapter import _resolve_target_modules

    assert _resolve_target_modules(
        __import__('swift.dev.config',
                   fromlist=['TunerConfig']).TunerConfig(target_modules=['all-linear'])) == 'all-linear'


def test_init_weights_string_parsing():
    """'true'/'false' become peft's bool; the named strategies pass through verbatim."""
    from swift.dev.builder.adapter import _resolve_init_weights
    from swift.dev.config import TunerConfig

    assert _resolve_init_weights(TunerConfig(init_weights='true')) is True
    assert _resolve_init_weights(TunerConfig(init_weights='false')) is False
    assert _resolve_init_weights(TunerConfig(init_weights='pissa')) == 'pissa'
    assert _resolve_init_weights(TunerConfig(init_weights='olora')) == 'olora'


@pytest.mark.parametrize('name, expected', [
    ('pissa', True),
    ('pissa_niter_4', True),
    ('corda', True),
    ('olora', True),
    ('lora_ga', True),
    ('loftq', True),
    ('gaussian', False),
    (True, False),
    (None, False),
])
def test_is_base_modifying_init_table(name, expected):
    """Exactly the strategies that read/rewrite the base weight at injection -- they make
    the adapter fit only the RESIDUAL base it produced, so merge/save must route them apart."""
    from swift.dev.builder.adapter import is_base_modifying_init

    assert is_base_modifying_init(name) is expected, name


def test_trainable_tokens_requires_indices():
    """trainable_tokens without indices is refused (peft would silently target nothing);
    with indices the config carries them and infers the embedding module."""
    from swift.dev.builder.adapter import _build_adapter_config
    from swift.dev.config import TunerConfig

    with pytest.raises(ValueError, match='requires trainable_token_indices'):
        _build_adapter_config(TunerConfig(tuner='trainable_tokens'))
    config = _build_adapter_config(TunerConfig(tuner='trainable_tokens', trainable_token_indices=[1, 2, 3]))
    assert config.token_indices == [1, 2, 3]
