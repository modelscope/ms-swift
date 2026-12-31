# Copyright (c) ModelScope Contributors. All rights reserved.
"""Hermetic family-loading smoke: tiny checkpoints built locally; no network, GPU or process group needed."""
import importlib.util
import os
import pytest
import sys
import torch

# Tiny checkpoint builders: real weights + tokenizer reduced to 2 layers / hidden 16 so they load on CPU
# while still exercising each family's real transformers classes and hooks.


def _save_tokenizer(directory):
    """A minimal fast tokenizer so ``build_processor`` has something real to load."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast
    tokenizer = Tokenizer(WordLevel({f'w{i}': i for i in range(64)}, unk_token='w0'))
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token='w0', pad_token='w0', bos_token_id=1,
        eos_token_id=2).save_pretrained(directory)


def _build_qwen2_5(directory):
    import transformers
    config = transformers.Qwen2Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=True)
    transformers.Qwen2ForCausalLM(config).save_pretrained(directory)
    _save_tokenizer(directory)
    return str(directory)


def _build_llama(directory):
    import transformers

    # pretraining_tp=2 is the tensor-parallel training artifact llama's process_config exists to undo.
    config = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
        pretraining_tp=2,
        tie_word_embeddings=True)
    transformers.LlamaForCausalLM(config).save_pretrained(directory)
    _save_tokenizer(directory)
    return str(directory)


def _build_gemma3_text(directory):
    import transformers
    config = transformers.Gemma3TextConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
        head_dim=8,
        tie_word_embeddings=True)
    transformers.Gemma3ForCausalLM(config).save_pretrained(directory)
    _save_tokenizer(directory)
    return str(directory)


def _build_qwen3_moe(directory):
    import transformers
    config = transformers.Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
        num_experts=4,
        num_experts_per_tok=2,
        head_dim=8,
        tie_word_embeddings=True,
        bos_token_id=1,
        eos_token_id=2)
    transformers.Qwen3MoeForCausalLM(config).save_pretrained(directory)
    _save_tokenizer(directory)
    return str(directory)


def _build_qwen2_5_vl(directory):
    import transformers
    text = dict(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        head_dim=8,
        tie_word_embeddings=True,
        bos_token_id=1,
        eos_token_id=2)
    vision = dict(
        depth=2,
        hidden_size=16,
        intermediate_size=32,
        num_heads=4,
        out_hidden_size=16,
        patch_size=2,
        temporal_patch_size=2,
        spatial_merge_size=2,
        in_channels=3)
    config = transformers.Qwen2_5_VLConfig(text_config=text, vision_config=vision)
    transformers.Qwen2_5_VLForConditionalGeneration(config).save_pretrained(directory)
    _save_tokenizer(directory)
    # The (pre)processor config makes build_processor take the AutoProcessor branch; the VL processor
    # needs an image and a video processor alongside the tokenizer.
    from transformers import PreTrainedTokenizerFast
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=os.path.join(str(directory), 'tokenizer.json'), unk_token='w0', pad_token='w0')
    video_cls = getattr(transformers, 'Qwen2_5_VLVideoProcessor', None) or transformers.Qwen2VLVideoProcessor
    transformers.Qwen2_5_VLProcessor(
        image_processor=transformers.Qwen2VLImageProcessor(), tokenizer=tokenizer,
        video_processor=video_cls()).save_pretrained(directory)
    return str(directory)


def _load(model_type, directory, **config_kwargs):
    """Resolve the family loader exactly as dev does, then construct through it. Returns (loader, model)."""
    from swift.dev.builder.model import _resolve_model_loader
    from swift.dev.config import ModelConfig
    from swift.dev.model import TransformersModel
    loader = _resolve_model_loader(ModelConfig(model=directory, model_type=model_type, **config_kwargs))
    model = TransformersModel(model_id=directory, model_loader=loader, mixed_precision='no')
    return loader, model


# ---- loader resolution: no construction, no download --------------------------------------------


def test_resolve_model_loader_honours_explicit_type_and_infers_from_id():
    """``model_type`` is authoritative; without it the family is inferred from the checkpoint name."""
    from swift.dev.builder.model import _resolve_model_loader
    from swift.dev.config import ModelConfig
    from swift.dev.model.loader import MODEL_MAPPING

    # An explicit model_type resolves even for a path that does not exist -- nothing is read off disk.
    loader = _resolve_model_loader(ModelConfig(model='/nonexistent/dir', model_type='qwen2_5'))
    assert type(loader) is MODEL_MAPPING['qwen2_5']
    # With no explicit type, a registered checkpoint id matches by basename.
    loader = _resolve_model_loader(ModelConfig(model='Qwen/Qwen2.5-7B-Instruct'))
    assert type(loader) is MODEL_MAPPING['qwen2_5']
    # An id no family claims resolves to None, so the caller falls back to the generic AutoModel path.
    assert _resolve_model_loader(ModelConfig(model='some-org/some-unknown-model')) is None


# ---- the six hooks, as a contract and by observable effect ---------------------------------------


def test_all_six_loader_hooks_fire_in_order(tmp_path):
    """``TransformersModel`` drives the loader through exactly its six construction hooks, in order."""
    from swift.dev.builder.model import _resolve_model_loader
    from swift.dev.config import ModelConfig
    from swift.dev.model import TransformersModel

    directory = _build_qwen2_5(tmp_path)
    base = _resolve_model_loader(ModelConfig(model=directory, model_type='qwen2_5'))
    calls = []

    class Recording(type(base)):
        """Same family loader, but each hook records that it ran before delegating."""

        def build_config(self, *args, **kwargs):
            calls.append('build_config')
            return super().build_config(*args, **kwargs)

        def process_config(self, *args, **kwargs):
            calls.append('process_config')
            return super().process_config(*args, **kwargs)

        def build_processor(self, *args, **kwargs):
            calls.append('build_processor')
            return super().build_processor(*args, **kwargs)

        def process_tokenizer(self, *args, **kwargs):
            calls.append('process_tokenizer')
            return super().process_tokenizer(*args, **kwargs)

        def build_model(self, *args, **kwargs):
            calls.append('build_model')
            return super().build_model(*args, **kwargs)

        def process_model(self, *args, **kwargs):
            calls.append('process_model')
            return super().process_model(*args, **kwargs)

    TransformersModel(model_id=directory, model_loader=Recording(base.model_info), mixed_precision='no')
    assert calls == [
        'build_config', 'process_config', 'build_processor', 'process_tokenizer', 'build_model', 'process_model'
    ]


def test_qwen2_5_family_loads_and_runs_a_forward(tmp_path):
    """The plain-LLM happy path: resolve -> load -> a real forward with finite logits."""
    from swift.dev.model.loader import MODEL_MAPPING

    directory = _build_qwen2_5(tmp_path)
    loader, model = _load('qwen2_5', directory)
    assert type(loader) is MODEL_MAPPING['qwen2_5']
    assert model.model.__class__.__name__ == 'Qwen2ForCausalLM'
    assert model._default_tokenizer is not None
    with torch.no_grad():
        outputs = model.model(input_ids=torch.tensor([[1, 2, 3, 4]]))
    # The loader gives Qwen2 its default eos '<|endoftext|>', absent from this fixture's 64-token
    # tokenizer, so it lands as added id 64 and the embedding is widened to cover it. The width
    # follows the tokenizer, not the checkpoint's declared vocab_size.
    from twinkle.utils.transformers_utils import unwrap_tokenizer
    assert outputs.logits.shape == (1, 4, len(unwrap_tokenizer(model._default_tokenizer)))
    assert torch.isfinite(outputs.logits).all()


def test_llama_process_config_forces_pretraining_tp_off(tmp_path):
    """``process_config`` undoes the tensor-parallel artifact the checkpoint ships with."""
    from transformers import LlamaConfig

    directory = _build_llama(tmp_path)
    assert LlamaConfig.from_pretrained(directory).pretraining_tp == 2  # present on disk
    _, model = _load('llama', directory)
    assert model.model.config.pretraining_tp == 1  # forced off by the loader hook


def test_gemma3_text_build_model_defaults_to_eager_attention(tmp_path):
    """Gemma-3 trains best with eager attention; ``build_model`` sets it unless the user picked one."""
    directory = _build_gemma3_text(tmp_path)
    _, model = _load('gemma3_text', directory)
    assert model.model.__class__.__name__ == 'Gemma3ForCausalLM'
    assert model.model.config._attn_implementation == 'eager'


def test_qwen3_moe_builds_expert_layers(tmp_path):
    """The MoE family loads its sparse expert blocks -- one per decoder layer."""
    directory = _build_qwen3_moe(tmp_path)
    loader, model = _load('qwen3_moe', directory)
    assert getattr(type(loader), 'is_moe', False) is True
    assert model.model.__class__.__name__ == 'Qwen3MoeForCausalLM'
    assert model.model.config.num_experts == 4
    expert_blocks = [name for name, _ in model.model.named_modules() if name.endswith('experts')]
    assert len(expert_blocks) == model.model.config.num_hidden_layers


def test_qwen2_5_vl_loads_multimodal_processor_and_installs_keep_alive(tmp_path):
    """The multimodal family: AutoProcessor branch for the processor, vision keep-alive on the model."""
    pytest.importorskip('qwen_vl_utils')  # build_processor/setup_environment hard-require it

    directory = _build_qwen2_5_vl(tmp_path)
    loader, model = _load('qwen2_5_vl', directory)
    assert type(loader).is_multimodal is True
    assert model.model.__class__.__name__ == 'Qwen2_5_VLForConditionalGeneration'
    # A (pre)processor config on disk makes build_processor pick AutoProcessor -> the VL processor.
    assert model._default_tokenizer.__class__.__name__ == 'Qwen2_5_VLProcessor'
    # Vision keep-alive lives on the data side: the loader builds a MultimodalGraphAdapter (consumed by
    # InputProcessor at collate time), driven by model_arch.vision_tower / aligner.
    adapter = loader.build_multimodal_graph_adapter(model._default_tokenizer, model.model.config)
    assert adapter is not None
    assert loader.model_arch.vision_tower == ['model.visual']
    assert loader.model_arch.aligner == ['model.visual.merger']


# ---- Megatron: the same loader, exercised on its config path only --------------------------------


def test_megatron_config_path_runs_loader_build_and_process_config(tmp_path):
    """The Megatron path builds its HF config through the same loader hooks (build_config + process_config).

    Full MegatronModel construction needs mcore + Ray + a device mesh, so only the config path is smoked.
    """
    from swift.dev.builder.model import _build_hf_config, _resolve_model_loader
    from swift.dev.config import ModelConfig
    from swift.dev.utils import HfConfigFactory

    directory = _build_llama(tmp_path)
    model_config = ModelConfig(model=directory, model_type='llama', max_model_len=4096, rope_scaling='linear')
    loader = _resolve_model_loader(model_config)
    config = _build_hf_config(model_config, loader)

    assert config.__class__.__name__ == 'LlamaConfig'
    assert config.pretraining_tp == 1  # process_config ran on the megatron path too
    assert HfConfigFactory.get_max_model_len(config) == 4096
    rope_scaling = HfConfigFactory.get_config_attr(config, 'rope_scaling')
    assert rope_scaling['type'] == 'linear'
    assert rope_scaling['factor'] == 64.0  # ceil(4096 / 64 declared max positions)


# Declared class candidates and the ``prepare`` seam: ordered fallback with named refusals, dtype/attn
# threading, and ASR package-before-native import ordering.


def test_ordered_class_candidates_resolve_first_available_and_name_every_refusal():
    from swift.dev.model.loader.base import ModelLoader, _import_candidates

    cls = _import_candidates(('no_such_pkg:X', 'transformers.models.deepseek_v3:DeepseekV3Config'), ModelLoader,
                             'config_cls')
    assert cls.__name__ == 'DeepseekV3Config'
    with pytest.raises(ImportError) as excinfo:
        _import_candidates(('no_such_pkg:X', 'transformers:NoSuchClass'), ModelLoader, 'config_cls')
    message = str(excinfo.value)
    assert 'ModelLoader.config_cls' in message
    assert 'no_such_pkg:X' in message and 'transformers:NoSuchClass' in message


def test_deepseek_v32_declares_its_config_fallback(tmp_path, monkeypatch):
    from transformers.models.deepseek_v32 import DeepseekV32Config

    from swift.dev.model.loader import MODEL_MAPPING

    directory = _build_llama(tmp_path)
    seen = {}
    origin = DeepseekV32Config.from_pretrained

    def spy(cls, *args, **kwargs):
        seen.update(kwargs)
        return origin(*args, **kwargs)

    monkeypatch.setattr(DeepseekV32Config, 'from_pretrained', classmethod(spy))
    loader = MODEL_MAPPING['deepseek_v32'].from_model_dir(directory)
    config = loader.build_config(directory)
    assert type(config) is DeepseekV32Config  # first candidate wins where it exists
    assert seen['trust_remote_code'] is True  # the family declaration, not an override, supplies it


def test_prepare_runs_the_config_then_processor_hooks_with_dtype_and_attn(tmp_path):
    from swift.dev.model.loader import MODEL_MAPPING

    directory = _build_qwen2_5(tmp_path)
    base = MODEL_MAPPING['qwen2_5']
    calls, config_kwargs = [], {}

    class Recording(base):

        def build_config(self, *args, **kwargs):
            calls.append('build_config')
            config_kwargs.update(kwargs)
            return super().build_config(*args, **kwargs)

        def process_config(self, *args, **kwargs):
            calls.append('process_config')
            return super().process_config(*args, **kwargs)

        def build_processor(self, *args, **kwargs):
            calls.append('build_processor')
            return super().build_processor(*args, **kwargs)

        def process_tokenizer(self, *args, **kwargs):
            calls.append('process_tokenizer')
            return super().process_tokenizer(*args, **kwargs)

    config, processor = Recording.from_model_dir(directory).prepare(
        directory, torch_dtype=torch.bfloat16, attn_implementation='flash_attn')
    assert calls == ['build_config', 'process_config', 'build_processor', 'process_tokenizer']
    assert 'trust_remote_code' not in config_kwargs  # None = let the family declaration decide
    assert config.torch_dtype == torch.bfloat16
    assert config._attn_implementation == 'flash_attention_2'  # dev's alias resolved for transformers
    assert 'past_key_values' in config.keys_to_ignore_at_inference
    from transformers import PreTrainedTokenizerBase

    assert isinstance(processor, PreTrainedTokenizerBase)  # the family's own tokenizer class

    config_kwargs.clear()
    Recording.from_model_dir(directory).prepare(directory, trust_remote_code=True)
    assert config_kwargs['trust_remote_code'] is True


_ASR_DIR = '/mnt/workspace/.cache/modelscope/hub/models/Qwen--Qwen3-ASR-1.7B/snapshots/master'


def _asr_loader_directory(tmp_path):
    """The cached real checkpoint when present, else a config-only stand-in with the same model_type."""
    if os.path.isdir(_ASR_DIR):
        return _ASR_DIR
    import json

    # Callers pass either tmp_path itself or a subdirectory of it; create it before writing.
    os.makedirs(tmp_path, exist_ok=True)
    (tmp_path / 'config.json').write_text(json.dumps({'model_type': 'qwen3_asr'}))
    return str(tmp_path)


def test_asr_refuses_hf_loading_before_any_weight_read_without_its_package(tmp_path, monkeypatch):
    """Main env: transformers has a native ``qwen3_asr`` registration, ``qwen_asr`` is not installed."""
    pytest.importorskip('transformers.models.qwen3_asr')  # the native fallback under test
    assert importlib.util.find_spec('qwen_asr') is None

    from swift.dev.model.loader import MODEL_MAPPING

    directory = _asr_loader_directory(tmp_path)
    loader = MODEL_MAPPING['qwen3_asr'].from_model_dir(directory)
    config = loader.build_config(directory)  # sampler setup keeps working off the native registration
    assert type(config).__module__.startswith('transformers.')

    def no_weight_read(*args, **kwargs):
        raise AssertionError('from_pretrained must not be reached: the native class cannot load this layout')

    monkeypatch.setattr('transformers.PreTrainedModel.from_pretrained', no_weight_read)
    for build in (lambda: loader.build_model(directory, config, None),
                  lambda: loader.build_model_from_config(config, None)):
        with pytest.raises(ImportError, match=r'Qwen3ASRLoader\.model_cls.*qwen_asr'):
            build()


def test_asr_build_config_tries_the_package_before_the_native_registration(tmp_path, monkeypatch):
    """A both-present environment imports ``qwen_asr`` first, so config and model_cls share one source."""
    pytest.importorskip('transformers.models.qwen3_asr')
    package = tmp_path / 'qwen_asr'
    package.mkdir()
    marker = tmp_path / 'imported'
    (package / '__init__.py').write_text(f'import pathlib; pathlib.Path({str(marker)!r}).touch()\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, 'qwen_asr', raising=False)

    from swift.dev.model.loader import MODEL_MAPPING

    directory = _asr_loader_directory(tmp_path / 'ckpt')
    loader = MODEL_MAPPING['qwen3_asr'].from_model_dir(directory)
    config = loader.build_config(directory)
    monkeypatch.delitem(sys.modules, 'qwen_asr', raising=False)  # the stand-in must not leak to other tests
    assert marker.exists(), 'the package must be imported before the config is resolved'
    assert type(config).__module__.startswith('transformers.')  # a package that registers nothing:
    # the native class is what transformers resolves -- the point is the ORDER, not the winner.


def test_builder_applies_rope_and_dtype_on_the_prepared_loader_config(tmp_path):
    from swift.dev.builder.model import load_model_processor
    from swift.dev.config import ModelConfig
    from swift.dev.utils import HfConfigFactory

    directory = _build_qwen2_5(tmp_path)
    model_config = ModelConfig(
        model=directory, model_type='qwen2_5', torch_dtype='bfloat16', max_model_len=128, rope_scaling='linear')
    model, processor = load_model_processor(model_config, load_model=False)
    assert model is None
    config = processor.model_info.config
    assert config.torch_dtype == torch.bfloat16
    assert HfConfigFactory.get_config_attr(config, 'rope_scaling')['type'] == 'linear'
    assert HfConfigFactory.get_config_attr(config, 'rope_scaling')['factor'] == 2.0  # ceil(128 / 64)


def test_omni_process_model_initializes_missing_inference_ignore_keys(monkeypatch):
    """Some transformers 5.x Omni configs omit ``keys_to_ignore_at_inference``; the loader hook must
    initialize it on the outer and thinker configs without duplicating entries."""
    from transformers import Qwen2_5OmniConfig
    from types import SimpleNamespace

    from swift.dev.model.loader.base import ModelLoader
    from swift.dev.model.loader.qwen import _QwenOmniLoader

    config = Qwen2_5OmniConfig()
    if hasattr(config, 'keys_to_ignore_at_inference'):
        pytest.skip('this transformers version declares keys_to_ignore_at_inference')

    class _Thinker:

        def generate(self, *args, **kwargs):
            pass

        def get_input_embeddings(self, *args, **kwargs):
            pass

        def gradient_checkpointing_enable(self, *args, **kwargs):
            pass

        def forward(self, *args, **kwargs):
            pass

    monkeypatch.setattr(ModelLoader, 'process_model', lambda self, model: model)
    model = SimpleNamespace(config=config, thinker=_Thinker())
    loader = _QwenOmniLoader.from_model_dir('/unused')
    loader.process_model(model)
    loader.process_model(model)
    for cfg in (config, config.thinker_config):
        assert cfg.keys_to_ignore_at_inference.count('hidden_states') == 1
        assert cfg.keys_to_ignore_at_inference.count('attention_mask') == 1
    assert model.config.talker_config.pad_token_id is None


def test_qwen2_audio_model_arch_follows_transformers_layout(monkeypatch):
    """The declared 4.x transformers range keeps towers at top level; 5.x uses the ``model.`` prefix."""
    from swift.dev.model.loader.qwen import Qwen2AudioLoader

    loader = Qwen2AudioLoader(None)
    for transformer_version, prefix in [('4.46.3', ''), ('5.20.0', 'model.')]:
        monkeypatch.setattr(sys.modules['transformers'], '__version__', transformer_version)
        arch = loader.model_arch
        assert arch.language_model == [f'{prefix}language_model']
        assert arch.aligner == [f'{prefix}multi_modal_projector']
        assert arch.vision_tower == [f'{prefix}audio_tower']


def test_minicpm_remote_forward_routes_media_kwargs_to_remote_forward():
    from swift.dev.model.loader.minicpm import _install_remote_forward

    class _FakeLLM:

        def forward(self, **kwargs):
            return 'llm', kwargs

    class _FakeModel:

        def __init__(self):
            self.llm = _FakeLLM()
            self.calls = []

        def forward(self, data=None, **kwargs):
            self.calls.append((data, kwargs))
            return 'remote', data, kwargs

    model = _FakeModel()
    _install_remote_forward(model)
    audio_features = torch.ones(1, 80, 3)
    result = model.forward(input_ids=[1], pixel_values=[[]], tgt_sizes=None, audio_features=audio_features)
    assert result[0] == 'remote'
    data = result[1]
    assert data['pixel_values'] == [[]]
    assert data['tgt_sizes'] is None
    assert data['audio_features'] is audio_features
    assert 'pixel_values' not in result[2]
    assert model.forward(input_ids=[1]) == ('llm', {'input_ids': [1]})
    assert model.forward(data={'input_ids': [2]}) == ('remote', {'input_ids': [2]}, {})
    assert model.calls[-1] == ({'input_ids': [2]}, {})
