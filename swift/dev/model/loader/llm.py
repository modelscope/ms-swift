# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from .base import ModelLoader, register_model


@register_model
class GrokLoader(ModelLoader):
    """Grok-1: the checkpoint ships no tokenizer; it is pulled from a separate repo."""

    model_type = 'grok'
    model_cls = 'transformers:AutoModelForCausalLM'
    trust_remote_code = True
    architectures = ['Grok1ModelForCausalLM']
    template = 'default'
    is_moe = True
    models = [('colossalai/grok-1-pytorch', 'hpcai-tech/grok-1')]

    def build_processor(self, model_dir: str, config, **kwargs):
        from swift.dev.utils import safe_snapshot_download

        tokenizer_dir = safe_snapshot_download('AI-ModelScope/grok-1-tokenizer', download_model=False, check_local=True)
        return super().build_processor(tokenizer_dir, config, **kwargs)


@register_model
class PolyLMLoader(ModelLoader):
    """PolyLM (GPT2 arch): needs the slow sentencepiece tokenizer (``use_fast=False``)."""

    model_type = 'polylm'
    model_cls = 'transformers:AutoModelForCausalLM'
    trust_remote_code = True
    architectures = ['GPT2LMHeadModel']
    template = 'default'
    models = [('damo/nlp_polylm_13b_text_generation', 'DAMO-NLP-MT/polylm-13b')]

    def build_processor(self, model_dir: str, config, **kwargs):
        kwargs.setdefault('use_fast', False)
        kwargs.setdefault('legacy', True)
        return super().build_processor(model_dir, config, **kwargs)


@register_model
class Yuan2Loader(ModelLoader):
    """Yuan2: eos is ``<eod>`` with no added bos/eos, plus a fixed set of sentinel/FIM tokens."""

    model_type = 'yuan2'
    model_cls = 'transformers:AutoModelForCausalLM'
    trust_remote_code = True
    architectures = ['YuanForCausalLM']
    template = 'yuan'
    models = [
        ('IEITYuan/Yuan2.0-2B-hf', 'IEITYuan/Yuan2-2B-hf'),
        ('IEITYuan/Yuan2.0-51B-hf', 'IEITYuan/Yuan2-51B-hf'),
        ('IEITYuan/Yuan2.0-102B-hf', 'IEITYuan/Yuan2-102B-hf'),
        ('IEITYuan/Yuan2-2B-Janus-hf', 'IEITYuan/Yuan2-2B-Janus-hf'),
        ('IEITYuan/Yuan2-M32-hf', 'IEITYuan/Yuan2-M32-hf'),
    ]

    def build_processor(self, model_dir: str, config, **kwargs):
        kwargs.setdefault('add_eos_token', False)
        kwargs.setdefault('add_bos_token', False)
        kwargs.setdefault('eos_token', '<eod>')
        kwargs.setdefault('legacy', True)
        return super().build_processor(model_dir, config, **kwargs)

    def process_tokenizer(self, tokenizer):
        tokenizer.add_tokens(
            [
                '<sep>',
                '<pad>',
                '<mask>',
                '<predict>',
                '<FIM_SUFFIX>',
                '<FIM_PREFIX>',
                '<FIM_MIDDLE>',
                '<commit_before>',
                '<commit_msg>',
                '<commit_after>',
                '<jupyter_start>',
                '<jupyter_text>',
                '<jupyter_code>',
                '<jupyter_output>',
                '<empty_output>',
            ],
            special_tokens=True,
        )
        return tokenizer


@register_model
class OrionLoader(ModelLoader):
    model_type = 'orion'
    model_cls = 'transformers:AutoModelForCausalLM'
    trust_remote_code = True
    architectures = ['OrionForCausalLM']
    template = 'orion'
    models = [
        ('OrionStarAI/Orion-14B-Chat', 'OrionStarAI/Orion-14B-Chat'),
        ('OrionStarAI/Orion-14B-Base', 'OrionStarAI/Orion-14B-Base'),
    ]


@register_model
class DbrxLoader(ModelLoader):
    model_type = 'dbrx'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['DbrxForCausalLM']
    template = 'dbrx'
    requires = ['transformers>=4.36']
    is_moe = True
    models = [
        ('AI-ModelScope/dbrx-base', 'databricks/dbrx-base'),
        ('AI-ModelScope/dbrx-instruct', 'databricks/dbrx-instruct'),
    ]


@register_model
class BlueLMLoader(ModelLoader):
    model_type = 'bluelm'
    model_cls = 'transformers:AutoModelForCausalLM'
    trust_remote_code = True
    architectures = ['BlueLMForCausalLM']
    template = 'bluelm'
    models = [
        ('vivo-ai/BlueLM-7B-Chat-32K', 'vivo-ai/BlueLM-7B-Chat-32K'),
        ('vivo-ai/BlueLM-7B-Chat', 'vivo-ai/BlueLM-7B-Chat'),
        ('vivo-ai/BlueLM-7B-Base-32K', 'vivo-ai/BlueLM-7B-Base-32K'),
        ('vivo-ai/BlueLM-7B-Base', 'vivo-ai/BlueLM-7B-Base'),
    ]


@register_model
class SeqGPTLoader(ModelLoader):
    """SeqGPT-560M (Bloom arch)."""

    model_type = 'seggpt'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['BloomForCausalLM']
    template = 'default'
    models = [('damo/nlp_seqgpt-560m', 'DAMO-NLP/SeqGPT-560M')]


@register_model
class XverseLoader(ModelLoader):
    """XVERSE dense; reverse-lookup owner for ``XverseForCausalLM`` (the MoE checkpoint declares the
    same architecture, so it is a template-less variant distinguished by id)."""

    model_type = 'xverse'
    model_cls = 'transformers:AutoModelForCausalLM'
    trust_remote_code = True
    architectures = ['XverseForCausalLM']
    template = 'xverse'
    models = [
        ('xverse/XVERSE-7B-Chat', 'xverse/XVERSE-7B-Chat'),
        ('xverse/XVERSE-7B', 'xverse/XVERSE-7B'),
        ('xverse/XVERSE-13B', 'xverse/XVERSE-13B'),
        ('xverse/XVERSE-13B-Chat', 'xverse/XVERSE-13B-Chat'),
        ('xverse/XVERSE-65B', 'xverse/XVERSE-65B'),
        ('xverse/XVERSE-65B-2', 'xverse/XVERSE-65B-2'),
        ('xverse/XVERSE-65B-Chat', 'xverse/XVERSE-65B-Chat'),
        ('xverse/XVERSE-13B-256K', 'xverse/XVERSE-13B-256K'),
    ]


@register_model
class XverseMoeLoader(XverseLoader):
    model_type = 'xverse_moe'
    architectures = []
    is_moe = True
    models = [('xverse/XVERSE-MoE-A4.2B', 'xverse/XVERSE-MoE-A4.2B')]


@register_model
class C4aiLoader(ModelLoader):
    """Command-R (Cohere arch); reverse-lookup owner for ``CohereForCausalLM`` (aya shares it)."""

    model_type = 'c4ai'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['CohereForCausalLM']
    template = 'c4ai'
    requires = ['transformers>=4.39']
    models = [
        ('AI-ModelScope/c4ai-command-r-v01', 'CohereForAI/c4ai-command-r-v01'),
        ('AI-ModelScope/c4ai-command-r-plus', 'CohereForAI/c4ai-command-r-plus'),
    ]


@register_model
class AyaLoader(C4aiLoader):
    model_type = 'aya'
    architectures = []
    template = 'aya'
    requires = ['transformers>=4.44.0']
    models = [
        ('AI-ModelScope/aya-expanse-8b', 'CohereForAI/aya-expanse-8b'),
        ('AI-ModelScope/aya-expanse-32b', 'CohereForAI/aya-expanse-32b'),
    ]


@register_model
class LingLoader(ModelLoader):
    """Ling v1 (BailingMoe); remote-code."""

    model_type = 'ling'
    model_cls = 'transformers:AutoModelForCausalLM'
    trust_remote_code = True
    architectures = ['BailingMoeForCausalLM']
    template = 'ling'
    is_moe = True
    models = [
        ('inclusionAI/Ling-lite', 'inclusionAI/Ling-lite'),
        ('inclusionAI/Ling-plus', 'inclusionAI/Ling-plus'),
        ('inclusionAI/Ling-lite-base', 'inclusionAI/Ling-lite-base'),
        ('inclusionAI/Ling-plus-base', 'inclusionAI/Ling-plus-base'),
    ]


@register_model
class BailingMoeLoader(ModelLoader):
    """Ling/Ring 2.0 (BailingMoeV2); remote-code. Base group is the ``ling2`` template."""

    model_type = 'bailing_moe'
    model_cls = 'transformers:AutoModelForCausalLM'
    trust_remote_code = True
    architectures = ['BailingMoeV2ForCausalLM']
    template = 'ling2'
    is_moe = True
    models = [
        ('inclusionAI/Ling-mini-2.0', 'inclusionAI/Ling-mini-2.0'),
        ('inclusionAI/Ling-mini-base-2.0', 'inclusionAI/Ling-mini-base-2.0'),
        ('inclusionAI/Ling-1T', 'inclusionAI/Ling-1T'),
    ]


@register_model
class RingMoeLoader(BailingMoeLoader):
    model_type = 'ring_moe'
    architectures = []
    template = 'ring2'
    models = [('inclusionAI/Ring-mini-2.0', 'inclusionAI/Ring-mini-2.0')]


@register_model
class BailingHybridLoader(ModelLoader):
    """Ling/Ring 2.5-2.6 (BailingMoeV2_5); remote-code. Base group is the ``ling2`` template."""

    model_type = 'bailing_hybrid'
    model_cls = 'transformers:AutoModelForCausalLM'
    trust_remote_code = True
    architectures = ['BailingMoeV2_5ForCausalLM']
    template = 'ling2'
    is_moe = True
    models = [
        ('inclusionAI/Ling-2.5-1T', 'inclusionAI/Ling-2.5-1T'),
        ('inclusionAI/Ling-2.6-1T', 'inclusionAI/Ling-2.6-1T'),
        ('inclusionAI/Ling-2.6-flash', 'inclusionAI/Ling-2.6-flash'),
    ]


@register_model
class RingHybridLoader(BailingHybridLoader):
    model_type = 'ring_hybrid'
    architectures = []
    template = 'ring2_5'
    models = [
        ('inclusionAI/Ring-2.5-1T', 'inclusionAI/Ring-2.5-1T'),
        ('inclusionAI/Ring-2.6-1T', 'inclusionAI/Ring-2.6-1T'),
    ]


@register_model
class MiMoLoader(ModelLoader):
    """MiMo-7B; remote-code. Base group borrows the ``qwen`` template."""

    model_type = 'mimo'
    model_cls = 'transformers:AutoModelForCausalLM'
    trust_remote_code = True
    architectures = ['MiMoForCausalLM']
    template = 'qwen'
    requires = ['transformers>=4.37']
    models = [
        ('XiaomiMiMo/MiMo-7B-Base', 'XiaomiMiMo/MiMo-7B-Base'),
        ('XiaomiMiMo/MiMo-7B-SFT', 'XiaomiMiMo/MiMo-7B-SFT'),
        ('XiaomiMiMo/MiMo-7B-RL-Zero', 'XiaomiMiMo/MiMo-7B-RL-Zero'),
        ('XiaomiMiMo/MiMo-7B-RL', 'XiaomiMiMo/MiMo-7B-RL'),
    ]

    def process_config(self, config):
        config = super().process_config(config)
        self._mimo_rope_parameters = getattr(config, 'rope_parameters', None)
        return config

    def _restore_rope_parameters(self, config):
        # The remote modeling subclasses native transformers layers whose rotary embedding reads
        # config.rope_parameters unconditionally. postprocess_load_config's 4.x compat step nulled
        # it after process_config ran (rope_scaling aliases rope_parameters in 5.x), so put the
        # checkpoint's own dict back before construction rather than letting the layer see None.
        if getattr(config, 'rope_parameters', None) is None:
            params = getattr(self, '_mimo_rope_parameters', None)
            if params is not None:
                config.rope_parameters = dict(params)

    def build_model(self, model_dir, config, processor, **kwargs):
        self._restore_rope_parameters(config)
        return super().build_model(model_dir, config, processor, **kwargs)

    def build_model_from_config(self, config, processor, **kwargs):
        self._restore_rope_parameters(config)
        return super().build_model_from_config(config, processor, **kwargs)


@register_model
class MiMoRLLoader(MiMoLoader):
    model_type = 'mimo_rl'
    architectures = []
    template = 'mimo_rl'
    models = [('XiaomiMiMo/MiMo-7B-RL-0530', 'XiaomiMiMo/MiMo-7B-RL-0530')]


@register_model
class Dots1Loader(ModelLoader):
    model_type = 'dots1'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['Dots1ForCausalLM']
    template = 'dots1'
    requires = ['transformers>=4.53']
    is_moe = True
    models = [
        ('rednote-hilab/dots.llm1.base', 'rednote-hilab/dots.llm1.base'),
        ('rednote-hilab/dots.llm1.inst', 'rednote-hilab/dots.llm1.inst'),
    ]


@register_model
class HunyuanMoeLoader(ModelLoader):
    model_type = 'hunyuan'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['HunYuanMoEV1ForCausalLM']
    template = 'hunyuan_moe'
    is_moe = True
    models = [('Tencent-Hunyuan/Hunyuan-A13B-Instruct', 'tencent/Hunyuan-A13B-Instruct')]


@register_model
class HunyuanV1DenseLoader(ModelLoader):
    model_type = 'hunyuan_v1_dense'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['HunYuanDenseV1ForCausalLM']
    template = 'hunyuan'
    requires = ['transformers>=4.55.0.dev0']
    models = [
        ('Tencent-Hunyuan/Hunyuan-0.5B-Instruct', 'tencent/Hunyuan-0.5B-Instruct'),
        ('Tencent-Hunyuan/Hunyuan-1.8B-Instruct', 'tencent/Hunyuan-1.8B-Instruct'),
        ('Tencent-Hunyuan/Hunyuan-4B-Instruct', 'tencent/Hunyuan-4B-Instruct'),
        ('Tencent-Hunyuan/Hunyuan-7B-Instruct', 'tencent/Hunyuan-7B-Instruct'),
        ('Tencent-Hunyuan/Hunyuan-0.5B-Pretrain', 'tencent/Hunyuan-0.5B-Pretrain'),
        ('Tencent-Hunyuan/Hunyuan-1.8B-Pretrain', 'tencent/Hunyuan-1.8B-Pretrain'),
        ('Tencent-Hunyuan/Hunyuan-4B-Pretrain', 'tencent/Hunyuan-4B-Pretrain'),
        ('Tencent-Hunyuan/Hunyuan-7B-Pretrain', 'tencent/Hunyuan-7B-Pretrain'),
        # quantized releases (same architecture/template; the quant config rides in the checkpoint)
        ('Tencent-Hunyuan/Hunyuan-0.5B-Instruct-FP8', 'tencent/Hunyuan-0.5B-Instruct-FP8'),
        ('Tencent-Hunyuan/Hunyuan-1.8B-Instruct-FP8', 'tencent/Hunyuan-1.8B-Instruct-FP8'),
        ('Tencent-Hunyuan/Hunyuan-4B-Instruct-FP8', 'tencent/Hunyuan-4B-Instruct-FP8'),
        ('Tencent-Hunyuan/Hunyuan-7B-Instruct-FP8', 'tencent/Hunyuan-7B-Instruct-FP8'),
        ('Tencent-Hunyuan/Hunyuan-0.5B-Instruct-AWQ-Int4', 'tencent/Hunyuan-0.5B-Instruct-AWQ-Int4'),
        ('Tencent-Hunyuan/Hunyuan-1.8B-Instruct-AWQ-Int4', 'tencent/Hunyuan-1.8B-Instruct-AWQ-Int4'),
        ('Tencent-Hunyuan/Hunyuan-4B-Instruct-AWQ-Int4', 'tencent/Hunyuan-4B-Instruct-AWQ-Int4'),
        ('Tencent-Hunyuan/Hunyuan-7B-Instruct-AWQ-Int4', 'tencent/Hunyuan-7B-Instruct-AWQ-Int4'),
        ('Tencent-Hunyuan/Hunyuan-0.5B-Instruct-GPTQ-Int4', 'tencent/Hunyuan-0.5B-Instruct-GPTQ-Int4'),
        ('Tencent-Hunyuan/Hunyuan-1.8B-Instruct-GPTQ-Int4', 'tencent/Hunyuan-1.8B-Instruct-GPTQ-Int4'),
        ('Tencent-Hunyuan/Hunyuan-4B-Instruct-GPTQ-Int4', 'tencent/Hunyuan-4B-Instruct-GPTQ-Int4'),
        ('Tencent-Hunyuan/Hunyuan-7B-Instruct-GPTQ-Int4', 'tencent/Hunyuan-7B-Instruct-GPTQ-Int4'),
    ]


@register_model
class HyV3PreviewLoader(ModelLoader):
    """Hunyuan v3 preview; remote-code (``HYV3ForCausalLM`` not in transformers 5.5) and its own
    ``hy_v3_preview`` template. The reverse-lookup owner for the arch."""

    model_type = 'hy_v3_preview'
    model_cls = 'transformers:AutoModelForCausalLM'
    trust_remote_code = True
    architectures = ['HYV3ForCausalLM']
    template = 'hy_v3_preview'
    requires = ['transformers>=5.6.0']
    is_moe = True
    models = [
        ('Tencent-Hunyuan/Hy3-preview', 'tencent/Hy3-preview'),
        ('Tencent-Hunyuan/Hy3-preview-Base', 'tencent/Hy3-preview-Base'),
    ]


@register_model
class HyV3Loader(HyV3PreviewLoader):
    model_type = 'hy_v3'
    architectures = []
    template = 'hy_v3'
    models = [
        ('Tencent-Hunyuan/Hy3', 'tencent/Hy3'),
        ('Tencent-Hunyuan/Hy3-FP8', 'tencent/Hy3-FP8'),
    ]


@register_model
class GptOssLoader(ModelLoader):
    """gpt-oss: ``ignore_patterns`` skips the non-HF ``metal/`` and ``original/`` weight dirs."""

    model_type = 'gpt_oss'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['GptOssForCausalLM']
    template = 'gpt_oss'
    requires = ['transformers>=4.55']
    ignore_patterns = ['metal/', 'original/']
    is_moe = True
    models = [
        ('openai-mirror/gpt-oss-20b', 'openai/gpt-oss-20b'),
        ('openai-mirror/gpt-oss-120b', 'openai/gpt-oss-120b'),
    ]


@register_model
class LongCatLoader(ModelLoader):
    model_type = 'longchat'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['LongcatFlashForCausalLM']
    template = 'longchat'
    requires = ['transformers>=4.54,<4.56']
    is_moe = True
    models = [
        ('meituan-longcat/LongCat-Flash-Chat', 'meituan-longcat/LongCat-Flash-Chat'),
        ('meituan-longcat/LongCat-Flash-Chat-FP8', 'meituan-longcat/LongCat-Flash-Chat-FP8'),
    ]


@register_model
class YoutuLLMLoader(ModelLoader):
    model_type = 'youtu_llm'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['YoutuForCausalLM']
    template = 'youtu_llm'
    requires = ['transformers>=4.56']
    models = [
        ('Tencent-YouTu-Research/Youtu-LLM-2B', 'tencent/Youtu-LLM-2B'),
        ('Tencent-YouTu-Research/Youtu-LLM-2B-Base', 'tencent/Youtu-LLM-2B-Base'),
    ]


@register_model
class OlmoeLoader(ModelLoader):
    """OLMoE; reverse-lookup owner for ``OlmoeForCausalLM``. Base group is the 0125 ``olmoe``
    template; the 0924 checkpoints use their own."""

    model_type = 'olmoe'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['OlmoeForCausalLM']
    template = 'olmoe'
    is_moe = True
    models = [
        ('allenai/OLMoE-1B-7B-0125', 'allenai/OLMoE-1B-7B-0125'),
        ('allenai/OLMoE-1B-7B-0125-Instruct', 'allenai/OLMoE-1B-7B-0125-Instruct'),
    ]


@register_model
class Olmoe0924Loader(OlmoeLoader):
    model_type = 'olmoe_0924'
    architectures = []
    template = 'olmoe_0924'
    models = [
        ('allenai/OLMoE-1B-7B-0924', 'allenai/OLMoE-1B-7B-0924'),
        ('allenai/OLMoE-1B-7B-0924-Instruct', 'allenai/OLMoE-1B-7B-0924-Instruct'),
        ('allenai/OLMoE-1B-7B-0924-SFT', 'allenai/OLMoE-1B-7B-0924-SFT'),
    ]


@register_model
class FlintLoader(ModelLoader):
    """Flint (Recursive): transformers>=5.21 ships the architecture in ``transformers.models.flint``,
    including the checkpoint conversion that turns the released ``self_attn.softmax_offset`` and
    per-expert ``mlp.experts.{i}.{gate,up,down}_proj`` weights into its ``sinks`` and stacked
    experts, so only the family and its chat template are declared here."""

    model_type = 'flint'
    model_cls = 'transformers:FlintForCausalLM'
    architectures = ['FlintForCausalLM']
    template = 'flint'
    requires = ['transformers>=5.21']
    models = ['RecursiveSI/flint']


@register_model
class Olmo3Loader(ModelLoader):
    """Olmo3 Think: ``Olmo3ForCausalLM`` with the official Think chat template. Packed and
    padding-free paths do not preserve its separate sliding-window / full-attention masks, which the
    template refuses."""

    model_type = 'olmo3'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['Olmo3ForCausalLM']
    template = 'olmo3'
    requires = ['transformers>=4.57']
    # The official chat template ships as its own file next to the tokenizer.
    additional_saved_files = ['chat_template.jinja']
    models = ['allenai/Olmo-3-7B-Think']

    @staticmethod
    def postprocess_load_config(config, *, torch_dtype=None, attn_impl=None):
        from transformers.utils import is_torch_npu_available

        if is_torch_npu_available():
            # HF's NPU FlashAttention wrapper does not implement window_size; using it would silently
            # turn Olmo3's sliding-attention layers into full attention. SDPA/eager construct both
            # masks in the native Olmo3 forward instead.
            if attn_impl not in (None, 'sdpa', 'eager'):
                raise ValueError(
                    'Olmo3 on NPU requires attn_impl sdpa (recommended) or eager to preserve '
                    'sliding-window attention. FlashAttention, padding_free and packing are not supported.')
            attn_impl = attn_impl or 'sdpa'
        ModelLoader.postprocess_load_config(config, torch_dtype=torch_dtype, attn_impl=attn_impl)
