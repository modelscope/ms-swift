# Copyright (c) ModelScope Contributors. All rights reserved.
"""Patch a Qwen3-TTS model's ``forward`` and ``save_pretrained`` for dual-channel training.

``input_ids`` is dual-channel ``[B, T, 2]`` (channel 0 text, channel 1 codec), embedded separately,
masked and summed, with the speaker embedding injected at codec position 6 and the sub-talker
codec embeddings added; a sub-talker cross-entropy is added to the talker loss with weight
``sub_talker_loss_weight``. Both terms are summed over the supervised codec positions and handed
out as ``outputs['loss']`` for the ``model_output`` loss to reduce.

``save_pretrained`` writes the custom-voice layout: the speaker encoder is dropped and the speaker
embedding of the first trained sample is stored at codec row 3000. Reversible via ``unpatch``.
"""
import json
import os
from twinkle.patch import Patch
from types import MethodType

from swift.dev.utils import get_env_args

_MARKER = '_swift_qwen3_tts_patched'
_TARGET_SPEAKER = '_swift_qwen3_tts_target_speaker'
# Speaker embedding is injected at this fixed codec position; sub-talker uses code-predictor
# embedding layers 1..15. Both are properties of the Qwen3-TTS architecture, not tunables.
_SPEAKER_POSITION = 6
_SUB_TALKER_LAYERS = range(1, 16)
# A custom-voice checkpoint addresses the speaker by id: this row of the codec embedding holds it.
_CUSTOM_VOICE_SPEAKER_ID = 3000
_CODEC_EMBEDDING_KEY = 'talker.model.codec_embedding.weight'
_SPEAKER_ENCODER_PREFIX = 'speaker_encoder'


class Qwen3TTSTrainingPatch(Patch):
    """Swap Qwen3-TTS ``model.forward`` for a dual-channel training forward and its save layout.
    Reversible via ``unpatch``.

    ``sub_talker_loss_weight`` scales the auxiliary sub-talker cross-entropy added to the main loss.
    """

    def __init__(self, sub_talker_loss_weight: float = 0.3):
        self.sub_talker_loss_weight = sub_talker_loss_weight
        self._model = None
        self._origin_forward = None
        self._origin_save_pretrained = None

    def __call__(self, module, *args, **kwargs):
        if getattr(module, _MARKER, False):
            return module
        import torch
        import torch.nn.functional as F

        # Save the original bound methods BEFORE mutation so unpatch restores them verbatim.
        self._model = module
        self._origin_forward = module.forward
        self._origin_save_pretrained = module.save_pretrained
        sub_talker_loss_weight = self.sub_talker_loss_weight

        def tts_forward(self,
                        input_ids=None,
                        attention_mask=None,
                        ref_mels=None,
                        text_embedding_mask=None,
                        codec_embedding_mask=None,
                        codec_0_labels=None,
                        codec_ids=None,
                        codec_mask=None,
                        **kwargs):
            # Separate dual-channel input_ids: channel 0 text, channel 1 codec.
            input_text_ids = input_ids[:, :, 0]
            input_codec_ids = input_ids[:, :, 1]

            # Build text and codec embeddings.
            input_text_embedding = self.talker.text_projection(
                self.talker.model.text_embedding(input_text_ids)) * text_embedding_mask
            input_codec_embedding = self.talker.model.codec_embedding(input_codec_ids) * codec_embedding_mask
            # The speaker embedding is a frozen function of the reference audio: compute it inside the
            # model so the trainer's batch stays plain tensors, and keep it out of the autograd graph.
            with torch.no_grad():
                speaker_embedding = self.speaker_encoder(ref_mels.to(input_text_embedding.dtype)).detach()
            if getattr(self, _TARGET_SPEAKER, None) is None:
                setattr(self, _TARGET_SPEAKER, speaker_embedding[0].detach().cpu())
            # Inject speaker embedding at the fixed codec position.
            input_codec_embedding[:, _SPEAKER_POSITION, :] = speaker_embedding

            # Sum text and codec embeddings.
            input_embeddings = input_text_embedding + input_codec_embedding

            # Add sub-talker codec embeddings (code-predictor layers 1..15).
            for i in _SUB_TALKER_LAYERS:
                codec_i_embedding = self.talker.code_predictor.get_input_embeddings()[i - 1](codec_ids[:, :, i])
                codec_i_embedding = codec_i_embedding * codec_mask.unsqueeze(-1)
                input_embeddings = input_embeddings + codec_i_embedding

            outputs = self.talker(
                inputs_embeds=input_embeddings,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )

            # The talker loss predicts each codec-0 code from the position before it, like the model's
            # own causal-LM loss; both terms are sums so the trainer reduces them by its token count.
            logits = outputs.logits
            talker_loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                codec_0_labels[:, 1:].reshape(-1).to(logits.device),
                reduction='sum',
            )

            # Compute sub_talker_loss from hidden states at codec positions.
            hidden_states = outputs.hidden_states[0][-1][:, :-1, :]
            talker_hidden_states = hidden_states[codec_mask[:, 1:]]
            talker_codec_ids = codec_ids[codec_mask]
            sub_talker_logits, _ = self.talker.forward_sub_talker_finetune(talker_codec_ids, talker_hidden_states)
            sub_talker_loss = F.cross_entropy(
                sub_talker_logits.reshape(-1, sub_talker_logits.shape[-1]).float(),
                talker_codec_ids[:, 1:].reshape(-1).to(sub_talker_logits.device),
                reduction='sum',
            )

            outputs['loss'] = talker_loss + sub_talker_loss_weight * sub_talker_loss
            return outputs

        module.forward = MethodType(tts_forward, module)
        origin_save_pretrained = self._origin_save_pretrained

        def save_pretrained(*args, **kwargs):
            # The trainer hands in the gathered state dict; a caller letting the model gather its own
            # (``state_dict=None``) gets the plain weights.
            if kwargs.get('state_dict') is not None:
                kwargs['state_dict'] = custom_voice_state_dict(module, kwargs['state_dict'])
            # transformers 4.57.3 recursive_diff_dict indexes a sub-config's class default with a key
            # only present in the checkpoint dict (the talker's ``dtype: null``): ``default[key]``
            # raises KeyError. Temporarily swap in a copy that uses ``default.get(key)`` so the diff
            # still drops default-valued fields (a full to_dict() would leak non-serializable attrs).
            import transformers.configuration_utils as _cfg_utils
            from transformers import PretrainedConfig

            origin_diff = _cfg_utils.recursive_diff_dict

            def _safe_diff(dict_a, dict_b, config_obj=None):
                diff = {}
                default = config_obj.__class__().to_dict() if config_obj is not None else {}
                for key, value in dict_a.items():
                    obj_value = getattr(config_obj, str(key), None)
                    if isinstance(obj_value, PretrainedConfig) and key in dict_b and isinstance(dict_b[key], dict):
                        diff[key] = _cfg_utils.recursive_diff_dict(value, dict_b[key], config_obj=obj_value)
                    elif key not in dict_b or (value != default.get(key)):
                        diff[key] = value
                return diff

            _cfg_utils.recursive_diff_dict = _safe_diff
            try:
                result = origin_save_pretrained(*args, **kwargs)
            finally:
                _cfg_utils.recursive_diff_dict = origin_diff
            save_directory = args[0] if args else kwargs.get('save_directory') or kwargs.get('output_dir')
            if save_directory is not None:
                write_custom_voice_config(save_directory)
                copy_inference_assets(module, save_directory)
            return result

        module.save_pretrained = save_pretrained
        setattr(module, _MARKER, True)
        return module

    def unpatch(self, module, *args, **kwargs):
        origin = getattr(self, '_origin_forward', None)
        if origin is not None:
            module.forward = origin
        if self._origin_save_pretrained is not None:
            module.save_pretrained = self._origin_save_pretrained
        for attribute in (_MARKER, _TARGET_SPEAKER):
            if hasattr(module, attribute):
                delattr(module, attribute)
        self._origin_forward = None
        self._origin_save_pretrained = None
        self._model = None
        return module


def custom_voice_state_dict(model, state_dict):
    """Drop the speaker encoder and store the target speaker's embedding at the custom-voice codec row."""
    state_dict = {k: v for k, v in state_dict.items() if not k.startswith(_SPEAKER_ENCODER_PREFIX)}
    target = getattr(model, _TARGET_SPEAKER, None)
    if target is None or _CODEC_EMBEDDING_KEY not in state_dict:
        raise ValueError('Qwen3-TTS custom-voice save needs the speaker embedding of a trained batch and the '
                         f'{_CODEC_EMBEDDING_KEY} weight; neither the speaker encoder nor an untrained speaker '
                         'can be saved as a custom-voice checkpoint.')
    weight = state_dict[_CODEC_EMBEDDING_KEY].clone()
    weight[_CUSTOM_VOICE_SPEAKER_ID] = target.to(weight.dtype).to(weight.device)
    state_dict[_CODEC_EMBEDDING_KEY] = weight
    return state_dict


def write_custom_voice_config(save_directory):
    """Point the saved config's speaker table at the custom-voice codec row."""
    config_path = os.path.join(str(save_directory), 'config.json')
    if not os.path.exists(config_path):
        return
    with open(config_path, 'r', encoding='utf-8') as f:
        config_dict = json.load(f)
    speaker_name = get_env_args('speaker_name', str, 'speaker_test')
    config_dict['tts_model_type'] = 'custom_voice'
    config_dict['talker_config']['spk_id'] = {speaker_name: _CUSTOM_VOICE_SPEAKER_ID}
    config_dict['talker_config']['spk_is_dialect'] = {speaker_name: False}

    # transformers 4.57.3 save_pretrained stamps transient ``dtype`` and ``model_type`` onto the
    # config and its sub-configs. ``Qwen3TTSSpeakerEncoderConfig.__init__`` takes no ``**kwargs``, so
    # either key raises on reload; drop them from nested sub-configs (``torch_dtype`` carries the
    # compute dtype, and each sub-config class owns its ``model_type``). The top-level ``model_type``
    # is kept: AutoConfig dispatches on it.
    def _strip_transient(d, root=True):
        if isinstance(d, dict):
            d.pop('dtype', None)
            if not root:
                d.pop('model_type', None)
            for v in d.values():
                _strip_transient(v, root=False)
        elif isinstance(d, list):
            for v in d:
                _strip_transient(v, root=False)

    _strip_transient(config_dict)
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config_dict, f, indent=2, ensure_ascii=False)


def copy_inference_assets(model, save_directory):
    """Copy the base model's ``speech_tokenizer`` and preprocessor config into the checkpoint.

    The talker ``save_pretrained`` writes only the model weights/config; ``Qwen3TTSModel.from_pretrained``
    (the v4 ``infer.py`` path) also loads ``speech_tokenizer/config.json``. v4's ``save_callback`` copies
    the whole base dir; here we copy just the inference assets the talker save omits, leaving the
    custom-voice config/weights intact. ``model.model_dir`` is the resolved snapshot the v5 loader sets.
    """
    import shutil
    base = getattr(model, 'model_dir', None) or getattr(model.config, 'name_or_path', None)
    if not base or not os.path.isdir(base):
        raise FileNotFoundError(
            f'Qwen3-TTS custom-voice save cannot find the base model directory to copy the inference assets '
            f'from (got {base!r}); the checkpoint would not reload.')
    save_directory = str(save_directory)
    # Without the speech tokenizer the checkpoint loads weights but cannot run inference, so a missing
    # one is an error rather than something to skip.
    src_tokenizer = os.path.join(base, 'speech_tokenizer')
    if not os.path.isdir(src_tokenizer):
        raise FileNotFoundError(
            f'Qwen3-TTS custom-voice save needs {src_tokenizer} to make the checkpoint loadable for '
            'inference, but the base model directory has no speech tokenizer.')
    shutil.copytree(src_tokenizer, os.path.join(save_directory, 'speech_tokenizer'), dirs_exist_ok=True)
    src_preprocessor = os.path.join(base, 'preprocessor_config.json')
    if os.path.isfile(src_preprocessor):
        shutil.copyfile(src_preprocessor, os.path.join(save_directory, 'preprocessor_config.json'))
