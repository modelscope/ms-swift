# Copyright (c) ModelScope Contributors. All rights reserved.
"""WeMM-Video template.

The checkpoint ships its own processor (`WeMMProcessor`) plus the media helpers it imports
(`wemm_media.py` / `wemm_video_policy.py`). Reusing those helpers keeps the training row
byte-identical to the model author's inference path: image blocks, per-patch video timestamps,
the audio timestamp grouping and the Whisper mel segments are all produced by their code.
"""
import importlib
import numpy as np
import torch
from typing import Any, Dict, List, Literal

from ..base import Template
from ..constant import MLLMTemplateType
from ..inputs import StdTemplateInputs
from ..register import register_template
from ..runtime import get_env_args
from ..utils import Context
from .qwen import Qwen3_5Template, QwenTemplateMeta

_MEDIA_TOKENS = {'image': '<|image_pad|>', 'video': '<|video_pad|>', 'audio': '<|audio_pad|>'}


def _get_wemm_modules(processor):
    package = processor.__class__.__module__.rsplit('.', 1)[0]
    try:
        return (importlib.import_module(f'{package}.wemm_media'),
                importlib.import_module(f'{package}.wemm_video_policy'))
    except ImportError as e:
        raise ImportError('WeMM-Video expects the checkpoint to ship wemm_media.py and '
                          'wemm_video_policy.py next to its processor.') from e


class WeMMVideoTemplate(Qwen3_5Template):
    # Media expansion reads the processor directly; no meta model is constructed.
    use_model = False
    placeholder_tokens = ['<|image_pad|>', '<|video_pad|>', '<|audio_pad|>']
    # The audio tokens are interleaved with video tokens; packing does not isolate them.
    support_padding_free = False
    # The remote model has no mm_token_type_ids argument.
    _requires_mm_token_type_ids = False

    def init_env_args(self) -> None:
        super().init_env_args()
        self.use_audio_in_video = get_env_args('use_audio_in_video', bool, False)
        self.fps = get_env_args('fps', float, None)

    def _get_preserve_thinking(self, inputs=None):
        # Every WeMM jinja drops the reasoning of earlier assistant turns by default. Only the MoE
        # checkpoint renders `preserve_thinking=True` explicitly; the dense jinja has no such switch.
        if getattr(getattr(self, 'config', None), 'model_type', None) != 'wemm_qwen3_5_moe':
            return False
        explicit = self._get_chat_template_arg('preserve_thinking', inputs)
        if explicit is not None:
            return bool(explicit)
        return bool(self.preserve_thinking)

    def init_processor(self, processor) -> None:
        super().init_processor(processor)
        if processor is None:
            return
        tokenizer = self.tokenizer
        for name in ('vision_start', 'vision_end'):
            setattr(self, f'{name}_token_id', tokenizer.convert_tokens_to_ids(f'<|{name}|>'))
        for name in ('image', 'video', 'audio'):
            setattr(self, f'{name}_token_id', tokenizer.convert_tokens_to_ids(_MEDIA_TOKENS[name]))

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index: int,
                    inputs: StdTemplateInputs) -> List[Context]:
        if media_type not in _MEDIA_TOKENS:
            raise NotImplementedError(f'WeMM-Video does not support `{media_type}` inputs.')
        order = getattr(inputs, '_wemm_media_order', None)
        if order is None:
            order = []
            inputs._wemm_media_order = order
        order.append((media_type, index))
        # Every media item starts as one placeholder; `_encode` replaces it with the block the
        # checkpoint's processor would have written (timestamps, pads and wrappers included).
        return [_MEDIA_TOKENS[media_type]]

    def _video_options(self, policy_mod) -> Dict[str, Any]:
        defaults = {
            'fps': getattr(self.processor, 'fps', 2.0),
            'min_frames': getattr(self.processor, 'min_frames', 4),
            'max_frames': getattr(self.processor, 'max_frames', 128),
            'total_pixels': getattr(self.processor, 'total_pixels', 117964800),
            'min_pixels': getattr(self.processor, 'min_pixels', 4096),
        }
        for key in ('max_allowed_frames', 'max_allowed_total_pixels'):
            value = getattr(self.processor, key, None)
            if value is not None:
                defaults[key] = value
        return policy_mod.resolve_video_options(defaults, {})

    def _process_audio(self, source, media_mod):
        samples = media_mod.decode_audio(source)
        duration = len(samples) / 16000
        feature = media_mod.audio_features(samples, self.processor.feature_extractor)
        tokens = feature.shape[0] * media_mod.tokens_per_segment(self.processor.audio_config)
        interval = getattr(self.processor, 'timestamp_interval_sec', 1.0)
        input_ids = media_mod.audio_ids(self.tokenizer, tokens, self.processor.audio_config['second_per_window'],
                                        duration, interval)
        return input_ids, feature

    def _process_video(self, source, media_mod, policy_mod, use_audio_in_video: bool, videos_kwargs=None):
        processor = self.processor
        options = self._video_options(policy_mod)
        decode_keys = ('fps', 'num_frames', 'min_frames', 'max_frames', 'min_pixels', 'max_pixels', 'total_pixels',
                       'max_allowed_frames', 'max_allowed_total_pixels', 'wemm_zip_max_frames', 'resized_height',
                       'resized_width')

        if isinstance(source, (list, tuple)):
            if use_audio_in_video:
                raise ValueError('WeMM-Video cannot read audio from a video frame list; pass the video file instead.')
            # A frame list is kept as is (no resampling), timestamped at `fps`.
            frames = np.stack([np.asarray(media_mod.load_image(frame)) for frame in source])
            if len(frames) < 2 or len(frames) % 2:
                raise ValueError('WeMM-Video video frame lists need an even number (>= 2) of frames.')
            fps = self.fps or options['fps']
            info = {
                'total_num_frames': len(frames),
                'fps': fps,
                'frames_indices': list(range(len(frames))),
                'duration': len(frames) / fps,
                'width': int(frames.shape[2]),
                'height': int(frames.shape[1]),
                'video_backend': 'frames',
            }
            bundled_audio = None
            pre_resized = False
        else:
            decode_kwargs = {key: options[key] for key in decode_keys if key in options}
            frames, info = media_mod.decode_video(source, **decode_kwargs)
            bundled_audio = info.pop('audio_bytes', None)
            pre_resized = bool(info.get('wemm_pre_resized', False))

        area = int(frames.shape[1] * frames.shape[2] * len(frames))
        size = ({
            'longest_edge': area,
            'shortest_edge': area
        } if pre_resized else policy_mod.video_resize_size(len(frames), options))
        kwargs = dict(videos_kwargs or {})
        kwargs.setdefault('size', size)
        if pre_resized:
            kwargs.setdefault('do_resize', False)
        from transformers.video_utils import VideoMetadata
        video_metadata = {
            key: info[key]
            for key in ('total_num_frames', 'fps', 'frames_indices', 'duration', 'width', 'height', 'video_backend')
            if key in info
        }
        kwargs.update(do_sample_frames=False, video_metadata=[VideoMetadata(**video_metadata)])
        video = processor.video_processor(videos=[frames], return_tensors='pt', **kwargs)
        grid = video['video_grid_thw'][0]

        feature = duration = None
        count = 0
        if use_audio_in_video or bundled_audio is not None:
            try:
                samples = media_mod.decode_audio(bundled_audio if bundled_audio is not None else source)
            except (RuntimeError, ValueError) as exc:
                message = str(exc).lower()
                if 'audio' not in message or not any(word in message for word in ('stream', 'best')):
                    raise
            else:
                duration = len(samples) / 16000
                feature = media_mod.audio_features(samples, processor.feature_extractor, pcm16=False)
                count = len(feature) * media_mod.tokens_per_segment(processor.audio_config)

        input_ids, _, _ = media_mod.video_ids(
            self.tokenizer,
            grid,
            info,
            processor.video_processor.temporal_patch_size,
            processor.video_processor.merge_size,
            count,
            duration,
            processor.audio_config['second_per_window'],
        )
        return input_ids, video['pixel_values_videos'], video['video_grid_thw'], feature

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        # `replace_tag` records the media order so audio segments can be concatenated in prompt order.
        inputs._wemm_media_order = []
        encoded = Template._encode(self, inputs)
        order = inputs._wemm_media_order
        if not order:
            return encoded

        media_mod, policy_mod = _get_wemm_modules(self.processor)
        use_audio_in_video = bool(
            inputs.chat_template_kwargs.get('use_audio_in_video',
                                            inputs.extra_kwargs.get('use_audio_in_video', self.use_audio_in_video)))
        images_kwargs = inputs.mm_processor_kwargs.get('images_kwargs')
        videos_kwargs = inputs.mm_processor_kwargs.get('videos_kwargs')

        blocks = {'image': [], 'video': [], 'audio': []}
        image_pixels, image_grids = [], []
        video_pixels, video_grids = [], []
        audio_features = []
        for media_type, index in order:
            if media_type == 'image':
                media_inputs = self.processor.image_processor(
                    images=[media_mod.load_image(inputs.images[index])], return_tensors='pt', **(images_kwargs or {}))
                grid = media_inputs['image_grid_thw'][0]
                num_tokens = int(grid.prod()) // (self.processor.image_processor.merge_size**2)
                blocks['image'].append([self.vision_start_token_id] + [self.image_token_id] * num_tokens
                                       + [self.vision_end_token_id])
                image_pixels.append(media_inputs['pixel_values'])
                image_grids.append(media_inputs['image_grid_thw'])
            elif media_type == 'video':
                block, pixel_values, grid_thw, feature = self._process_video(inputs.videos[index], media_mod,
                                                                             policy_mod, use_audio_in_video,
                                                                             videos_kwargs)
                blocks['video'].append(block)
                video_pixels.append(pixel_values)
                video_grids.append(grid_thw)
                if feature is not None:
                    audio_features.append(feature)
            else:
                block, feature = self._process_audio(inputs.audios[index], media_mod)
                blocks['audio'].append(block)
                audio_features.append(feature)

        input_ids, labels, loss_scale = encoded['input_ids'], encoded['labels'], encoded.get('loss_scale')
        token_to_type = {
            self.image_token_id: 'image',
            self.video_token_id: 'video',
            self.audio_token_id: 'audio',
        }
        counters = {media_type: 0 for media_type in blocks}
        new_input_ids = []
        new_labels = [] if labels is not None else None
        new_loss_scale = [] if loss_scale is not None else None
        # One pass over the original placeholders: video-audio blocks contain audio tokens
        # themselves, so replacing per media type would confuse them with standalone audio.
        for i, token in enumerate(input_ids):
            media_type = token_to_type.get(token)
            if media_type is None:
                new_input_ids.append(token)
                if new_labels is not None:
                    new_labels.append(labels[i])
                if new_loss_scale is not None:
                    new_loss_scale.append(loss_scale[i])
                continue
            if counters[media_type] >= len(blocks[media_type]):
                raise ValueError(f'WeMM-Video found an extra `{_MEDIA_TOKENS[media_type]}` placeholder.')
            block = blocks[media_type][counters[media_type]]
            counters[media_type] += 1
            new_input_ids.extend(block)
            if new_labels is not None:
                new_labels.extend([-100] * len(block))
            if new_loss_scale is not None:
                new_loss_scale.extend([loss_scale[i]] * len(block))
        for media_type, count in counters.items():
            if count != len(blocks[media_type]):
                raise ValueError(f'WeMM-Video received {len(blocks[media_type])} {media_type} inputs but found '
                                 f'{count} placeholders.')

        encoded['input_ids'] = new_input_ids
        encoded['labels'] = new_labels
        encoded['loss_scale'] = new_loss_scale
        if image_pixels:
            encoded['pixel_values'] = torch.cat(image_pixels)
            encoded['image_grid_thw'] = torch.cat(image_grids)
        if video_pixels:
            encoded['pixel_values_videos'] = torch.cat(video_pixels)
            encoded['video_grid_thw'] = torch.cat(video_grids)
        if audio_features:
            encoded['audio_feature'] = torch.cat(audio_features, dim=0)
        return encoded

    def _post_encode(self, model, inputs: Dict[str, Any]) -> Dict[str, Any]:
        # The checkpoint's forward splices the vision/audio features itself. Keeping the raw
        # features also lets DeepSpeed shard the encoders instead of materializing embeddings
        # on every rank.
        return inputs

    def _data_collator_mm_data(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        res = super()._data_collator_mm_data(batch)
        # One row contributes `num_30s_segments` Whisper segments; the audio tower consumes them
        # in the order of the expanded audio placeholders.
        audio_feature = [torch.as_tensor(b['audio_feature']) for b in batch if b.get('audio_feature') is not None]
        if audio_feature:
            res['audio_feature'] = torch.cat(audio_feature, dim=0)
        return res

    def _get_position_ids(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        image_grid_thw = inputs.get('image_grid_thw')
        video_grid_thw = inputs.get('video_grid_thw')
        if image_grid_thw is None and video_grid_thw is None:
            # Same text-only shortcut as Qwen3_5Template: all three mRoPE axes are token positions.
            mask = inputs.get('attention_mask_2d')
            if mask is None:
                mask = inputs.get('attention_mask')
            if mask is None:
                mask = torch.ones_like(inputs['input_ids'])
            positions = (mask.bool().long().cumsum(-1) - 1).masked_fill(~mask.bool(), 0)
            return {'position_ids': self._concat_text_position_ids(positions.unsqueeze(0).expand(3, -1, -1))}
        attention_mask = inputs.get('attention_mask_2d')
        if attention_mask is None:
            attention_mask = inputs.get('attention_mask')
        position_ids = self._wemm_rope_index(
            inputs['input_ids'],
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
        )
        return {'position_ids': self._concat_text_position_ids(position_ids)}

    def _wemm_rope_index(self, input_ids, image_grid_thw=None, video_grid_thw=None, attention_mask=None):
        # Port of the checkpoint's WeMMVideoForConditionalGeneration.get_rope_index (Qwen3.5
        # timestamp-style mRoPE); the template does not own a model instance.
        if video_grid_thw is not None:
            video_grid_thw = torch.as_tensor(video_grid_thw)
            video_grid_thw = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0], dim=0)
            video_grid_thw = video_grid_thw.clone()
            video_grid_thw[:, 0] = 1
        if image_grid_thw is not None:
            image_grid_thw = torch.as_tensor(image_grid_thw)
        image_grid_thw_list = image_grid_thw.tolist() if image_grid_thw is not None else None
        video_grid_thw_list = video_grid_thw.tolist() if video_grid_thw is not None else None

        spatial_merge_size = self.config.vision_config.spatial_merge_size
        image_token_id = getattr(self.config, 'image_token_id', self.image_token_id)
        video_token_id = getattr(self.config, 'video_token_id', self.video_token_id)
        vision_start_token_id = getattr(self.config, 'vision_start_token_id', self.vision_start_token_id)
        total_input_ids = input_ids
        if attention_mask is None:
            attention_mask = torch.ones_like(total_input_ids)
        attention_mask = attention_mask.to(total_input_ids.device)
        position_ids = torch.zeros(
            (3, total_input_ids.shape[0], total_input_ids.shape[1]),
            dtype=total_input_ids.dtype,
            device=total_input_ids.device,
        )
        image_index = video_index = 0
        for i in range(total_input_ids.shape[0]):
            row_mask = attention_mask[i] == 1
            row_tokens = total_input_ids[i][row_mask]
            vision_start_indices = torch.argwhere(row_tokens == vision_start_token_id).squeeze(1)
            vision_tokens = row_tokens[vision_start_indices + 1]
            image_nums = int((vision_tokens == image_token_id).sum())
            video_nums = int((vision_tokens == video_token_id).sum())
            input_tokens = row_tokens.tolist()
            llm_pos_ids_list: list = []
            st = 0
            remain_images, remain_videos = image_nums, video_nums
            for _ in range(image_nums + video_nums):
                if image_token_id in input_tokens and remain_images > 0:
                    ed_image = input_tokens.index(image_token_id, st)
                else:
                    ed_image = len(input_tokens) + 1
                if video_token_id in input_tokens and remain_videos > 0:
                    ed_video = input_tokens.index(video_token_id, st)
                else:
                    ed_video = len(input_tokens) + 1
                if ed_image < ed_video:
                    t, h, w = image_grid_thw_list[image_index]
                    image_index += 1
                    remain_images -= 1
                    ed = ed_image
                else:
                    t, h, w = video_grid_thw_list[video_index]
                    video_index += 1
                    remain_videos -= 1
                    ed = ed_video
                llm_grid_t, llm_grid_h, llm_grid_w = t, h // spatial_merge_size, w // spatial_merge_size
                text_len = ed - st
                st_idx = llm_pos_ids_list[-1].max().item() + 1 if llm_pos_ids_list else 0
                llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)
                # t_index is always 0 because llm_grid_t is 1: videos use timestamps for temporal positions.
                t_index = torch.arange(llm_grid_t).view(-1, 1).expand(-1, llm_grid_h * llm_grid_w).flatten()
                h_index = torch.arange(llm_grid_h).view(1, -1, 1).expand(llm_grid_t, -1, llm_grid_w).flatten()
                w_index = torch.arange(llm_grid_w).view(1, 1, -1).expand(llm_grid_t, llm_grid_h, -1).flatten()
                llm_pos_ids_list.append(torch.stack([t_index, h_index, w_index]) + text_len + st_idx)
                st = ed + llm_grid_t * llm_grid_h * llm_grid_w
            if st < len(input_tokens):
                st_idx = llm_pos_ids_list[-1].max().item() + 1 if llm_pos_ids_list else 0
                text_len = len(input_tokens) - st
                llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)
            if llm_pos_ids_list:
                llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
            else:
                llm_positions = torch.zeros((3, 0), dtype=position_ids.dtype)
            position_ids[..., i, row_mask] = llm_positions.to(position_ids.device)
        return position_ids


register_template(
    QwenTemplateMeta(
        MLLMTemplateType.wemm_video,
        template_cls=WeMMVideoTemplate,
        default_system=None,
        thinking_prefix='<think>\n',
        non_thinking_prefix='<think>\n\n</think>\n\n',
        # The checkpoint's processor defaults to instruct mode (`enable_thinking=False`).
        default_enable_thinking=False,
        agent_template='qwen3_5',
        is_thinking=True,
    ))
