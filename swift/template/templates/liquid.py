# Copyright (c) ModelScope Contributors. All rights reserved.
import numpy as np
import torch
from dataclasses import dataclass, field
from typing import List, Literal, Optional

from swift.utils import get_env_args
from ..base import Template
from ..constant import LLMTemplateType, MLLMTemplateType
from ..register import register_template
from ..template_inputs import StdTemplateInputs
from ..utils import Context, Word, findall
from ..vision_utils import load_image, load_video_hf
from .utils import ChatmlTemplateMeta


@dataclass
class LFM3TemplateMeta(ChatmlTemplateMeta):
    prefix: List = field(default_factory=lambda: ['<|startoftext|>'])
    system_prefix: List = field(default_factory=lambda: ['<|startoftext|><|im_start|>system\n{{SYSTEM}}<|im_end|>\n'])
    auto_add_bos: bool = False
    is_thinking: bool = True
    thinking_prefix: str = '<think>'
    default_enable_thinking: bool = True
    # The official jinja always writes an empty think block when thinking is off.
    non_thinking_prefix: str = '<think></think>'
    history_thinking_prefix: str = '<think></think>'
    agent_template: str = 'lfm3'
    stop_words: List[Word] = field(default_factory=lambda: ['<|im_end|>'])


class LFM3Template(Template):
    # LFM3 has 13 short-conv layers whose receptive field crosses sample boundaries,
    # so packing/padding-free would leak context between samples.
    support_padding_free = False

    def _encode(self, inputs):
        messages = inputs.messages
        if messages and messages[-1]['role'] == 'tool':
            raise ValueError(
                'LFM3 renders tool results as a `tool` turn, which the query/response encoder cannot place at '
                'the end of a conversation. Append the assistant turn under evaluation, or a user turn after '
                'the tool result.')
        return super()._encode(inputs)

    def _non_thinking_prefix_start(self, messages) -> int:
        # Every assistant turn carries the empty think block once history thinking is stripped.
        return -1


class LFM3VLTemplate(LFM3Template):
    placeholder_tokens = ['<|image|>', '<|video|>']

    def init_env_args(self):
        super().init_env_args()
        # Video frame rate. For a video file it is the sampling rate (unset: the processor's own default).
        # For a video given as a list of frames it is the rate the frames were taken at, which sets the
        # `<t seconds>` timestamps the processor writes before every temporal patch.
        self.fps = get_env_args('fps', float, None)

    @staticmethod
    def _normalize_decoded_frames(frames) -> np.ndarray:
        if isinstance(frames, torch.Tensor):
            frames = frames.detach().cpu().numpy()
        else:
            frames = np.asarray(frames)
        if frames.ndim != 4 or len(frames) == 0:
            raise ValueError(
                f'Expected decoded video with 4 dimensions (T, H, W, C) or (T, C, H, W), got shape {frames.shape}.')
        if frames.shape[-1] in (1, 3, 4):
            return frames
        if frames.shape[1] in (1, 3, 4):
            return np.transpose(frames, (0, 2, 3, 1))
        raise ValueError(f'Could not infer channel dimension for decoded video with shape {frames.shape}.')

    @staticmethod
    def _build_frame_metadata(num_frames: int, fps: float) -> dict:
        return {
            'fps': fps,
            'duration': num_frames / fps,
            'total_num_frames': num_frames,
            'frames_indices': list(range(num_frames)),
        }

    @staticmethod
    def _has_sampling_override(mm_processor_kwargs: dict) -> bool:
        videos_kwargs = mm_processor_kwargs.get('videos_kwargs') or {}
        return any(
            scope.get(k) is not None for scope in (mm_processor_kwargs, videos_kwargs) for k in ('fps', 'num_frames'))

    @staticmethod
    def _build_vllm_video_metadata(metadata, num_frames: int, do_sample_frames: bool) -> dict:
        meta = dict(metadata)
        frames_indices = meta.get('frames_indices')
        if frames_indices is None:
            meta['frames_indices'] = list(range(num_frames))
        elif hasattr(frames_indices, 'tolist'):
            meta['frames_indices'] = frames_indices.tolist()
        else:
            meta['frames_indices'] = list(frames_indices)
        meta['do_sample_frames'] = do_sample_frames
        return meta

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index: int,
                    inputs: StdTemplateInputs) -> List[Context]:
        if media_type == 'image':
            inputs.images[index] = load_image(inputs.images[index])
            return ['<|vision_start|><|image|><|vision_end|>']
        if media_type == 'video':
            if self.mode in {'lmdeploy', 'sglang'}:
                raise NotImplementedError(f'LFM3-VL video inputs are not supported with the {self.mode} backend')
            video = inputs.videos[index]
            if isinstance(video, (list, tuple)):
                # A list of frames: kept as is (no resampling) and timestamped at `fps`.
                frames = np.stack([np.asarray(load_image(frame)) for frame in video])
                fps = float(self.fps or self.processor.video_processor.fps)
                metadata = self._build_frame_metadata(len(frames), fps)
                do_sample_frames = False
            elif isinstance(video, (np.ndarray, torch.Tensor)):
                # Pre-decoded video frames: normalize to (T, H, W, C) and timestamp at `fps`.
                frames = self._normalize_decoded_frames(video)
                fps = float(self.fps or self.processor.video_processor.fps)
                metadata = self._build_frame_metadata(len(frames), fps)
                do_sample_frames = False
            else:
                # A video file or URL: decoded here (backend: env `VIDEO_LOAD_BACKEND`), then sampled by the
                # processor from the decoded metadata, as the processor does for a file itself.
                videos, video_metadata = load_video_hf([video])
                frames, metadata = videos[0], video_metadata[0]
                if not (hasattr(metadata, 'keys') and callable(metadata.keys)):
                    # transformers.load_video returns [None] * len(video) for decoded inputs.
                    frames = self._normalize_decoded_frames(frames)
                    fps = float(self.fps or self.processor.video_processor.fps)
                    metadata = self._build_frame_metadata(len(frames), fps)
                    do_sample_frames = False
                else:
                    do_sample_frames = True
            if self.mode == 'vllm':
                # vLLM's Lfm3VlMultiModalProcessor (Qwen3VL subclass) requires (frames, metadata) tuples
                # with per-video `do_sample_frames` in metadata and expands `<|video|>` itself.
                inputs.videos[index] = (
                    frames,
                    self._build_vllm_video_metadata(metadata, len(frames), do_sample_frames),
                )
                if do_sample_frames and self.fps is not None and not self._has_sampling_override(
                        inputs.mm_processor_kwargs):
                    # Scope under videos_kwargs with num_frames=None so engine-level
                    # num_frames (flat or scoped) cannot conflict with our injected fps.
                    videos_kwargs = dict(inputs.mm_processor_kwargs.get('videos_kwargs') or {})
                    videos_kwargs['fps'] = self.fps
                    videos_kwargs['num_frames'] = None
                    inputs.mm_processor_kwargs['videos_kwargs'] = videos_kwargs
            else:
                inputs.videos[index] = {
                    'video': torch.from_numpy(frames).permute(0, 3, 1, 2),
                    'video_metadata': metadata,
                    'do_sample_frames': do_sample_frames,
                }
            # Same text as the official chat template; `_encode` (or vLLM) expands `<|video|>`.
            return ['<|vision_start|><|video|><|vision_end|>']
        raise NotImplementedError(f'LFM3-VL does not support {media_type} inputs')

    def _process_videos(self, inputs: StdTemplateInputs):
        """Run the model's processor on each video and return its tensors and the token ids of each
        expanded `<|video|>`: per temporal patch `<t seconds><|vision_start|><|video|>*n<|vision_end|>`."""
        processor = self.processor
        tokens_list, pixel_values, grid_thw = [], [], []
        for video in inputs.videos:
            video_kwargs = {**inputs.mm_processor_kwargs, 'do_sample_frames': video['do_sample_frames']}
            if video['do_sample_frames'] and self.fps is not None and not self._has_sampling_override(
                    inputs.mm_processor_kwargs):
                video_kwargs['fps'] = self.fps
            media_inputs = processor(
                text=[processor.video_token],
                videos=[video['video']],
                video_metadata=[video['video_metadata']],
                return_tensors='pt',
                add_special_tokens=False,
                **video_kwargs)
            tokens_list.append(media_inputs['input_ids'][0].tolist())
            pixel_values.append(media_inputs['pixel_values_videos'])
            grid_thw.append(media_inputs['video_grid_thw'])
        video_inputs = {'pixel_values_videos': torch.cat(pixel_values), 'video_grid_thw': torch.cat(grid_thw)}
        return video_inputs, tokens_list

    def _encode(self, inputs: StdTemplateInputs):
        encoded = super()._encode(inputs)
        processor = self.processor
        input_ids, labels, loss_scale = encoded['input_ids'], encoded['labels'], encoded.get('loss_scale')
        if inputs.images:
            media_inputs = processor.image_processor(images=inputs.images, return_tensors='pt')
            image_grid_thw = media_inputs['image_grid_thw']
            image_token_id = processor.image_token_id
            merge_length = processor.image_processor.merge_size**2
            idx_list = findall(input_ids, image_token_id)
            input_ids, labels, loss_scale = self._extend_tokens(
                input_ids, labels, loss_scale, idx_list,
                lambda i: [image_token_id] * int(image_grid_thw[i].prod() // merge_length))
            encoded.update(media_inputs)
        if inputs.videos:
            video_inputs, video_tokens = self._process_videos(inputs)
            idx_list = findall(input_ids, processor.video_token_id)
            input_ids, labels, loss_scale = self._extend_tokens(input_ids, labels, loss_scale, idx_list,
                                                                lambda i: video_tokens[i])
            encoded.update(video_inputs)
        encoded['input_ids'], encoded['labels'], encoded['loss_scale'] = input_ids, labels, loss_scale
        return encoded


register_template(LFM3TemplateMeta(LLMTemplateType.lfm3, template_cls=LFM3Template))
register_template(LFM3TemplateMeta(MLLMTemplateType.lfm3_vl, template_cls=LFM3VLTemplate))
