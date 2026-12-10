# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import copy
import os
from transformers import AutoProcessor, AutoTokenizer
from twinkle import DeviceMesh
from twinkle.processor import PrivilegedView
from twinkle.teacher import ModelTeacherScorer, SamplerTeacherScorer, TeacherCluster
from typing import Any, Dict, List, Optional, Tuple

from swift.dev.builder.model import build_ref_model
from swift.dev.builder.sampler import build_engine_args, build_sampler
from swift.dev.config.process import effective_temperature
from swift.dev.config.validate import _effective_model_axes
from swift.dev.utils import safe_snapshot_download


def _student_vocab_size(template: Any) -> Optional[int]:
    config = getattr(template, 'config', None)
    config = getattr(config, 'text_config', config)
    vocab_size = getattr(config, 'vocab_size', None)
    if isinstance(vocab_size, int) and vocab_size > 0:
        return vocab_size
    tokenizer = getattr(template, 'tokenizer', None)
    tokenizer = getattr(tokenizer, 'tokenizer', tokenizer)
    return len(tokenizer) if tokenizer is not None and hasattr(tokenizer, '__len__') else None


def _validate_teacher_tokenizer(template: Any, model_config: Any, model_id: str, revision: Optional[str]) -> None:
    model_dir = safe_snapshot_download(model_id, revision=revision, download_model=False)
    multimodal = any(
        os.path.exists(os.path.join(model_dir, name)) for name in ('preprocessor_config.json', 'processor_config.json'))
    processor_cls = AutoProcessor if multimodal else AutoTokenizer
    teacher = processor_cls.from_pretrained(
        model_dir, trust_remote_code=True if model_config.trust_remote_code is None else model_config.trust_remote_code)
    student = getattr(template, 'tokenizer', None)
    teacher = getattr(teacher, 'tokenizer', teacher)
    student = getattr(student, 'tokenizer', student)
    if student is None or teacher is None or not hasattr(student, 'get_vocab') or not hasattr(teacher, 'get_vocab'):
        raise ValueError('teacher tokenizer compatibility requires tokenizers with get_vocab().')
    if dict(student.get_vocab()) != dict(teacher.get_vocab()):
        raise ValueError(f'teacher {model_id!r} and the policy have different token-id mappings.')


def trainer_parallel_spec(distributed: Any) -> str:
    """The layout a model takes on the trainer's placement: the parallel_spec, else the per-axis
    knobs spelled as one layout."""
    if distributed.parallel_spec:
        return distributed.parallel_spec
    axes = _effective_model_axes(distributed)
    names = {
        'tp_size': 'tp',
        'pp_size': 'pp',
        'cp_size': 'cp',
        'ep_size': 'ep',
        'etp_size': 'etp',
        'vpp_size': 'vpp',
        'dp_size': 'dp',
    }
    parts = [f'{names[key]}{axes[key]}' for key in names if key in axes]
    if axes.get('sequence_parallel'):
        parts.append('sp')
    if not parts:
        return f'dp{distributed.world_size or 1}'
    return ''.join(parts)


def _model_parallel_spec(configs: Any) -> str:
    if configs.rl.teacher_model_parallel_spec is not None:
        return configs.rl.teacher_model_parallel_spec
    return trainer_parallel_spec(configs.distributed)


def teacher_sampler_layout(rollout_config: Any, spec: Optional[str]) -> Tuple[Any, int, int]:
    """Return the teacher rollout config and its TP/DP widths, with PP fixed to one."""
    teacher = copy.deepcopy(rollout_config)
    if spec is None:
        if teacher.rollout_sampler == 'sglang':
            tp, dp = teacher.sglang_tp_size, teacher.sglang_dp_size
        else:
            tp = teacher.vllm_tensor_parallel_size
            dp = teacher.vllm_data_parallel_size
    else:
        axes = DeviceMesh.parse_spec(spec)
        rejected = sorted(set(axes) - {'tp_size', 'dp_size'})
        if rejected:
            raise ValueError(f'teacher_sampler_parallel_spec only supports tp/dp; got {rejected}.')
        tp, dp = int(axes.get('tp_size', 1)), int(axes.get('dp_size', 1))
    if tp < 1 or dp < 1:
        raise ValueError('teacher sampler TP/DP sizes must be positive.')
    if teacher.rollout_sampler == 'sglang':
        teacher.sglang_tp_size = tp
        teacher.sglang_dp_size = 1
        teacher.sglang_pp_size = 1
        teacher.sglang_ep_size = 1
        teacher.sglang_enable_ep_moe = False
        teacher.sglang_enable_dp_attention = False
        teacher.sglang_speculative_algorithm = None
        teacher.sglang_speculative_num_steps = None
        teacher.sglang_speculative_eagle_topk = None
        teacher.sglang_speculative_num_draft_tokens = None
    else:
        teacher.vllm_tensor_parallel_size = tp
        teacher.vllm_data_parallel_size = 1
        teacher.vllm_pipeline_parallel_size = 1
        teacher.vllm_enable_expert_parallel = False
        teacher.vllm_speculative_config = None
    return teacher, tp, dp


def teacher_group_requests(configs: Any) -> List[Tuple[str, Optional[str], int]]:
    """DeviceGroups required by the configured teachers as ``(name, spec, gpus_per_worker)``."""
    rl, distributed = configs.rl, configs.distributed
    if rl is None or distributed.mode == 'remote' or not rl.teacher_model:
        return []
    if rl.teacher_backend == 'model':
        spec = _model_parallel_spec(configs)
        return [(f'teacher_{index}', spec, 1) for index in range(len(rl.teacher_model))]
    _, tp, dp = teacher_sampler_layout(configs.rollout, rl.teacher_sampler_parallel_spec)
    return [(f'sampler_teacher_{index}', f'tp{tp}dp{dp}', tp) for index in range(len(rl.teacher_model))]


def _teacher_logps_temperature(configs: Any) -> float:
    return effective_temperature(configs.generation)


def _template_max_model_len(template: Any) -> Optional[int]:
    config = getattr(template, 'config', None)
    config = getattr(config, 'text_config', config)
    for name in ('max_position_embeddings', 'max_sequence_length', 'seq_length', 'n_positions'):
        value = getattr(config, name, None)
        if isinstance(value, int) and value > 0:
            return value
    return None


def _sampler_max_model_len(rollout_config: Any, template: Any = None) -> Optional[int]:
    if rollout_config.rollout_sampler == 'sglang':
        max_len = rollout_config.sglang_context_length
    else:
        max_len = rollout_config.vllm_max_model_len
    return max_len if max_len is not None else _template_max_model_len(template)


def _validate_sampler_limits(rollout_config: Any,
                             engine_args: Dict[str, Any],
                             topk: Optional[int],
                             template: Any = None) -> Optional[int]:
    max_len = _sampler_max_model_len(rollout_config, template)
    if topk is not None and rollout_config.rollout_sampler == 'vllm':
        max_logprobs = int(engine_args.get('max_logprobs', 20))
        if topk > max_logprobs:
            raise ValueError(f'gkd_logits_topk={topk} exceeds the vLLM max_logprobs limit {max_logprobs}; '
                             'raise vllm_engine_kwargs.max_logprobs or lower gkd_logits_topk.')
    return max_len


def _build_remote_sampler(model_config: Any, template_config: Any) -> Any:
    # lazy: twinkle-client is an optional dependency of remote runs.
    from twinkle_client.sampler import vLLMSampler

    from swift.dev.builder.template import build_template_spec

    sampler = vLLMSampler(model_config.model)
    sampler.set_template('SwiftTemplate', template_spec=build_template_spec(template_config, model_config))
    return sampler


class _ColocatedTeacherSampler:
    """Borrow the policy's colocated sampler while the policy weights are offloaded."""

    def __init__(self, sampler: Any, model: Any, sleep_level: int) -> None:
        self.sampler = sampler
        self.model = model
        self.sleep_level = int(sleep_level)

    def sample(self, **kwargs: Any) -> Any:
        self.model.offload_to_cpu()
        try:
            self.sampler.wake_up()
            return self.sampler.sample(**kwargs)
        finally:
            try:
                if self.sleep_level > 0:
                    self.sampler.sleep(level=self.sleep_level)
            finally:
                self.model.reload_to_gpu()


class _TeacherBuilder:

    def __init__(
        self,
        configs: Any,
        *,
        template: Any,
        model: Any,
        sampler: Any,
        dynamic_self: bool,
        colocate: bool,
    ) -> None:
        self.configs = configs
        self.template = template
        self.model = model
        self.sampler = sampler
        self.dynamic_self = dynamic_self
        self.colocate = colocate
        self.vocab_size = _student_vocab_size(template)

    def build(self, model_id: str, index: int, mesh: Any = None) -> Any:
        if self.configs.rl.teacher_backend == 'model':
            return self._model(model_id, index, mesh)
        return self._sampler(model_id, index)

    def _model(self, model_id: str, index: int, mesh: Any) -> ModelTeacherScorer:
        configs, rl = self.configs, self.configs.rl
        micro_batch_size = self.configs.train.per_device_train_batch_size
        if self.dynamic_self:
            return ModelTeacherScorer(
                self.model,
                micro_batch_size=micro_batch_size,
                disable_lora=rl._teacher_use_disable_adapter,
                owns_model=False,
                vocab_size=self.vocab_size,
            )
        group = f'teacher_{index}'
        spec = _model_parallel_spec(configs)
        if mesh is None and configs.distributed.mode != 'remote':
            mesh = DeviceMesh.from_spec(spec)
        teacher = build_ref_model(
            name=group,
            model_id=model_id,
            model_config=configs.model,
            template=self.template,
            template_config=configs.template,
            distributed_config=configs.distributed,
            device_mesh=mesh,
            parallel_spec=spec,
            adapters=tuple(rl.teacher_adapters or ()),
            policy_model=self.model,
            model_type=rl.teacher_model_type,
            model_revision=rl.teacher_model_revision,
            instance_id=f'teacher{index}',
            deepspeed=rl.teacher_deepspeed,
            megatron_config=configs.megatron,
            moe_config=configs.moe,
            train_config=configs.train,
        )
        return ModelTeacherScorer(
            teacher,
            micro_batch_size=micro_batch_size,
            offload=rl.offload_teacher_model,
            vocab_size=self.vocab_size,
        )

    def _sampler(self, model_id: str, index: int) -> SamplerTeacherScorer:
        configs, rl = self.configs, self.configs.rl
        if self.dynamic_self:
            sampler = self.sampler
            if self.colocate:
                sampler = _ColocatedTeacherSampler(sampler, self.model, configs.rollout.sleep_level)
            return SamplerTeacherScorer(
                sampler,
                use_base_model=rl._teacher_use_disable_adapter,
                owns_sampler=False,
                max_model_len=_sampler_max_model_len(configs.rollout, self.template),
                vocab_size=self.vocab_size,
            )
        teacher_model_config = copy.copy(configs.model)
        teacher_model_config.model = model_id
        if rl.teacher_model_type is not None:
            teacher_model_config.model_type = rl.teacher_model_type
        if rl.teacher_model_revision is not None:
            teacher_model_config.model_revision = rl.teacher_model_revision
        if configs.distributed.mode == 'remote':
            teacher_sampler = _build_remote_sampler(teacher_model_config, configs.template)
            return SamplerTeacherScorer(
                teacher_sampler,
                adapter_path=rl.teacher_adapters[0] if rl.teacher_adapters else None,
                vocab_size=self.vocab_size,
            )
        teacher_rollout, tp, dp = teacher_sampler_layout(configs.rollout, rl.teacher_sampler_parallel_spec)
        engine_args = build_engine_args(teacher_rollout.rollout_sampler, None, teacher_rollout)
        topology_keys = {
            'tensor_parallel_size', 'data_parallel_size', 'pipeline_parallel_size', 'tp_size', 'dp_size', 'pp_size',
            'ep_size', 'enable_ep_moe', 'enable_dp_attention', 'enable_expert_parallel', 'speculative_algorithm',
            'speculative_config', 'speculative_num_steps', 'speculative_eagle_topk', 'speculative_num_draft_tokens'
        }
        for key in topology_keys.intersection(engine_args):
            del engine_args[key]
        if teacher_rollout.rollout_sampler == 'sglang':
            engine_args.update(
                tensor_parallel_size=tp,
                data_parallel_size=1,
                pp_size=1,
                ep_size=1,
                speculative_algorithm=None,
                speculative_num_steps=None,
                speculative_eagle_topk=None,
                speculative_num_draft_tokens=None)
        else:
            engine_args.update(
                tensor_parallel_size=tp,
                data_parallel_size=1,
                pipeline_parallel_size=1,
                enable_expert_parallel=False,
                speculative_config=None)
        topk = rl.gkd_logits_topk if rl.rl_type == 'gkd' else None
        max_len = _validate_sampler_limits(teacher_rollout, engine_args, topk, self.template)
        teacher_sampler = build_sampler(
            teacher_model_config,
            backend=teacher_rollout.rollout_sampler,
            engine_args=engine_args,
            device_mesh=DeviceMesh.from_sizes(world_size=tp * dp, dp_size=dp, tp_size=tp),
            template=self.template,
            adapters=list(rl.teacher_adapters or ()),
            remote_group=f'sampler_teacher_{index}',
            instance_id=f'sampler_teacher{index}',
        )
        return SamplerTeacherScorer(
            teacher_sampler,
            adapter_path=rl.teacher_adapters[0] if rl.teacher_adapters else None,
            max_model_len=max_len,
            vocab_size=self.vocab_size,
        )


def build_teacher_cluster(
    configs: Any,
    *,
    template: Any,
    model: Any,
    sampler: Any,
    auxiliary_meshes: Optional[Dict[str, Any]],
    privileged: Optional[PrivilegedView] = None,
    colocate: bool = False,
) -> Optional[TeacherCluster]:
    """Build the shared GKD/GRPO teacher cluster for model or sampler backends."""
    rl = configs.rl
    assert rl is not None
    teacher_ids = list(rl.teacher_model or [])
    dynamic_self = not teacher_ids
    if dynamic_self and not (rl.rl_type == 'gkd' or rl._teacher_dynamic_self or rl._teacher_use_disable_adapter
                             or privileged is not None):
        return None
    if rl.teacher_backend == 'sampler' and rl.rl_type != 'gkd' and _teacher_logps_temperature(configs) != 1.0:
        raise ValueError('sampler prompt logprobs are computed before sampling temperature; GRPO teacher logps '
                         'at a non-unit temperature require teacher_backend=model.')
    ids = teacher_ids or [configs.model.model]
    if not dynamic_self:
        for model_id in ids:
            _validate_teacher_tokenizer(template, configs.model, model_id, rl.teacher_model_revision)
    builder = _TeacherBuilder(
        configs,
        template=template,
        model=model,
        sampler=sampler,
        dynamic_self=dynamic_self,
        colocate=colocate,
    )
    scorers = []
    for index, model_id in enumerate(ids):
        mesh = None
        if not dynamic_self and rl.teacher_backend == 'model':
            mesh = (auxiliary_meshes or {}).get(f'teacher_{index}')
        scorers.append(builder.build(model_id, index, mesh))
    return TeacherCluster(
        scorers,
        tags=rl.teacher_tags if len(scorers) > 1 else None,
        tag_key=rl.teacher_tag_key,
        privileged=privileged,
        temperature=_teacher_logps_temperature(configs),
        self_teacher=dynamic_self,
        remote_group=None if configs.distributed.mode == 'remote' else 'control',
    )
