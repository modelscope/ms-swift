# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import base64
import copy
import os
import re
import torch
from dataclasses import dataclass
from twinkle.template.contract import INFER
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from swift.dev.utils.logger import get_logger

if TYPE_CHECKING:
    from swift.dev.config import ModelConfig, QuantizeConfig, TemplateConfig

logger = get_logger()

#: Reward-model ``task_type``s that score by a forward readout (one scalar per candidate): a
#: seq_cls/reranker classification head, or a decision (System-1) head over an option set.
SCALAR_TASK_TYPES = frozenset({'seq_cls', 'reranker', 'decision'})
#: Reward-model ``task_type``s that are causal_lm-shaped and can be prompted as an LLM-as-judge.
GENERATIVE_TASK_TYPES = frozenset({'causal_lm', 'generative_reranker'})

#: Upper bound on a judge's generation: the verdict is a short analysis plus a ``Reward: <score>`` line.
JUDGE_MAX_NEW_TOKENS = 512

#: Built-in LLM-as-judge prompt, overridable via ``judge_template``. A ``str.format`` template rendered
#: with ``prompt=`` and ``completion=``; the ``Reward: <score>`` line is what parse_judge_score reads.
DEFAULT_JUDGE_TEMPLATE = (
    'You are a strict reward model. Based on the dialogue history, analyze in detail whether the '
    'candidate response is accurate, complete, and relevant.\n'
    'Assign a reward score between 0 and 1, where 0 indicates completely incorrect and 1 indicates '
    'fully correct. Before finishing your response, assign the reward using the following format:\n\n'
    'Reward: <score>\n\n'
    'For example:\nReward: 0.85\n\n'
    '=== Dialogue history ===\n{prompt}\n\n'
    '=== Candidate response ===\n{completion}\n\n'
    'Now analyze the candidate response and end with a single line "Reward: <score>".')


@dataclass
class RewardSpec:
    """How one model reward (the ``--orm`` / ``--prm`` model id) will be served.

    ``kind`` is one of ``scalar`` (a seq_cls/reranker/decision RM, scored by a forward readout),
    ``generative_reuse`` (a causal_lm judge sharing the sampler's engine), ``generative_independent``
    (a judge on its own engine), ``api`` (an http(s) endpoint through an OpenAI-compatible client).
    ``parallel_spec`` is this model's OWN parallel layout, distinct from the run's.
    """

    kind: str
    model_id: Optional[str] = None
    adapter: Optional[str] = None
    task_type: Optional[str] = None
    #: Classification-head size for a SCALAR reward model (1 for a seq_cls score head). Carried so the
    #: frozen build re-resolves the SAME head instead of re-inferring causal_lm from the checkpoint.
    num_labels: Optional[int] = None
    #: Identity overrides for a SCALAR reward model, aligned with the channel's model slots.
    model_type: Optional[str] = None
    revision: Optional[str] = None
    template_name: Optional[str] = None
    parallel_spec: Optional[str] = None
    #: The slot's service name (adapter directory basename, or the full adapter string on a basename
    #: collision; a bare-model slot's model id). Names the metric column and ``sandbox_rewards``; the
    #: multi-tenant head routing key is a separate ``reward_slot_<i>`` owned by the builder.
    adapter_name: Optional[str] = None

    @property
    def display_name(self) -> str:
        return self.adapter_name or self.model_id or self.adapter or 'judge'


@dataclass
class ChannelCompanions:
    """The per-channel companion lists a reward model's identity is aligned with (all optional).

    Each list carries exactly one entry per model id in the channel, or ``None`` for all-default;
    ``parallel_spec`` carries the channel models' own parallel layouts (``--orm_parallel_spec`` /
    prm twin), a single layout broadcasting to all of them.
    """

    adapters: Optional[List[str]] = None
    model_types: Optional[List[str]] = None
    task_types: Optional[List[str]] = None
    model_revisions: Optional[List[str]] = None
    template_names: Optional[List[str]] = None
    parallel_spec: Optional[List[str]] = None


@dataclass
class ChannelPlan:
    """One merged ``--orm`` / ``--prm`` list resolved, order preserved.

    ``entries`` holds, at the position the user typed each item, either a rule spec (a registered
    name / plugin class / callable -- anything is_registered_reward accepts) or a :class:`RewardSpec`.
    Order preservation is what lets the channel's ``*_weights`` align with the typed list.
    """

    entries: List[Any]

    @property
    def rules(self) -> List[Any]:
        from .reward import is_registered_reward
        return [entry for entry in self.entries if is_registered_reward(entry)]

    @property
    def specs(self) -> List[RewardSpec]:
        return [entry for entry in self.entries if isinstance(entry, RewardSpec)]


def split_channel(items: List[Any]) -> Tuple[List[Any], List[str]]:
    """Split a merged channel list into ``(rule_items, model_ids)`` -- the device-planning truth source."""
    from .reward import is_registered_reward
    rules = [item for item in items if is_registered_reward(item)]
    model_ids = [item for item in items if not is_registered_reward(item)]
    return rules, model_ids


def aligned_parallel_specs(spec: Any, n: int) -> List[Optional[str]]:
    """One parallel layout per reward model: a single layout broadcasts, a list aligns positionally.

    Accepts the legacy single-string spelling and the per-model list alike; None is all-default.
    """
    if spec is None:
        return [None] * n
    if isinstance(spec, str):
        return [spec] * n
    values = list(spec)
    if len(values) == 1:
        return values * n
    if len(values) != n:
        raise ValueError(f'parallel_spec must carry one layout per reward model ({n} model(s)) or a single '
                         f'layout to broadcast, but got {len(values)}: {values}.')
    return values


def _align_companion(values: Optional[List[Any]], n: int, channel: str, field: str) -> List[Any]:
    """One value per model slot: None is all-default, a single entry broadcasts, a list aligns positionally."""
    if values is None:
        return [None] * n
    values = list(values)
    if len(values) == 1:
        return values * n
    if len(values) != n:
        raise ValueError(f'--{channel}_{field} must carry one entry per model slot ({n} slot(s)) or a single '
                         f'entry to broadcast, but got {len(values)}: {values}.')
    return values


def _channel_slots(items: List[Any], adapters: Optional[List[str]], sampler_model: Optional[str],
                   channel: str) -> Tuple[List[Tuple[Optional[str], Optional[str]]], List[str]]:
    """The (base, adapter) model slots a channel resolves to, plus its bare model ids (rules excluded).

    The adapter list defines the slots: a single base id broadcasts across N adapters, N base ids align
    1:1, and no base id reuses the policy sampler (``sampler_model``) for every adapter. Without adapters
    the bare model ids are the slots.
    """
    _, model_ids = split_channel(list(items))
    adapters = list(adapters) if adapters else []
    if adapters:
        n = len(adapters)
        if len(model_ids) == n:
            bases = list(model_ids)
        elif len(model_ids) == 1:
            bases = [model_ids[0]] * n
        elif not model_ids:
            bases = [sampler_model] * n
        else:
            raise ValueError(f'--{channel} carries {len(model_ids)} model ids but --{channel}_adapters carries '
                             f'{n} adapters: give one base id to broadcast across the adapters, one base id per '
                             'adapter, or no base id to reuse the policy sampler.')
        slots = list(zip(bases, adapters))
    else:
        slots = [(model_id, None) for model_id in model_ids]
    return slots, model_ids


def channel_slot_count(items: List[Any], adapters: Optional[List[str]]) -> int:
    """The number of model scoring slots a channel resolves to (rules excluded)."""
    slots, _ = _channel_slots(items, adapters, None, 'channel')
    return len(slots)


def is_api_endpoint(value: Optional[str]) -> bool:
    """Whether a channel entry names an external OpenAI-compatible endpoint rather than a checkpoint."""
    return isinstance(value, str) and value.startswith(('http://', 'https://'))


def reuses_sampler(base: Optional[str], sampler_model: Optional[str], backend: str) -> bool:
    """Whether a slot's base IS the model the run samples with, so a generative judge rides that
    sampler instead of loading an engine of its own. A backend that loads no local engine has
    nothing to reuse."""
    return backend not in {'client', 'no'} and base is not None and base == sampler_model


def _classified_slots(items: List[Any], adapters: Optional[List[str]], task_types: Optional[List[str]],
                      sampler_model: Optional[str], backend: str,
                      channel: str) -> List[Tuple[Optional[str], Optional[str], bool]]:
    """``(base, adapter, keeps_weights_resident)`` per slot, decided WITHOUT resolving any checkpoint.

    The one hub-free classifier of slot residency, shared by device planning and engine LoRA sizing.
    Three shapes load no weights of their own, by the SAME predicates :func:`resolve_reward_model`
    picks their kind with: an adapter-only slot (the policy sampler is its engine), an http(s)
    endpoint, and the policy's own base scored generatively. A scalar RM on the policy's base is
    declared with ``--<channel>_task_type seq_cls`` and stays resident.
    """
    slots, _ = _channel_slots(items, adapters, sampler_model, channel)
    tasks = _align_companion(task_types, len(slots), channel, 'task_type')
    classified = []
    for (base, adapter), task in zip(slots, tasks):
        rides_sampler = base is None or (reuses_sampler(base, sampler_model, backend) and task not in SCALAR_TASK_TYPES)
        classified.append((base, adapter, not (rides_sampler or is_api_endpoint(base))))
    return classified


def channel_slot_groups(items: List[Any],
                        adapters: Optional[List[str]],
                        parallel_spec: Any,
                        channel: str = 'channel',
                        sampler_model: Optional[str] = None,
                        backend: str = 'vllm',
                        task_types: Optional[List[str]] = None) -> List[Tuple[Optional[str], Optional[str]]]:
    """Ordered merge groups for resource planning: one per base id that keeps weights resident.

    Mirrors :func:`resolve_channel`'s slot construction without resolving model kinds (no hub access),
    so the plan can size one engine group per base before any model is built. ``resolve_channel`` guards
    that a base carries a single kind and a single layout, so grouping by base here matches grouping by
    (base, kind) there.
    """
    classified = _classified_slots(items, adapters, task_types, sampler_model, backend, channel)
    layouts = aligned_parallel_specs(parallel_spec, len(classified) or 1)
    groups: Dict[Optional[str], Optional[str]] = {}
    for (base, _adapter, resident), layout in zip(classified, layouts):
        if resident:
            groups.setdefault(base, layout)
    return list(groups.items())


def reuse_judge_adapters(reward_config: Any, model_config: 'ModelConfig', backend: str) -> List[str]:
    """The reward LoRAs that ride the SAMPLING engine, across both channels, deduped in order.

    A sampler-reusing judge scores through ``adapter_path``, which selects a LoRA the engine already
    holds, so the engine must reserve a slot for each before its first request. Decided WITHOUT
    resolving any checkpoint (:func:`_classified_slots`), so config-time LoRA sizing and the sampler
    build read the same answer.
    """
    paths: List[str] = []
    for channel in ('orm', 'prm'):
        slots = _classified_slots(
            list(getattr(reward_config, channel, None) or []), getattr(reward_config, f'{channel}_adapters', None),
            getattr(reward_config, f'{channel}_task_type', None), model_config.portable_model_id, backend, channel)
        for base, adapter, resident in slots:
            if not resident and adapter and not is_api_endpoint(base) and adapter not in paths:
                paths.append(adapter)
    return paths


#: Reward kinds that keep their model resident on a device group of their own.
RESIDENT_KINDS = frozenset({'scalar', 'generative_independent'})


def merge_groups(specs: List[RewardSpec]) -> List[List[RewardSpec]]:
    """Split resolved specs into merge groups: one group per base id, in first-appearance order.

    ``resolve_channel`` refuses a base carrying two kinds, so every group shares ONE engine (the
    device-planning counterpart is :func:`channel_slot_groups`). A ``generative_reuse`` judge
    rides the policy sampler and an ``api`` judge rides an external endpoint, so neither keeps
    weights resident and neither is grouped -- callers build those per spec.
    """
    groups: Dict[Optional[str], List[RewardSpec]] = {}
    for spec in specs:
        if spec.kind in RESIDENT_KINDS:
            groups.setdefault(spec.model_id, []).append(spec)
    return list(groups.values())


def _slot_service_names(slots: List[Tuple[Optional[str], Optional[str]]]) -> List[Optional[str]]:
    """An adapter slot's directory basename (the full adapter string when two basenames collide), a
    bare-model slot's model id."""
    basenames = [os.path.basename(adapter.rstrip('/')) for _base, adapter in slots if adapter]
    names: List[Optional[str]] = []
    for base, adapter in slots:
        if adapter:
            bn = os.path.basename(adapter.rstrip('/'))
            names.append(adapter if basenames.count(bn) > 1 else bn)
        else:
            names.append(base)
    return names


def channel_service_names(items: List[Any],
                          adapters: Optional[List[str]],
                          sampler_model: Optional[str] = None,
                          channel: str = 'channel') -> List[Optional[str]]:
    """The service names a channel's model slots resolve to (for ``sandbox_rewards`` derivation), without
    resolving model kinds (no hub access)."""
    slots, _ = _channel_slots(items, adapters, sampler_model, channel)
    return _slot_service_names(slots)


def _assign_service_names(specs: List['RewardSpec'], channel: str) -> None:
    """Name each slot for metrics / sandbox routing; refuse a name shared by two slots."""
    names = _slot_service_names([(spec.model_id, spec.adapter) for spec in specs])
    for spec, name in zip(specs, names):
        spec.adapter_name = name
    if len(set(names)) != len(names):
        dup = sorted({name for name in names if names.count(name) > 1})
        raise ValueError(f'--{channel} reward slots share the service name {dup}: an adapter basename collides '
                         'with another slot (a bare model id or another adapter); rename the adapter directory '
                         'or use distinct model ids.')


def _expand_channel(items: List[Any], model_ids: List[str], slot_payloads: List[Any]) -> List[Any]:
    """Walk the typed channel, expanding each model entry to its adapter slots in order; rules pass through.

    ``slot_payloads`` carries one payload per model slot (a RewardSpec for resolve, a service name for
    weight narrowing). A single base entry broadcasts to all its slots; adapter-only slots append after
    the rules. The result order is what the channel weights align to positionally.
    """
    from .reward import is_registered_reward

    n = len(slot_payloads)
    per_entry = (n // len(model_ids)) if model_ids else 0
    entries: List[Any] = []
    cursor = 0
    for item in items:
        if is_registered_reward(item):
            entries.append(item)
        else:
            for _ in range(per_entry):
                entries.append(slot_payloads[cursor])
                cursor += 1
    if not model_ids:
        entries.extend(slot_payloads)
    return entries


def channel_entry_names(items: List[Any],
                        adapters: Optional[List[str]],
                        sampler_model: Optional[str] = None,
                        channel: str = 'channel') -> List[Any]:
    """The ordered expanded entry names a channel's weights align to: rule items as typed, model slots by
    service name (no hub access). Used to narrow ``orm_weights`` past the served slots."""
    slots, model_ids = _channel_slots(items, adapters, sampler_model, channel)
    return _expand_channel(items, model_ids, _slot_service_names(slots))


def resolve_reward_model(value: Optional[str],
                         adapter: Optional[str],
                         sampler_model: Optional[str],
                         backend: str,
                         model_type: Optional[str] = None,
                         task_type: Optional[str] = None) -> Optional[RewardSpec]:
    """Decide HOW a model reward is served, from its value plus the sampling backend.

    An http(s) URL is an API judge (checked FIRST); otherwise the checkpoint's task_type decides
    scalar vs generative; ``value=None`` with an ``adapter`` reuses the sampler's model as a
    generative judge. ``model_type``/``task_type`` are threaded INTO ``resolve_model_info``
    (family auto-matching can be ambiguous, and the head decides scalar-vs-generative).
    """
    local_backend = backend not in {'client', 'no'}
    if value is None:
        if adapter is None:
            return None
        if not local_backend:
            raise ValueError(f'orm_adapters/prm_adapters={adapter!r} without a model id in the channel means '
                             f'"reuse the sampler\'s model as a generative judge", but backend={backend!r} '
                             'loads no local sampler to reuse. Point the channel at a local generative '
                             'model or an http(s) endpoint.')
        return RewardSpec('generative_reuse', model_id=sampler_model, adapter=adapter, task_type='causal_lm')
    if is_api_endpoint(value):
        # The endpoint owns its weights, so a local LoRA has nothing to mount on; ApiJudgeReward never
        # reads spec.adapter, and accepting it would silently drop a slot the user asked to be scored.
        if adapter is not None:
            raise ValueError(f'adapter {adapter!r} is attached to the api judge endpoint {value!r}: the endpoint '
                             'serves its own weights, so a local LoRA cannot be mounted on it. Drop the adapter '
                             'for that slot, or point the slot at a local model id.')
        return RewardSpec('api', model_id=value)
    from swift.dev.model.loader import resolve_model_info

    # A forced seq_cls carries num_labels=1 by definition (one score head); resolve_model_info
    # requires num_labels to size the head and a plain checkpoint bears none.
    info_num_labels = 1 if task_type == 'seq_cls' else None
    model_info = resolve_model_info(value, model_type=model_type, task_type=task_type, num_labels=info_num_labels)
    resolved_task = model_info.task_type or 'causal_lm'
    if resolved_task in SCALAR_TASK_TYPES:
        return RewardSpec(
            'scalar', model_id=value, adapter=adapter, task_type=resolved_task, num_labels=model_info.num_labels)
    if resolved_task in GENERATIVE_TASK_TYPES:
        if reuses_sampler(value, sampler_model, backend):
            return RewardSpec('generative_reuse', model_id=value, adapter=adapter, task_type=resolved_task)
        return RewardSpec('generative_independent', model_id=value, adapter=adapter, task_type=resolved_task)
    raise ValueError(f'reward model {value!r} resolved to task_type={resolved_task!r}, which is neither a scalar '
                     f'RM {sorted(SCALAR_TASK_TYPES)} nor a generative judge {sorted(GENERATIVE_TASK_TYPES)}.')


def resolve_channel(items: List[Any], companions: ChannelCompanions, *, channel: str, sampler_model: Optional[str],
                    backend: str) -> ChannelPlan:
    """Resolve one merged ``--orm`` / ``--prm`` list into an ordered :class:`ChannelPlan`.

    The adapter list defines the model slots: a single base id broadcasts across N adapters, N base ids
    align 1:1, and no base id reuses the policy sampler for every adapter. Without adapters the base ids
    are the (bare-model) slots. Companions align to the slots (a single entry broadcasts). Entries keep
    the typed order, each model entry expanding to its adapter slots, so the channel weights align
    positionally with the resolved scorers.
    """
    slots, model_ids = _channel_slots(items, companions.adapters, sampler_model, channel)
    n = len(slots)
    if len(set(slots)) != len(slots):
        raise ValueError(f'--{channel} repeats a (model, adapter) scoring slot: {slots}. Each base+adapter scores '
                         'once per channel; list it once and weigh it through the channel weights.')
    spec_layouts = aligned_parallel_specs(companions.parallel_spec, n or 1)
    model_type_list = _align_companion(companions.model_types, n, channel, 'model_type')
    task_type_list = _align_companion(companions.task_types, n, channel, 'task_type')
    revision_list = _align_companion(companions.model_revisions, n, channel, 'model_revision')
    template_list = _align_companion(companions.template_names, n, channel, 'template')

    specs: List[RewardSpec] = []
    for index, (base, adapter) in enumerate(slots):
        # Explicit model_type/task_type must be resolved BEFORE the call: resolve_model_info needs them
        # up front (family matching and the head that decides scalar-vs-generative).
        spec = resolve_reward_model(
            base, adapter, sampler_model, backend, model_type=model_type_list[index], task_type=task_type_list[index])
        if spec is None:
            raise ValueError(f'--{channel} slot base={base!r} adapter={adapter!r} resolved to no reward model.')
        spec.parallel_spec = spec_layouts[index]
        spec.model_type = model_type_list[index]
        spec.revision = revision_list[index]
        spec.template_name = template_list[index]
        specs.append(spec)
    _assign_service_names(specs, channel)
    _check_merge_groups(specs, channel)

    # Expand the typed entries: each model entry yields its adapter slots in order; rules stay in place.
    return ChannelPlan(entries=_expand_channel(items, model_ids, specs))


def _check_merge_groups(specs: List['RewardSpec'], channel: str) -> None:
    """A base id merges into one engine: it must carry a single kind and a single parallel layout.

    Same-base mixed kind (a scalar RM beside a generative judge) is out of scope -- they need different
    engines; same-base different layout is refused because a shared engine has one mesh.
    """
    kinds: Dict[Optional[str], List[str]] = {}
    groups: Dict[Tuple[Optional[str], str], List[Optional[str]]] = {}
    for spec in specs:
        kinds.setdefault(spec.model_id, []).append(spec.kind)
        groups.setdefault((spec.model_id, spec.kind), []).append(spec.parallel_spec)
    for base, kind_list in kinds.items():
        if len(set(kind_list)) > 1:
            raise ValueError(f'--{channel} mixes reward kinds {sorted(set(kind_list))} on base {base!r}: one base '
                             'merges into one engine, which scores one kind; use a different base id for the '
                             'other kind.')
    for (base, kind), layouts in groups.items():
        if len(layouts) > 1 and len(set(layouts)) > 1:
            raise ValueError(f'--{channel} merges {len(layouts)} adapters on base {base!r} ({kind}) into one '
                             f'engine, but they declare different parallel_spec {layouts}: a shared engine has '
                             'one mesh; give the group a single layout.')


def resolve_reward_channel(reward_config: Any, channel: str, sampler_model: Optional[str], backend: str) -> ChannelPlan:
    """One ``--orm`` / ``--prm`` channel of a RewardConfig -> its resolved :class:`ChannelPlan`.

    A None RewardConfig means "no reward channel at all": every field reads as its empty default.
    """
    return resolve_channel(
        list(getattr(reward_config, channel, None) or []),
        ChannelCompanions(
            adapters=getattr(reward_config, f'{channel}_adapters', None),
            model_types=getattr(reward_config, f'{channel}_model_type', None),
            task_types=getattr(reward_config, f'{channel}_task_type', None),
            model_revisions=getattr(reward_config, f'{channel}_model_revision', None),
            template_names=getattr(reward_config, f'{channel}_template', None),
            parallel_spec=getattr(reward_config, f'{channel}_parallel_spec', None),
        ),
        channel=channel,
        sampler_model=sampler_model,
        backend=backend,
    )


def judge_parse_fn(reward_config: Any, channel: str) -> Any:
    """The channel's verdict parser: ``--orm_parser`` / ``--prm_parser``, else ``parse_judge_score``.

    A generative judge's score is read out of free text, and the convention is the user's to
    define; the plugin owns that reading wherever the judge runs (reuse / independent / api).
    """
    spec = getattr(reward_config, f'{channel}_parser', None)
    if spec is None:
        return parse_judge_score
    from swift.dev.reward.parser import reward_parser
    from swift.dev.utils.plugin import PluginRegistry
    return PluginRegistry.resolve(reward_parser, spec, config=reward_config)


class RewardModel:
    """One frozen forward-only model handle: a scalar RM scorer, or a reference/teacher logp scorer.

    ``score`` runs this model's readout head over rows (call it from inside a remote boundary, never
    from the driver); ``logps`` runs ``forward_only(output_key='logps')`` over feature refs (TODO
    (swift->twinkle): slice_dp must shard ref-valued list kwargs with the inputs shard).
    ``disable_adapter`` marks a policy-actor owner whose ``logps`` forwards ``disable_lora=True``.
    """

    def __init__(self,
                 model: Any,
                 template: Any = None,
                 *,
                 disable_adapter: bool = False,
                 display_name: Optional[str] = None,
                 adapter_name: Optional[str] = None,
                 task: str = 'seq_cls'):
        self.model = model
        self.template = template
        #: The metric-column label (the RewardSpec's display name); rules carry the registry's.
        self.display_name = display_name or 'reward'
        self.disable_adapter = disable_adapter
        #: The multi-tenant routing key: a shared frozen model carries several LoRA tenants, and this
        #: selects which adapter's head scores (None = the model's default group, a single-adapter RM).
        self.adapter_name = adapter_name
        #: Which readout scores: 'seq_cls'/'reranker' pool a classification head, 'decision' reads an
        #: option distribution through the template's own record builder and reward fold.
        self.task = task

    def score(self, rows: List[Dict[str, Any]]) -> List[float]:
        """Score rows with this model's readout head -> one float per row."""
        if self.task == 'decision':
            return self._score_decision(rows)
        return self._score_classification(rows)

    def _score_classification(self, rows: List[Dict[str, Any]]) -> List[float]:
        """task='seq_cls' routes both backends through the score head; a row is re-encoded with this
        model's template from its conversation alone.
        """
        from twinkle.data_format import conversation

        from swift.dev.utils.scoring import collect

        # Scoring is an inference-side encode: a training intent asks seq_cls for a label no scoring
        # row carries.
        features = [self.template.encode(copy.deepcopy(conversation(row)), intent=INFER) for row in rows]
        # Scoring rows carry no labels, so no loss is computed: on megatron the adapter group's default
        # loss (cross-entropy) would crash on ``labels=None``; the score is the head's logits alone.
        outputs = self.model.forward_only(
            inputs=features, return_logits=True, task='seq_cls', compute_loss=False, **self._tenant())
        # Under ray, forward_only hands back a LazyCollect Future; materialise BEFORE any tensor
        # conversion (torch.as_tensor probes len(), which fails on a remote 0-d tensor).
        logits = collect(outputs.get('logits'))
        if logits is None:
            raise RuntimeError('reward model forward returned no logits.')
        logits = torch.as_tensor(logits)
        if logits.dim() != 2:
            # twinkle's seq_cls postprocess already pools at the last valid token; a 3-d tensor
            # here means pooling never happened -- refuse instead of owning the rule twice.
            raise RuntimeError(f'reward model logits must be pooled [B, C], got shape {tuple(logits.shape)}')
        if logits.shape[-1] > 1:
            # A multi-class head carries C logits per row; take the positive-class probability,
            # else reshape(-1) leaks C scores per row.
            logits = torch.softmax(logits.float(), dim=-1)[..., -1]
        return logits.reshape(-1).tolist()

    def _score_decision(self, rows: List[Dict[str, Any]]) -> List[float]:
        """The decision (System-1) readout: the template builds a question record from each row, the
        head scores its options, and the template folds that distribution into one reward.

        The row is encoded WHOLE, not through ``conversation()``: a decision template reads
        ``kinds`` / ``questions`` / ``options``, which the conversation field whitelist drops.
        """
        from swift.dev.utils.scoring import collect

        features = [self.template.encode(copy.deepcopy(row), intent=INFER) for row in rows]
        outputs = collect(
            self.model.forward_only(
                inputs=features, return_logits=True, task='decision', compute_loss=False, **self._tenant()))
        # The WHOLE output is materialised, not just logits: decode_decision also reads option_mask
        # and counts, which under ray are remote values of their own.
        preds, _logprobs = self.template.decode_decision(outputs, top_logprobs=1)
        scores = []
        for index, record in enumerate(preds):
            if len(record) != 1:
                # A decision RM scores one question per candidate; silently taking the first of
                # several would score a different question than the template's reward fold reads.
                raise ValueError(f'decision reward row {index} carries {len(record)} questions; a reward '
                                 'record must ask exactly one (the template reads kinds[0]).')
            scores.append(self.template.decision_reward(record))
        return scores

    def _tenant(self) -> Dict[str, Any]:
        return {'adapter_name': self.adapter_name} if self.adapter_name else {}

    #: The reward protocol (``scorer(trajectories)``) a ``FunctionWorker`` calls.
    __call__ = score

    def logps(self, features: List[Any], **kwargs: Any) -> Any:
        """Per-token response logps over ``features`` (per-sample refs or plain features)."""
        forward_kwargs = {'output_key': 'logps', **kwargs}
        if self.disable_adapter:
            forward_kwargs['disable_lora'] = True
        return self.model.forward_only(inputs=features, **forward_kwargs)

    def shutdown(self) -> None:
        shutdown = getattr(self.model, 'shutdown', None)
        if shutdown is not None:
            shutdown()


def render_conversation(messages: Optional[List[Dict[str, Any]]]) -> str:
    """Flatten a message list into ``Role: content`` lines, matching ``GenRMPlugin.messages_to_query``."""
    lines = []
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        role = message.get('role')
        content = message.get('content')
        if not role or not content:
            continue
        lines.append(f'{str(role).capitalize()}: {content}')
    return '\n'.join(lines)


def parse_judge_score(text: Optional[str]) -> Optional[float]:
    """Read a judge's numeric verdict out of its free-form output.

    Prefers the last prompted ``Reward: <score>`` convention (tolerating optional Markdown
    emphasis such as ``**Reward:** 0.85`` or ``Reward: **0.85**``); falls back to the first
    bare number. Returns ``None`` (recorded as ``nan``) when nothing numeric is found, rather
    than guessing 0 -- a silent 0 would rank an unparseable verdict as a genuinely bad candidate.
    """
    if not text:
        return None
    matches = re.findall(r'\bReward[*_`]*[ \t]*:[ \t*`_]*(-?\d+(?:\.\d+)?)', text, flags=re.IGNORECASE)
    if matches:
        return float(matches[-1])
    match = re.search(r'-?\d+(?:\.\d+)?', text)
    if match:
        return float(match.group(0))
    return None


def judge_query(template: str, prompt_messages: Optional[List[Dict[str, Any]]], completion: str) -> str:
    """Render one judge prompt: the conversation that produced a candidate, plus the candidate itself."""
    messages = list(prompt_messages or [])
    # The candidate arrives as the trailing assistant turn of ``messages``; strip it so the prompt is
    # the conversation alone and the completion is supplied verbatim through the template.
    if messages and messages[-1].get('role') == 'assistant':
        messages = messages[:-1]
    return template.format(prompt=render_conversation(messages), completion=completion)


def judge_trajectory(template: str, trajectory: Dict[str, Any]) -> Dict[str, Any]:
    """The judge's input for one candidate: its trailing assistant turn, under the conversation before it.

    ``GenerativeWorker``'s ``prompt_fn`` (bound with ``functools.partial``) and :class:`ApiJudgeReward`
    both read the candidate this way. The candidate's media travels with it: a judge scoring a
    screenshot answers about the image, and a local template reads media top-level exactly as the
    scalar path's ``conversation()`` does.
    """
    messages = trajectory.get('messages') or []
    query = judge_query(template, messages[:-1], messages[-1]['content'] if messages else '')
    judge_input: Dict[str, Any] = {'messages': [{'role': 'user', 'content': query}]}
    for key in ('images', 'videos', 'audios'):
        if trajectory.get(key):
            judge_input[key] = trajectory[key]
    return judge_input


class ApiJudgeReward:
    """LLM-as-judge reward served by a remote OpenAI-compatible endpoint.

    Same judge prompt and score parser as the local judge; the client is opened on first use so
    the reward pickles into the scorer worker that runs it.
    """

    def __init__(self,
                 base_url: str,
                 *,
                 model: Optional[str] = None,
                 api_key: Optional[str] = None,
                 judge_template: Optional[str] = None,
                 parse_fn: Optional[Any] = None,
                 max_workers: int = 8,
                 timeout: float = 600.0):
        from twinkle import requires
        requires('openai')

        if not model:
            raise ValueError('an API judge reward needs the model name the endpoint serves; pass '
                             '--judge_model <name> (the endpoint\'s /chat/completions model).')
        self.model = model
        self.base_url = base_url
        self.api_key = api_key or os.environ.get('OPENAI_API_KEY')
        self.timeout = timeout
        self.template = judge_template or DEFAULT_JUDGE_TEMPLATE
        self.parse_fn = parse_fn or parse_judge_score
        self.max_workers = max_workers

    def __call__(self, trajectories: List[Dict[str, Any]], **kwargs) -> List[Optional[float]]:
        from concurrent.futures import ThreadPoolExecutor

        requests = [judge_trajectory(self.template, trajectory) for trajectory in trajectories]
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            texts = list(pool.map(self._one, requests))
        return [self.parse_fn(text) for text in texts]

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop('_client', None)
        return state

    def _one(self, judge_input: Dict[str, Any]) -> str:
        # Built OUTSIDE the request guard: an unsupported media kind is a configuration error, not
        # a transient request failure, and must not degrade into a silent nan score.
        messages = self._messages(judge_input)
        client = self.__dict__.get('_client')
        if client is None:
            from openai import OpenAI
            client = self.__dict__.setdefault(
                '_client', OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout))
        try:
            completion = client.chat.completions.create(
                model=self.model, messages=messages, temperature=0.0, max_tokens=JUDGE_MAX_NEW_TOKENS)
        except Exception as exc:  # noqa: BLE001
            # Degrade to an unparseable (nan) score rather than ending a long run: a rate-limited
            # judge on one candidate must not abort the whole run.
            logger.warning(f'API judge request failed, scoring this candidate as unparseable: {exc}')
            return ''
        return completion.choices[0].message.content or ''

    @staticmethod
    def _messages(judge_input: Dict[str, Any]) -> List[Dict[str, Any]]:
        """A judge input as OpenAI chat messages: the protocol has no top-level media field, so images
        become ``image_url`` content parts on the user turn ``judge_trajectory`` built."""
        for key in ('videos', 'audios'):
            if judge_input.get(key):
                raise ValueError(f'an API judge cannot send {key}: the OpenAI chat protocol carries images only. '
                                 'Score this candidate with a local generative judge instead.')
        messages = judge_input['messages']
        images = judge_input.get('images')
        if not images:
            return messages
        content = [{'type': 'text', 'text': messages[0]['content']}]
        content.extend({'type': 'image_url', 'image_url': {'url': ApiJudgeReward._data_uri(image)}} for image in images)
        return [{**messages[0], 'content': content}]

    @staticmethod
    def _data_uri(image: Any) -> str:
        """One image as an OpenAI ``image_url`` value: a URL or data URI passes through, anything else
        (a local path, raw bytes, a PIL image) is re-encoded as a PNG data URI."""
        if isinstance(image, str) and image.startswith(('http://', 'https://', 'data:')):
            return image
        from io import BytesIO
        from twinkle.utils import load_image

        buffer = BytesIO()
        load_image(image).save(buffer, format='PNG')
        return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()
