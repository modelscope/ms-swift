# Copyright (c) ModelScope Contributors. All rights reserved.
"""The distillation teacher signal, issued from the driver: one teacher forward per update and the loss kwargs it feeds."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Sequence, Tuple

from swift.dev.utils.scoring import collect, copy_inputs, response_token_scores

if TYPE_CHECKING:
    from swift.dev.recipe.resources import DistillResources


def _run_grouped(tasks: Sequence[Tuple[Any, Callable[[], Any]]]) -> List[Any]:
    """Run teacher forwards grouped by placement: groups overlap as threads, within a group serial.

    Teachers on disjoint device groups overlap wall-clock; one group stays strictly serial (two
    forwards on the same cards would only race for memory). A single group runs inline.
    """
    groups: Dict[Any, List[int]] = {}
    for index, (key, _task) in enumerate(tasks):
        groups.setdefault(key, []).append(index)
    results: List[Any] = [None] * len(tasks)
    if len(groups) <= 1:
        for index, (_key, task) in enumerate(tasks):
            results[index] = task()
        return results

    def _run_group(indices: List[int]) -> None:
        for index in indices:
            results[index] = tasks[index][1]()

    with ThreadPoolExecutor(max_workers=len(groups)) as pool:
        for future in [pool.submit(_run_group, indices) for indices in groups.values()]:
            future.result()
    return results


def _forward_kwargs(scorer: Any, train_batch_size: int, disable_lora: bool) -> Dict[str, Any]:
    """The teacher forward's per-rank micro-batch size and the adapter switch."""
    kwargs: Dict[str, Any] = {'micro_batch_size': max(1, train_batch_size // scorer.device_mesh.data_world_size)}
    if disable_lora:
        kwargs['disable_lora'] = True
    return kwargs


def _response_logps(scorer: Any, features: List[dict], *, train_batch_size: int, disable_lora: bool = False) -> List[List[float]]:
    """Score ``features`` with ``forward_only`` -> one response-token logp list per feature.

    The features form one update, so one whole-batch call -- the dispatch splits it per rank --
    is the whole story. The response projection runs on the scoring ranks (``output_frame``), so
    this process never opens a feature: under ray the rows travel as references.
    ``response_token_scores`` resolves the pending return, so a teacher that failed raises here.
    """
    frame = scorer.forward_only(
        inputs=features, output_frame='response', output_fields=('logps',), compute_loss=False,
        **_forward_kwargs(scorer, train_batch_size, disable_lora))
    return response_token_scores(frame, features)


def teacher_signal(cluster: "DistillResources", trajs: List[Dict[str, Any]], use_student: bool) -> Dict[str, Any]:
    """One update's teacher signal in the cluster's ``signal`` form, as the loss kwargs that consume it.

    The teacher forward is issued HERE, by the driver: ``forward_only`` returns a pending handle
    whose payload stays a reference, so the full-vocab logits (GKD) never materialise in this
    process -- the training ranks dereference them when ``forward_backward`` consumes these kwargs.
    The response-only logps (OPSD / MOPD) are resolved here, one float per response token, so a
    teacher that failed raises in the driver. ``trajs`` are rollout trajectories (on-policy) or
    encoded dataset rows (off-policy); under ray they travel as references, so every read of their
    contents happens on a carrier's actor, never here. ``use_student`` is the update's on/off-policy
    flag -- only GKD reads it (``apply_sft_loss`` adds the supervised CE term to a dataset-sourced
    update).
    """
    options = cluster.teacher_options
    train_batch_size = options['train_batch_size']
    if cluster.signal == 'logits':
        teacher = cluster.teachers[0]
        offload = bool(options.get('offload'))
        if offload:
            teacher.reload_to_gpu()
        try:
            logits = teacher.forward_only(
                inputs=copy_inputs(trajs), return_logits=True, compute_loss=False,
                **_forward_kwargs(teacher, train_batch_size, options.get('disable_lora', False)))['logits']
        finally:
            if offload:
                teacher.offload_to_cpu()
        return {
            'teacher_logits': logits,
            'topk': options.get('gkd_logits_topk'),
            'apply_sft_loss': bool(options.get('sft_alpha', 0.0) > 0 and not use_student),
        }
    if cluster.signal == 'logps':
        # The privileged re-encode reads each row's messages / response tokens, so it runs on the
        # carrier's actor -- the driver holds the rows as references and never opens one.
        privileged = collect(cluster.privileged(trajs, require_teacher_prompt=True))
        return {
            'teacher_logps': _response_logps(
                cluster.teachers[0], privileged, train_batch_size=train_batch_size, disable_lora=options.get('disable_lora', False))
        }
    # K response-only channels, overlapped across disjoint placements, plus the mixture weights.
    # A dict keeps the teacher axis separate from DP/micro-batch slicing of each sample channel.
    # ``teacher`` must be bound per task: a free loop variable is late-binding, so every channel
    # would score with the LAST teacher and the mixture would silently collapse to K copies of it.
    tasks = [
        (options['teacher_groups'][index],
         lambda index=index, teacher=teacher: _response_logps(teacher, trajs, train_batch_size=train_batch_size))
        for index, teacher in enumerate(cluster.teachers)
    ]
    signal_kwargs: Dict[str, Any] = {'teacher_logps': dict(enumerate(_run_grouped(tasks)))}
    if options.get('teacher_weights') is not None:
        # Mixture weights are global scalars; tuples are broadcast by DP dispatch.
        signal_kwargs['teacher_weights'] = tuple(options['teacher_weights'])
    return signal_kwargs
