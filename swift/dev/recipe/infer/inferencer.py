# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import contextlib
import copy
import dataclasses
import functools
import hashlib
import json
import math
import numpy as np
import os
import stat
import time
from dataclasses import asdict
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Tuple

from swift.dev.recipe.base import Recipe
from swift.dev.recipe.utils import close_driver_preserving_error
from swift.dev.template.conventions import MEDIA_INPUT_KEYS
from swift.dev.utils.logger import get_logger
from swift.dev.utils.scoring import collect

if TYPE_CHECKING:
    from swift.dev.config import (DatasetConfig, DistributedConfig, GenerationConfig, InferConfig, ModelConfig,
                                  QuantizeConfig, RewardConfig, RolloutConfig, TemplateConfig)

logger = get_logger()

#: The DeviceGroup name the sampling engine occupies under ray (matches the training assembly).
SAMPLER_GROUP = 'sampler'

#: The prompt-row column carrying each driven prompt's row index (it rides the trajectory back).
_ROW_INDEX = '_infer_row_index'

#: Top logprobs requested when scoring a generative reranker; both the positive and negative
#: tokens must land in this window (20 fits vLLM's and sglang's default ``max_logprobs``).
_GENERATIVE_RERANKER_TOP_LOGPROBS = 20

#: The single refusal for ``--mode remote``; both the dataset path and the interactive REPL gate
#: raise this exact text, so the wording cannot drift between the two entry points.
REMOTE_MODE_REFUSAL = ('--mode remote does not apply to swift infer: remote generation is an OpenAI call '
                       'against a `swift deploy` server (/chat/completions for text, /infer for token ids and '
                       'logprobs). Drop --mode remote and use a local sampler, or call the server directly.')


class Inferencer(Recipe):
    """The infer entry point: a sampling path and a forward-pass path, split inside ``__call__``.

    A causal LM samples a candidate group per prompt, optionally scores it, then emits rows
    through the ``output_format`` strategy; pooling tasks and ``generative_reranker`` never
    sample: one forward pass, one value per row.
    """

    def __init__(
        self,
        model_config: ModelConfig,
        template_config: TemplateConfig,
        dataset_config: DatasetConfig,
        infer_config: InferConfig,
        generation_config: Optional[GenerationConfig],
        *,
        reward_config: Optional[RewardConfig],
        rollout_config: Optional[RolloutConfig],
        backend: str,
        engine_args: Optional[Dict[str, Any]],
        distributed_config: Optional[DistributedConfig],
        adapters: Optional[List[str]],
        quantize_config: Optional[QuantizeConfig],
        max_rows: Optional[int],
        split_dataset_ratio: float,
        output_path: Optional[str],
        shutdown: bool,
    ) -> None:
        self.model_config = model_config
        self.template_config = template_config
        self.dataset_config = dataset_config
        self.infer_config = infer_config
        self.generation_config = generation_config
        self.reward_config = reward_config
        self.rollout_config = rollout_config
        self.backend = backend
        self.engine_args = engine_args
        # No DistributedConfig given is the Config default, the same one the CLI parses: a ray run
        # whose width is every visible device. There is no second 'local when omitted' default here.
        from swift.dev.config import DistributedConfig

        self.distributed_config = distributed_config or DistributedConfig()
        self.adapters = adapters
        self.quantize_config = quantize_config
        self.max_rows = max_rows
        self.split_dataset_ratio = split_dataset_ratio
        self.output_path = output_path
        self.shutdown = shutdown

    def __call__(self) -> List[Dict[str, Any]]:  # noqa: C901
        from twinkle.patch import apply_patch

        from swift.dev.builder import (apply_generation_baseline, build_parallel_mesh, build_sampler, build_template,
                                       is_pooling_task, load_model_processor, load_prompt_only_rows, to_sampling_params)
        from swift.dev.dataset.storage import store_output_complete, store_writer_kind
        # transformers>=5.2 pulls kernel repos from the Hub during a kernelized load; route them
        # through ModelScope (USE_HF=1 keeps the original HF source).
        from swift.dev.patch.transformers_hub_kernels import TransformersHubKernelPatch
        from swift.dev.reward.scorer import resolve_reward_channel, reuse_judge_adapters

        apply_patch(None, TransformersHubKernelPatch())

        model_config = self.model_config
        infer_config = self.infer_config
        reward_config = self.reward_config
        distributed_config = self.distributed_config
        if distributed_config.mode == 'remote':
            # Every infer path samples or forwards through an engine built in this process; a served
            # engine is reached through the server's OpenAI API instead, not through swift infer.
            raise ValueError(REMOTE_MODE_REFUSAL)

        # A pooling task or generative_reranker never samples: one forward pass, one value per row.
        # Split before the sampling-side validation, which reads knobs a forward pass never uses.
        task_type = model_config.task_type or 'causal_lm'
        if self.backend == 'openai' and (is_pooling_task(task_type)
                                         or task_type in ('generative_reranker', 'decision')):
            raise ValueError(f'--sampler openai serves chat generation only, not task_type={task_type!r}: the forward '
                             'pass needs a local model. Use a local sampler for this task.')
        if is_pooling_task(task_type) or task_type in ('generative_reranker', 'decision'):
            return self._forward_pass(task_type)

        num_return = infer_config.num_return_sequences
        output_format = infer_config.output_format
        # A harness rollout (agent runs its own multi-request loop) is multi-turn even without max_turns,
        # which under harness is only a tool-loop bound; record its episode evidence in the multi-turn shape.
        multi_turn_enabled = bool(
            self.rollout_config
            and (self.rollout_config.max_turns is not None or self.rollout_config.harness is not None))
        self._validate_sampling(num_return, output_format, multi_turn_enabled)
        # Fill unset knobs from the model's generation_config.json baseline; the OpenAI backend has
        # no local model (--model is only the served name), so the server keeps its own defaults.
        local_model = None if self.backend == 'openai' else model_config.model
        apply_generation_baseline(self.generation_config, local_model)

        # Resolve reward channels BEFORE twinkle init and the sampler build: a model spec decides
        # an RM's DeviceGroup (declared at init) and a reuse judge's reward LoRA in the engine.
        orm_plan = resolve_reward_channel(reward_config, 'orm', model_config.portable_model_id, self.backend)
        prm_plan = resolve_reward_channel(reward_config, 'prm', model_config.portable_model_id, self.backend)
        reuse_adapters = reuse_judge_adapters(reward_config, model_config, self.backend)
        if self.backend == 'openai' and any(spec.kind == 'generative_reuse' for plan in (orm_plan, prm_plan)
                                            for spec in plan.specs):
            # A judge reusing the sampler scores through a reward LoRA resident in the engine; a served
            # model has no slot for one, and the API would silently score with the base model.
            raise ValueError('--sampler openai cannot reuse the sampler as a generative judge: the served model '
                             'cannot load a reward LoRA. Point --orm at an http(s) judge endpoint instead.')
        reward_groups = _reward_device_groups(orm_plan, prm_plan, distributed_config)
        if reward_groups and (distributed_config.mode != 'ray'):
            raise ValueError(f'reward channel(s) {[name for name, _, _ in reward_groups]} keep their own model '
                             'resident on GPU and need a dedicated DeviceGroup, which only '
                             "DistributedConfig.mode='ray' can place. Run with mode='ray', "
                             'or use a sampler-reusing generative judge / an http(s) endpoint, which need no '
                             'extra device.')
        from swift.dev.config import sampler_engine_parallel

        # parallel_spec (else the engine's own size knobs) is the sampler's layout: tp*pp the cards
        # one worker spans, dp the replica count. An in-process run declares no group, so it is not
        # resolved there.
        layout = (
            sampler_engine_parallel(distributed_config, self.rollout_config, self.backend)
            if distributed_config.mode == 'ray' else (1, 1, None))
        sampler_world_size = _initialize_for_sampling(
            distributed_config,
            reward_groups,
            sampler_needs_devices=self.backend not in ('no', 'openai'),
            # A vLLM/SGLang worker spans tp*pp cards; any other engine keeps sampler_gpus_per_worker.
            sampler_gpus_per_worker=_sampler_gpus_per_worker(layout, self.infer_config.sampler_gpus_per_worker),
            sampler_replicas=layout[2],
        )

        rows = load_prompt_only_rows(self.dataset_config, self.max_rows, self.split_dataset_ratio)
        if not rows:
            raise ValueError('run_infer got an empty dataset. Set DatasetConfig.dataset or .val_dataset.')
        logger.info(f'run_infer: {len(rows)} prompts, backend={self.backend}, '
                    f'num_return_sequences={num_return}, output_format={output_format}')

        # The storage layer owns the writer policy: a checkpointed writer for 'dpo'/resume when the
        # format honours it, an incremental writer for plain 'all' runs, else one write at the end.
        writer_kind = store_writer_kind(
            self.output_path, infer_config.store_format, checkpoint=(output_format == 'dpo' or infer_config.resume))
        if writer_kind == 'batch' and output_format == 'dpo':
            logger.warning(f"output_format='dpo' with store_format={infer_config.store_format!r} writes one "
                           'store at the end, so it cannot checkpoint/resume a long best-of-n run; use '
                           '--store_format jsonl for that.')
        if writer_kind == 'checkpoint':
            from twinkle.utils import Platform

            local_world = max(1, int(Platform.get_world_size()))
            if local_world > 1 and (distributed_config.mode != 'ray'):
                # The checkpoint writer owns one tmp/state file and gathers nothing: multi-rank
                # torchrun would corrupt them, so reject the multi-rank local launch up front.
                raise ValueError(f'a checkpointed run (output_format={output_format!r}, resume={infer_config.resume}) '
                                 f'needs a single driving process, but this launch has {local_world} local ranks, each '
                                 'of which would write the same checkpoint files. Run it under DistributedConfig.mode='
                                 "'ray', or with a single rank.")
            if store_output_complete(self.output_path) and not infer_config.override_exist_file:
                logger.info(f'run_infer: {self.output_path} exists and override_exist_file is False; nothing to do.')
                return []

        cache = _CandidateCache(infer_config.cache_files)
        quant_method = getattr(self.quantize_config, 'quant_method', None)
        if self.backend in ('no', 'openai') and quant_method is not None:
            raise ValueError(f'quant_method={quant_method!r} cannot affect sampler={self.backend!r}, which loads no '
                             'local model. Configure quantization on the remote server or omit --quant_method.')

        template = None
        adapter_path = self.adapters[0] if self.adapters else None
        # A reuse judge's reward LoRA must be resident before the first request, so merge it into
        # the sampling adapters the engine is built with.
        sampler_adapters = list(self.adapters or [])
        for reward_adapter in reuse_adapters:
            if reward_adapter not in sampler_adapters:
                sampler_adapters.append(reward_adapter)
        if self.backend == 'openai':
            # No engine/mesh/local weights: --model is the served name and the server applies its own
            # chat template for generation. --adapters are SERVER-side LoRA references (twinkle:// or a
            # served weight dir) the rollout forwards as adapter_uri; nothing loads into a local engine.
            # A token budget needs token-level accounting: build the local swift template (tokenizer
            # only, no GPU) so the rollout uses TurnLedger and enforces max_trajectory_tokens / truncation
            # exactly as a training rollout does. Without a budget the reply stays text-only.
            if getattr(self.rollout_config, 'max_trajectory_tokens', None):
                _, processor = load_model_processor(model_config)
                template = build_template(self.template_config, processor)
            sampler = build_sampler(
                model_config,
                backend='openai',
                adapters=sampler_adapters or None,
                base_url=infer_config.infer_url,
                api_key=infer_config.infer_api_key,
                template=template,
            )
        elif self.backend != 'no':
            _, processor = load_model_processor(model_config)
            template = build_template(self.template_config, processor)
            sampler = build_sampler(
                model_config,
                backend=self.backend,
                engine_args=self.engine_args,
                # Under ray the dispatch REQUIRES a DeviceMesh (no global fallback), so a dp=1 run
                # keeps its real 1-rank mesh; the group width is always resolved, so the mesh is sized.
                device_mesh=build_parallel_mesh(
                    _sampler_mesh_config(distributed_config, sampler_world_size),
                    none_if_single_rank=(distributed_config.mode != 'ray'),
                ),
                template=template,
                adapters=sampler_adapters or None,
                remote_group=(SAMPLER_GROUP if distributed_config.mode == 'ray' else None),
                quantize_config=self.quantize_config,
            )
        else:
            sampler = None

        orm_funcs, prm_funcs, scorer_names = _build_scorers(
            infer_config,
            reward_config,
            orm_plan,
            prm_plan,
            sampler=sampler,
            model_config=model_config,
            template_config=self.template_config,
            backend=self.backend,
            engine_args=self.engine_args,
            distributed_config=distributed_config,
            quantize_config=self.quantize_config,
        )
        # Every scorer yields one column of the matrix both channels land in; the channel arithmetic
        # stays on this side (see _combined).
        from swift.dev.utils.scoring import build_reward_weights

        self._scorers = [*orm_funcs, *prm_funcs]
        self._scorer_names = scorer_names
        self._orm_count = len(orm_funcs)
        self._orm_weights = build_reward_weights(getattr(reward_config, 'orm_weights', None), len(orm_funcs)).tolist()
        self._prm_weights = build_reward_weights(getattr(reward_config, 'prm_weights', None), len(prm_funcs)).tolist()

        # One rollout for every generation entry: single-turn is the one-turn degenerate. Tools are
        # opt-in through RolloutConfig.tools; infer drives the rollout in this process.
        rollout = None
        if sampler is not None:
            from swift.dev.builder.streaming import build_rollout
            from swift.dev.config import RolloutConfig

            rollout = build_rollout(
                sampler,
                template,
                self.rollout_config or RolloutConfig(),
                sampling_params=asdict(to_sampling_params(self.generation_config)),
                adapter_path=adapter_path,
            )

        rows = _plan_rows(rows, infer_config)
        from swift.dev.dataset.storage import open_store_writer

        writer = open_store_writer(
            self.output_path,
            infer_config.store_format,
            store_fields=infer_config.store_fields,
            checkpoint=(output_format == 'dpo' or infer_config.resume),
            resume=infer_config.resume,
            override=infer_config.override_exist_file,
        )
        # Throughput/token summary: prompts and generated tokens are counted as groups complete,
        # then reported once at the end.
        start_time = time.perf_counter()
        emit = {'dpo': _emit_dpo}.get(output_format, _emit_all)
        try:
            results, num_prompts, num_generated_tokens, drive_state = self._drive(
                rows=rows,
                rollout=rollout,
                cache=cache,
                writer=writer,
                emit=emit,
                num_return=num_return,
                multi_turn_enabled=multi_turn_enabled,
            )
        finally:
            for scorer in self._scorers:
                shutdown = getattr(scorer, 'shutdown', None)
                if shutdown is not None:
                    shutdown()
            if rollout is not None:
                rollout.close()
            # Only an engine OWNS a shutdown; the OpenAI client sampler has none (the served engine
            # belongs to its server), so the face is probed rather than assumed.
            if self.shutdown and sampler is not None:
                shutdown = getattr(sampler, 'shutdown', None)
                if shutdown is not None:
                    shutdown()

        writer.finish(results)
        runtime = time.perf_counter() - start_time
        stats: Dict[str, Any] = {
            'num_prompts': num_prompts,
            'runtime': round(runtime, 3),
            'prompts/s': round(num_prompts / runtime, 3) if runtime > 0 else 0.0,
        }
        if num_generated_tokens:
            stats['num_generated_tokens'] = num_generated_tokens
            stats['tokens/s'] = round(num_generated_tokens / runtime, 1) if runtime > 0 else 0.0
        logger.info(f'run_infer stats: {stats}')
        # A run that answered nothing is a failure, not an empty success; prompts a prior run
        # already wrote (a resume) are not owed an answer.
        owed = len(rows) - max(0, getattr(writer, '_resume_from', -1))
        if num_prompts == 0 and owed > 0:
            raise RuntimeError(_no_answer_message(owed, stats, drive_state))
        # ``owed`` counts dataset rows, ``num_prompts`` only rows this rank wrote: their difference
        # is "dropped" on a single-rank run only (torchrun shards the rows across ranks).
        from twinkle.utils import Platform

        if 0 < num_prompts < owed and Platform.get_world_size() == 1:
            # Partial shortfall: the run wrote fewer rows than it owed; name how many arrived with
            # an empty answer -- the rest never reached the writer (failed episode / sampler drop).
            missing = owed - num_prompts
            unreached = missing - drive_state.get('empty_answer_groups', 0)
            thinking = drive_state.get('thinking_only_groups', 0)
            detail = (f'{thinking} of them completed generation with the whole response inside an OPEN '
                      'thinking block (non-empty reasoning_content, empty final answer): a thinking-first '
                      'template spends a small max_new_tokens budget entirely on reasoning. Raise '
                      'max_new_tokens or disable thinking (--enable_thinking false) to answer them.'
                      if thinking else 'Their groups completed generation but the final answer decoded empty; see the '
                      'sampler / infer_url and the dataset.')
            if unreached > 0:
                detail += (f' {unreached} of them never reached the writer (a failed episode, or the sampler '
                           "dropped them): see the 'episode ... skipped' warnings and the sampler log.")
            logger.warning('run_infer answered %d of the %d prompt(s) it owed; %d were dropped. %s', num_prompts, owed,
                           missing, detail)
        if infer_config.metric:
            if output_format != 'all':
                logger.warning(
                    "metric=%r applies only to output_format='all' rows, which carry one "
                    'response/labels to score; %r rows store a whole candidate group, so the '
                    "metric is skipped. Re-run with output_format='all' for a metric.",
                    infer_config.metric,
                    output_format,
                )
            else:
                logger.info(f'run_infer metric: {compute_metric(results, infer_config.metric)}')
        return results

    def _validate_sampling(self, num_return: int, output_format: str, multi_turn_enabled: bool) -> None:
        """The sampling-path knob combinations that cannot be honoured, rejected up front."""
        infer_config = self.infer_config
        if output_format == 'dpo':
            if num_return < 2:
                raise ValueError(f"output_format='dpo' needs num_return_sequences >= 2 to have both a "
                                 f'chosen and a rejected candidate, got {num_return}.')
            if infer_config.n_best_to_keep >= num_return:
                raise ValueError(f'n_best_to_keep={infer_config.n_best_to_keep} must be < '
                                 f'num_return_sequences={num_return}: the lowest-scoring candidate becomes '
                                 'the rejected response, so it cannot also be a positive.')
        if infer_config.score_ground_truth and multi_turn_enabled:
            raise ValueError('score_ground_truth cannot combine with a multi-turn rollout: the reference answer has '
                             "no tool trajectory to score against the candidates'. Turn off score_ground_truth, or "
                             'run single-turn.')
        if infer_config.generation_strict is False:
            # Honoured nowhere: TransformersSampler.sample has a per-row strict tolerance, but the
            # rollout does not thread it through, so the knob is unreachable from config.
            logger.warning('generation_strict=False has no effect on this path: the rollout engine '
                           'does not thread the sampler-side per-row strictness through generate, '
                           'so it cannot be reached from config. The flag is accepted only for CLI '
                           'compatibility.')

    def _drive(  # noqa: C901
        self,
        *,
        rows: List[Dict[str, Any]],
        rollout: Any,
        cache: '_CandidateCache',
        writer: Any,
        emit: Any,
        num_return: int,
        multi_turn_enabled: bool,
    ) -> Tuple[List[Dict[str, Any]], int, int, Dict[str, int]]:
        """Emit every prompt's candidate group: cached ones first, the rest streamed through a driver.

        Groups are emitted in DRAW order, so the checkpoint's count equals the prompts consumed
        and a resume skips exactly the emitted prefix. torchrun drives one shard per rank, ray
        one process. Returns ``(rows, prompts emitted, generated tokens, state)``; ``state``
        carries the empty-answer counters the zero-result diagnosis reads.
        """
        from swift.dev.builder import build_lazy_dataloader, prompt_row, split_prompt_and_reference
        from swift.dev.builder.streaming import build_streaming_driver
        from swift.dev.config import RolloutConfig

        infer_config = self.infer_config
        template_config = self.template_config
        results: List[Dict[str, Any]] = []
        # Resume point: the count of prompts a prior run already wrote (its checkpoint), or 0 for a
        # fresh run (no checkpoint writer, or no state file).
        resume_from = max(0, getattr(writer, '_resume_from', -1))
        state = {'prompts': 0, 'tokens': 0, 'processed': 0, 'empty_answer_groups': 0, 'thinking_only_groups': 0}

        def prompt(index: int) -> Tuple[Dict[str, Any], Optional[str]]:
            # The trajectory is what the sampler generates from, the reference is emit's label anchor;
            # the trailing assistant turn moves from one to the other in one owner.
            trajectories, references = split_prompt_and_reference([rows[index]], template_config)
            return trajectories[0], references[0]

        def emit_group(index: Optional[int], candidates: List[Dict[str, Any]]) -> None:
            out_rows: List[Dict[str, Any]] = []
            answered = [candidate for candidate in candidates if _decoded(candidate)]
            if index is not None and candidates and not answered:
                # The group arrived but every final answer decoded empty; remember why so the
                # zero-result fatal can name the real cause.
                state['empty_answer_groups'] += 1
                if any(_last_assistant_reasoning(candidate) for candidate in candidates):
                    state['thinking_only_groups'] += 1
            candidates = answered
            if index is not None and candidates:
                state['prompts'] += 1
                state['tokens'] += sum(_generated_token_count(candidate) for candidate in candidates)
                trajectory, ground_truth = prompt(index)
                scores, named_orm = self._score_group(candidates, rows[index], trajectory, ground_truth)
                out_rows = emit(
                    rows[index],
                    trajectory,
                    ground_truth,
                    candidates,
                    scores,
                    infer_config,
                    multi_turn=multi_turn_enabled,
                    named_orm=named_orm,
                )
                results.extend(out_rows)
            # Written even for empty groups: under torchrun gather every rank must enter the same
            # number of writer calls, or the all_gather inside the writer mismatches and hangs.
            writer.write(out_rows)
            state['processed'] += 1
            writer.checkpoint(state['processed'])

        # Cache short-circuit: a prompt already covered by cache_files is emitted verbatim, never
        # driven, so only the rest pay for generation.
        to_sample: List[int] = []
        for index in range(len(rows)):
            hit = cache.lookup(prompt(index)[0], num_return, multi_turn=multi_turn_enabled)
            if hit is None:
                to_sample.append(index)
            elif state['processed'] < resume_from:
                state['processed'] += 1  # a prior run emitted it; the restored tmp file holds its rows
            else:
                emit_group(index, hit)
        # The draws a prior run already emitted are the first ones of the in-order stream.
        draw_skip = max(0, resume_from - state['processed'])
        state['processed'] += min(draw_skip, len(to_sample))
        pending = to_sample[draw_skip:]
        if not pending:
            return results, state['prompts'], state['tokens'], state
        if rollout is None:
            raise ValueError("sampler='no' requires cache_files to cover every input prompt.")
        from twinkle.data_format import user_data_get

        # The row index rides in the drawn row's packed user_data, so a returned group finds its
        # row again across cache gaps and torchrun sharding.
        source, system = rows, getattr(template_config, 'system', None)
        dataloader = build_lazy_dataloader(
            pending,  # the dataset is the list of the rows' own indices
            lambda index, return_length=False: prompt_row({
                **source[index], _ROW_INDEX: index
            }, system),
            seed=0,
            shuffle=False,
            batch_size=_prompt_batch_size(infer_config.batch_size),
        )

        def row_index(group):
            index = user_data_get(group[0].get('user_data'), _ROW_INDEX)
            if index is None:
                raise ValueError(f'a sampled group came back without {_ROW_INDEX!r} in its user_data; '
                                 'it cannot be matched to its prompt row')
            return index

        # One group per batch, about _GROUPS_AHEAD rows of episodes running ahead of the emitter.
        driver = build_streaming_driver(
            dataloader=dataloader,
            rollout=rollout,
            rollout_config=(self.rollout_config or RolloutConfig()),
            batch_size=num_return,
            num_generations=num_return,
            num_train_epochs=1,
            max_staleness=max(0,
                              math.ceil(max(num_return * 4, 8) / num_return) - 1),
        )
        done: Dict[int, List[Dict[str, Any]]] = {}
        next_ordinal = 0
        try:
            for batch, _facts in driver:
                # group_key is the driver's draw ordinal of the group's prompt (stamped on every row)
                done[int(batch[0]['group_key'])] = batch
                while next_ordinal in done:
                    group = done.pop(next_ordinal)
                    emit_group(row_index(group), group)
                    next_ordinal += 1
        finally:
            close_driver_preserving_error(driver)
        # A group the driver dropped (an episode failed) never arrived; it counts as consumed, so
        # the groups behind it are emitted now, in order.
        for ordinal in range(next_ordinal, max(done, default=next_ordinal - 1) + 1):
            group = done.get(ordinal)
            emit_group(row_index(group) if group else None, group or [])
        return results, state['prompts'], state['tokens'], state

    def _forward_pass(self, task_type: str) -> List[Dict[str, Any]]:
        """The non-sampling path: one forward pass over the rows, one plain value per row.

        Pooling tasks route by backend: vLLM/SGLang via ``sampler.encode``, transformers via
        ``build_model`` + ``forward_only``. ``generative_reranker`` is generation-scored on
        vLLM/SGLang. ``decision`` models use the sampler's native decision pooler (vLLM: d3/clef,
        SGLang: kev/clef), refuse a wrong-engine pick, and fall back to the transformers forward
        when no sampler serves the family at all. Label comes from the row's ``label`` column.
        """
        from swift.dev.builder import build_template_spec
        from swift.dev.recipe.infer.decision_serving import is_sglang_decision_template, is_vllm_decision_template

        rows = _forward_rows(self.dataset_config, self.max_rows, self.split_dataset_ratio, self.distributed_config)
        reranker_use_activation = self.infer_config.reranker_use_activation

        if task_type == 'decision':
            # Route on the resolved family (an unset --template falls back to the loader's default),
            # the same name the template is built under.
            decision_family = build_template_spec(self.template_config, self.model_config).template_type
            if (self.backend in ('sglang', 'vllm')
                    and ((self.backend == 'sglang' and is_sglang_decision_template(decision_family)) or
                         (self.backend == 'vllm' and is_vllm_decision_template(decision_family)))):
                per_row = _decision_via_sampler(
                    self.model_config,
                    self.template_config,
                    self.distributed_config,
                    rows,
                    decision_family,
                    self.engine_args,
                    self.shutdown,
                    backend=self.backend,
                    adapters=self.adapters,
                )
                return _finalize_forward_results(rows, per_row, task_type, self.backend, self.output_path,
                                                 self.infer_config.metric)
            elif self.backend in ('vllm', 'sglang'):
                from swift.dev.recipe.infer.decision_serving import SGLANG_DECISION_TEMPLATES, VLLM_DECISION_TEMPLATES

                supported = [
                    name for name in ('sglang', 'vllm')
                    if decision_family in (SGLANG_DECISION_TEMPLATES if name == 'sglang' else VLLM_DECISION_TEMPLATES)
                ]
                if supported:
                    # The family IS sampler-scorable and the user picked the wrong engine: refusing
                    # beats a fallback that would silently ignore the engine knobs they set.
                    raise ValueError(f'sampler={self.backend!r} has no native decision pooler for the '
                                     f'{decision_family!r} family: use --sampler {" / ".join(supported)} for it, '
                                     'or drop --sampler to score it on the transformers forward.')
                # No sampler serves this family at all (e.g. jev): the transformers forward is the
                # family's own scoring path, so falling back is its normal route, not a downgrade.
                logger.info(f'run_infer: sampler={self.backend!r} has no pooling head for the {decision_family!r} '
                            'scoring_head; running the transformers forward instead.')
            per_row = _decision_via_transformers(
                self.model_config,
                self.template_config,
                self.distributed_config,
                rows,
                self.adapters,
                self.quantize_config,
                max_batch_size=(self.engine_args or {}).get('max_batch_size'),
            )
            return _finalize_forward_results(rows, per_row, task_type, self.backend, self.output_path,
                                             self.infer_config.metric)

        # The trajectories are built per request chunk inside each path, never for the whole dataset.
        if self.backend in ('vllm', 'sglang'):
            if task_type == 'generative_reranker':
                per_row = _generative_reranker_via_sampler(
                    self.model_config,
                    self.template_config,
                    self.generation_config,
                    self.distributed_config,
                    rows,
                    self.adapters,
                    self.quantize_config,
                    self.backend,
                    self.engine_args,
                    self.shutdown,
                    reranker_use_activation,
                )
            else:
                per_row = _pooling_via_sampler(
                    self.model_config,
                    self.template_config,
                    self.distributed_config,
                    rows,
                    self.adapters,
                    self.quantize_config,
                    self.backend,
                    self.engine_args,
                    self.shutdown,
                    reranker_use_activation,
                )
        else:
            per_row = _forward_via_transformers(
                self.model_config,
                self.template_config,
                self.distributed_config,
                rows,
                self.adapters,
                self.quantize_config,
                max_batch_size=(self.engine_args or {}).get('max_batch_size'),
                reranker_use_activation=reranker_use_activation,
            )

        return _finalize_forward_results(rows, per_row, task_type, self.backend, self.output_path,
                                         self.infer_config.metric)

    def _score_group(self, candidates: List[Any], row: Dict[str, Any], trajectory: Dict[str, Any],
                     ground_truth: Optional[str]) -> Tuple[Optional[List[float]], Optional[List[Dict[str, Any]]]]:
        """Score one prompt's candidates -> (one combined float each, named ORM scores each).

        A scored ground truth is appended as the normalisation anchor, then trimmed back off --
        it is never emitted as a candidate. The named ORM block is the per-channel evidence the
        multi-turn emit records as ``rewards.orm`` (the same column RL's CompletionLog reads).
        """
        if not self._scorers:
            return None, None
        columns = {key: value for key, value in row.items() if key != 'messages'}
        scored = [{**columns, **candidate} for candidate in candidates]
        if self.infer_config.score_ground_truth and ground_truth:
            # trajectory['messages'] already has the reference turn stripped, so prompt +
            # ground_truth-as-assistant is the correct single-turn conversation (multi-turn refused).
            scored.append({
                **columns,
                'messages':
                copy.deepcopy(trajectory['messages']) + [{
                    'role': 'assistant',
                    'content': ground_truth
                }],
            })
        from swift.dev.utils.scoring import collect

        matrix = [list(values) for values in zip(*(collect(scorer(scored)) for scorer in self._scorers))]
        orm_names = self._scorer_names[:self._orm_count]
        named_orm = [dict(zip(orm_names, row[:self._orm_count])) for row in matrix[:len(candidates)]]
        return self._combined(matrix)[:len(candidates)], named_orm

    def _combined(self, matrix: List[List[Optional[float]]]) -> List[float]:
        """The matrix's two channel blocks -> one score per candidate (weight, normalise, sum).

        The ORM block is scaled by ``orm_channel_weight``, the PRM block at 1.0;
        ``normalize_rewards`` min-maxes each channel BEFORE the sum so raw range cannot dominate.
        """
        scores = [0.0] * len(matrix)
        total = len(self._scorers)
        # The kind rides in the tuple, not derived from `start`: a PRM-only config has _orm_count == 0,
        # so its PRM block also starts at 0 and an index-derived label would misname it "ORM".
        blocks = (
            ('ORM', 0, self._orm_count, self._orm_weights, self.infer_config.orm_channel_weight),
            ('PRM', self._orm_count, total, self._prm_weights, 1.0),
        )
        for kind, start, end, weights, scale in blocks:
            if start == end:
                continue
            channel = [[row[index] for index in range(start, end)] for row in matrix]
            # Check EACH scorer column: a column dead for every candidate (all None/NaN) must raise
            # naming it; one unparseable row stays a skip.
            for offset in range(end - start):
                if all(row[offset] is None or row[offset] != row[offset] for row in channel):
                    scorer = self._scorers[start + offset]
                    names = getattr(self, '_scorer_names', None)
                    name = names[start + offset] if names else getattr(scorer, 'name', type(scorer).__name__)
                    raise ValueError(
                        f'The {kind} scorer {name!r} produced no usable score for any of the {len(channel)} '
                        'candidates (all None/NaN). It would silently contribute 0 to the combined score. '
                        'Fix the scorer, or drop it from --orm/--prm.')
            # nan-aware weighted sum: an unparseable verdict (None) scores 0 for that scorer
            # rather than poisoning the whole candidate.
            weighted = [
                sum(
                    (float(value) * weight
                     for value, weight in zip(row, weights) if value is not None and value == value),
                    0.0,
                ) for row in channel
            ]
            if self.infer_config.normalize_rewards:
                weighted = _min_max(weighted)
            scores = [total + scale * value for total, value in zip(scores, weighted)]
        return scores


def _sampler_mesh_config(distributed_config: 'DistributedConfig',
                         sampler_world_size: Optional[int]) -> 'DistributedConfig':
    """The DistributedConfig the sampler mesh is built from: one rank per sampler worker.

    A worker spans more than one card when the engine is tp*pp wide (or sampler_gpus_per_worker says
    so for transformers); the worker count is then not the run's card count and the sampler is a pure
    data-parallel layout over the workers; the config's own layout does not describe it.
    """
    if sampler_world_size is None or sampler_world_size == distributed_config.world_size:
        return distributed_config
    return dataclasses.replace(distributed_config, parallel_spec=f'dp{sampler_world_size}')


def _sampler_gpus_per_worker(layout: Tuple[int, int, Optional[int]], sampler_gpus_per_worker: int = 1) -> int:
    """Cards one sampler worker spans, from the layout :func:`sampler_engine_parallel` resolved.

    A vLLM/SGLang engine is tp*pp cards wide and the sampler group splits exactly that way;
    ``sampler_gpus_per_worker`` then only has to agree (1, the default, follows the engine). Any other
    engine -- transformers above all, whose model is sharded by device_map -- keeps the
    ``sampler_gpus_per_worker`` spelling alone.
    """
    per_worker = max(1, sampler_gpus_per_worker)
    width = layout[0] * layout[1]
    if width > 1:
        if per_worker not in (1, width):
            raise ValueError(f'sampler_gpus_per_worker={per_worker} disagrees with the sampler layout '
                             f'(tp*pp={width}): one worker spans exactly tp*pp cards. Drop '
                             '--sampler_gpus_per_worker, or pass the same width.')
        return width
    return per_worker


def _reward_device_groups(orm_plan: Any, prm_plan: Any,
                          distributed_config: Optional['DistributedConfig']) -> List[Tuple[str, int, int]]:
    """(name, world_size, gpus_per_worker) for each GPU-resident reward merge group, 'orm' then 'prm'.

    Only merge groups keeping weights resident need a device group (one engine per group); width and
    GPUs per rank come from the group's parallel_spec, else one GPU per rank on the run's world size.
    """
    from twinkle import DeviceMesh

    from swift.dev.reward.scorer import merge_groups

    groups: List[Tuple[str, int, int]] = []
    for plan, name in zip((orm_plan, prm_plan), ('orm', 'prm')):
        group_list = merge_groups(plan.specs)
        for index, group in enumerate(group_list):
            group_name = name if len(group_list) == 1 else f'{name}{index}'
            if group[0].parallel_spec:
                mesh = DeviceMesh.from_spec(group[0].parallel_spec)
                groups.append((group_name, mesh.world_size, mesh.tp_world_size or 1))
            else:
                width = distributed_config.world_size if distributed_config is not None else None
                groups.append((group_name, width or 1, 1))
    return groups


def _initialize_for_sampling(distributed_config: 'DistributedConfig',
                             reward_groups: List[Tuple[str, int, int]],
                             *,
                             sampler_needs_devices: bool = True,
                             sampler_gpus_per_worker: int = 1,
                             sampler_replicas: Optional[int] = None) -> Optional[int]:
    """Initialize twinkle, giving the sampler -- and each GPU-resident reward model -- its own group.

    Under mode='ray' each GPU-resident reward is placed in its own disjoint DeviceGroup, targeted
    by name via ``remote_group``; local mode declares no groups. ``sampler_needs_devices=False``
    ('openai'/'no') occupies no card, so no sampler group is declared. The sampler group spans
    every card, one worker per ``sampler_gpus_per_worker`` cards; a written ``sampler_replicas``
    limits it to that many workers. Returns the sampler's rank count (one rank per worker), the
    world size of the mesh the sampler is built with.
    """
    import twinkle
    from twinkle import DeviceGroup, Platform

    if distributed_config.mode != 'ray':
        # An in-process run (torchrun or a single process): the sampler builds plainly, and the
        # caller has already refused any GPU-resident reward channel that would need a group.
        twinkle.initialize(mode='local')
        return None
    groups: List[Tuple[str, List[int], int]] = []
    start = 0
    sampler_world_size = None
    if sampler_needs_devices:
        cards = distributed_config.world_size
        gpus_per_worker = max(1, sampler_gpus_per_worker)
        if sampler_replicas is None:
            if cards % gpus_per_worker != 0:
                raise ValueError(f"sampler_gpus_per_worker={gpus_per_worker} must divide the sampler's "
                                 f'{cards} cards evenly (each worker shards across that many cards).')
            sampler_world_size = cards // gpus_per_worker
            sampler_ranks = cards
        else:
            sampler_world_size = sampler_replicas
            sampler_ranks = sampler_world_size * gpus_per_worker
            if sampler_ranks > cards:
                raise ValueError(f'the sampler layout names {sampler_world_size} replicas of {gpus_per_worker} '
                                 f'cards each ({sampler_ranks} cards), but the run has {cards} cards.')
        groups.append((SAMPLER_GROUP, list(range(sampler_ranks)), gpus_per_worker))
        start = sampler_ranks
    for name, world_size, gpus_per_worker in reward_groups:
        groups.append((name, list(range(start, start + world_size)), gpus_per_worker))
        start += world_size
    twinkle.initialize(
        mode='ray',
        groups=[
            DeviceGroup(
                name=name, ranks=ranks, device_type=Platform.get_platform().__name__, gpus_per_worker=gpus_per_worker)
            for name, ranks, gpus_per_worker in groups
        ],
    )
    return sampler_world_size


def _build_scorers(
    infer_config: 'InferConfig',
    reward_config: Optional['RewardConfig'],
    orm_plan: Any,
    prm_plan: Any,
    *,
    sampler: Any,
    model_config: 'ModelConfig',
    template_config: 'TemplateConfig',
    backend: str,
    engine_args: Optional[Dict[str, Any]],
    distributed_config: Optional['DistributedConfig'],
    quantize_config: Optional['QuantizeConfig'],
) -> Tuple[List[Any], List[Any], List[str]]:
    """Build both channels' scorers from their resolved plans -> ``(orm_funcs, prm_funcs, names)``.

    ``names`` is the per-column display name in matrix order; ``_combined``'s refusal needs it to
    name WHICH scorer died. Runs after the sampler is built so a generative judge can reuse it.
    """
    from twinkle.reward import FunctionWorker

    from swift.dev.builder import build_reward_group, build_reward_model
    from swift.dev.config import RolloutConfig
    from swift.dev.reward.reward import get_reward_funcs
    from swift.dev.reward.scorer import RESIDENT_KINDS, RewardSpec, judge_parse_fn, merge_groups

    ray = distributed_config.mode == 'ray'
    dist = distributed_config
    rollout_config = RolloutConfig()

    def _channel_funcs(plan: Any, name: str) -> Tuple[List[Any], List[str]]:
        build_kwargs = dict(
            model_config=model_config,
            template_config=template_config,
            distributed_config=dist,
            rollout_config=rollout_config,
            backend=backend,
            sampler=sampler,
            engine_args=engine_args,
            judge_template=getattr(reward_config, 'judge_template', None),
            judge_model=getattr(reward_config, 'judge_model', None),
            quantize_config=quantize_config,
            parse_fn=judge_parse_fn(reward_config, name))
        # One engine per merge group, in the order _reward_device_groups sized them, so remote_group
        # names the group's device group; a reuse judge or an api endpoint builds per spec.
        scorer_by_spec = {}
        group_list = merge_groups(plan.specs)
        for index, group in enumerate(group_list):
            group_name = name if len(group_list) == 1 else f'{name}{index}'
            group_scorers = build_reward_group(
                group,
                remote_group=group_name if ray else None,
                worker_group=None,
                instance_prefix=f'{group_name}_',
                **build_kwargs)
            # The positional assembly below trusts a 1:1 spec->scorer correspondence; a short return
            # would silently misalign orm_weights, so refuse it instead of zipping.
            if len(group_scorers) != len(group):
                raise ValueError(f'reward group {group_name!r} built {len(group_scorers)} scorers for '
                                 f'{len(group)} specs; the channel weights would misalign.')
            for spec, scorer in zip(group, group_scorers):
                scorer_by_spec[id(spec)] = scorer
        rule_count = len(plan.rules)
        for spec in plan.specs:
            if spec.kind not in RESIDENT_KINDS:
                scorer_by_spec[id(spec)] = build_reward_model(
                    spec, **build_kwargs, instance_id=f'{name}{rule_count + len(scorer_by_spec)}')
        # Assemble in the typed entries order, as resolve_reward_scorers does for training: orm_weights
        # and the named columns align positionally, so a rule typed after a model or an api judge typed
        # before a resident RM keeps its place instead of being reshuffled by build kind.
        funcs, names = [], []
        rule_index = 0
        for entry in plan.entries:
            if isinstance(entry, RewardSpec):
                funcs.append(scorer_by_spec[id(entry)])
                names.append(entry.display_name)
            else:
                rule_funcs, rule_names = get_reward_funcs([entry], reward_config)
                funcs.append(FunctionWorker(rule_funcs[0], instance_id=f'{name}{rule_index}'))
                names.append(rule_names[0])
                rule_index += 1
        return funcs, names

    orm_funcs, orm_names = _channel_funcs(orm_plan, 'orm')
    prm_funcs, prm_names = _channel_funcs(prm_plan, 'prm')
    if not orm_funcs and not prm_funcs:
        logger.info('run_infer: no reward funcs -- every candidate is emitted as a positive.')
    else:
        logger.info(f'run_infer: orm={orm_names} (x{infer_config.orm_channel_weight}) prm={prm_names}, '
                    f'normalize={infer_config.normalize_rewards}')
    return orm_funcs, prm_funcs, [*orm_names, *prm_names]


def _min_max(scores: List[float]) -> List[float]:
    """Min-max the group into [0, 1]; a degenerate group collapses to a constant, nan passes through.

    Normalise over the real scores only, so an unscored (nan) candidate neither poisons the
    min/max nor loses its "unscored" marker.
    """
    if not scores:
        return list(scores)
    valid = [value for value in scores if value == value]
    if not valid:
        return list(scores)
    low, high = min(valid), max(valid)
    if low == high:
        constant = min(1.0, low) if low > 0 else 0.0
        return [value if value != value else constant for value in scores]
    return [value if value != value else (value - low) / (high - low + 1e-5) for value in scores]


def _decoded(candidate: Dict[str, Any]) -> str:
    """The candidate's answer: its last assistant turn's text."""
    from twinkle.data_format import last_assistant_text

    return last_assistant_text(candidate)


def _last_assistant_reasoning(candidate: Dict[str, Any]) -> str:
    """The candidate's last assistant turn's reasoning (thinking) text, '' when absent.

    Non-empty reasoning with an empty answer marks a token budget spent inside an open think block.
    """
    for message in reversed(candidate.get('messages') or []):
        if isinstance(message, dict) and message.get('role') == 'assistant':
            reasoning = message.get('reasoning_content')
            return reasoning if isinstance(reasoning, str) else ''
    return ''


def _no_answer_message(owed: int, stats: Dict[str, Any], state: Dict[str, Any]) -> str:
    """The zero-result fatal's text, branched on what actually happened.

    The shared prefix must keep naming the owed count verbatim in every branch
    (tests/v5/infer/test_zero_result_criterion.py).
    """
    base = f'run_infer produced no result: none of the {owed} prompt(s) it owed an answer to was answered.'
    thinking_groups = state.get('thinking_only_groups', 0)
    empty_groups = state.get('empty_answer_groups', 0)
    if thinking_groups:
        return (f'{base} {thinking_groups} group(s) completed generation with no episode failure, but the '
                'whole response stayed inside an OPEN thinking block (non-empty reasoning_content, empty '
                'final answer). A thinking-first template emits reasoning before the answer: a small '
                'max_new_tokens budget is consumed entirely by the think block, so no answer text is ever '
                'reached. Raise max_new_tokens or disable thinking (--enable_thinking false) and re-run. '
                f'Stats: {stats}')
    if empty_groups:
        return (f'{base} {empty_groups} group(s) arrived with candidates whose final assistant answer '
                "decoded empty (no episode failed). Freshly generated rows can hit this when the template's "
                'thinking/answer split finds no answer text (e.g. the budget ended inside a think block); '
                'cached rows may simply carry empty answers. Check max_new_tokens, the template, and the '
                f'dataset / cache_files. Stats: {stats}')
    return (f"{base} (see the 'episode ... skipped' warnings above). Check the sampler / "
            f'infer_url and the dataset. Stats: {stats}')


def _candidate_messages(candidate: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The candidate's full conversation (the emit view); a copy so output rows own their messages."""
    return copy.deepcopy(candidate['messages'])


def _generated_token_count(candidate: Dict[str, Any]) -> int:
    """Tokens the policy generated this episode: the positions labelled for loss (``labels != -100``).

    ``response_token_ids`` is the RL-completion view (labels intersected with ``completion_mask``);
    the chat-gateway APISampler appends demonstration turns whose mask is zero, so that view is empty
    even though the model generated a full reply. Labels mark the generated assistant tokens in both
    that path and the vLLM completion path, where the count equals ``len(response_token_ids)``.
    """
    return sum(1 for label in (candidate.get('labels') or []) if label != -100)


def _emit_all(
    row: Dict[str, Any],
    trajectory: Dict[str, Any],
    ground_truth: Optional[str],
    candidates: List[Any],
    scores: Optional[List[float]],
    infer_config: 'InferConfig',
    *,
    multi_turn: bool = False,
    named_orm: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """'all' format: one row per prompt carrying every candidate (the plain-inference / eval shape).

    ``response`` is the first candidate and ``responses`` all of them, the shape the acc/rouge metric
    and downstream eval read. When a reward func scored the group, ``scores`` rides along per
    candidate.
    """
    out: Dict[str, Any] = {key: value for key, value in row.items() if key != 'messages'}
    out['response'] = _decoded(candidates[0])
    out['responses'] = [_decoded(candidate) for candidate in candidates]
    out['messages'] = _candidate_messages(candidates[0])
    if multi_turn:
        # Each multi-turn candidate is a distinct trajectory (its own tool calls); ``messages`` keeps
        # only the first, so store every candidate's full trajectory rather than losing all but one.
        out['all_messages'] = [_candidate_messages(candidate) for candidate in candidates]
        # Record the rollout's per-episode evidence in the same shape RL's CompletionLog writes, so a
        # frozen-policy eval reads truncation / census identically across the two entries.
        primary = candidates[0]
        out['prompt'] = trajectory.get('messages')
        rewards = dict(named_orm[0]) if named_orm else {}
        rewards.update({k: v for k, v in (primary.get('rewards') or {}).items() if k not in ('orm', 'baseline')})
        out['rewards'] = rewards
        out['episode_end'] = primary.get('episode_end')
        out['truncated'] = bool(primary.get('truncated'))
        out['stop_reason'] = primary.get('stop_reason')
        out['completion_length'] = _generated_token_count(primary)
    if candidates[0].get('rollout_logps'):
        # Present for a generated candidate (a cached one has none); logprobs for the response
        # this row keeps.
        out['logprobs'] = list(candidates[0]['rollout_logps'])
    if ground_truth is not None:
        out['labels'] = ground_truth
    if scores is not None:
        # A judge that returned nothing numeric scores nan; null it so the row stays
        # json-serialisable.
        out['scores'] = [None if score != score else score for score in scores]
    return [out]


def _emit_dpo(
    row: Dict[str, Any],
    trajectory: Dict[str, Any],
    ground_truth: Optional[str],
    candidates: List[Any],
    scores: Optional[List[float]],
    infer_config: 'InferConfig',
    *,
    multi_turn: bool = False,
    named_orm: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """'dpo' format: best-of-n chosen/rejected pairs for DPO training.

    Without any reward func (``scores is None``) every candidate is emitted as a positive with no
    rejected turn -- there is no ranking, so naming one candidate worse would be a fabrication.
    With scores, candidates at or below ``reward_threshold`` are dropped, an easy prompt (see
    ``easy_query_threshold``) is skipped whole, then the top ``n_best_to_keep`` become positives
    paired against the lowest scorer.
    """
    if scores is None:
        return [
            _dpo_row(row, trajectory, positive, None, ground_truth, multi_turn=multi_turn) for positive in candidates
        ]

    threshold = infer_config.reward_threshold
    # An unscored (nan) candidate can be neither positive nor rejected, and nan breaks JSON;
    # ``scorable`` is the nan-free pool the ranking works on.
    scorable = [i for i in range(len(candidates)) if scores[i] == scores[i]]
    if not scorable:
        return []
    keep = [i for i in scorable if threshold is None or scores[i] > threshold]
    if not keep:
        return []
    if _is_too_easy(len(keep), len(candidates), infer_config.easy_query_threshold):
        return []
    ranked = sorted(scorable, key=lambda i: scores[i], reverse=True)
    negative_index = ranked[-1]
    positives = [i for i in ranked[:infer_config.n_best_to_keep] if i in keep and i != negative_index]
    if not positives:
        return []
    negative = candidates[negative_index]
    logger.debug(f'scores={[round(s, 4) for s in scores]} positives={positives} negative={negative_index}')
    rows = []
    for i in positives:
        rows.append(
            _dpo_row(
                row,
                trajectory,
                candidates[i],
                negative,
                ground_truth,
                reward_score=scores[i],
                rejected_reward_score=scores[negative_index],
                multi_turn=multi_turn,
            ))
    return rows


def _dpo_row(
    row: Dict[str, Any],
    trajectory: Dict[str, Any],
    positive: Any,
    negative: Optional[Any],
    ground_truth: Optional[str],
    *,
    reward_score: Optional[float] = None,
    rejected_reward_score: Optional[float] = None,
    multi_turn: bool = False,
) -> Dict[str, Any]:
    """Build one DPO output row while preserving complete multi-turn chosen/rejected trajectories.

    The score fields are written when a reward ranked the pair.
    """
    generated_keys = {
        'messages',
        'rejected_messages',
        'rejected_response',
        'multi_turn',
        'truncated',
        'rollout_infos',
        'rejected_truncated',
        'rejected_rollout_infos',
        'id',
    }
    out: Dict[str, Any] = {key: value for key, value in row.items() if key not in generated_keys}
    out['messages'] = _candidate_messages(positive)
    if negative is not None:
        if multi_turn:
            out['rejected_messages'] = _candidate_messages(negative)
        else:
            out['rejected_response'] = _decoded(negative)
    if multi_turn:
        out['multi_turn'] = True
        out['truncated'] = bool(positive.get('truncated'))
        # The ledger column travels with the trajectory: generated_keys above strips a dataset column
        # of the same name, so what the row carries must come from the candidate that was kept.
        out['rollout_infos'] = dict(positive.get('rollout_infos') or {})
        if negative is not None:
            out['rejected_truncated'] = bool(negative.get('truncated'))
            out['rejected_rollout_infos'] = dict(negative.get('rollout_infos') or {})
    if ground_truth is not None:
        out['ground_truth'] = ground_truth
    # Group id: every row from one prompt shares it, so positives can be traced back to their group.
    out['id'] = _prompt_key(trajectory['messages'], row)
    if reward_score is not None:
        out['reward_score'] = reward_score
    if rejected_reward_score is not None:
        out['rejected_reward_score'] = rejected_reward_score
    return out


def _plan_rows(rows: List[Dict[str, Any]], infer_config: 'InferConfig') -> List[Dict[str, Any]]:
    """The rows this run will process: ``max_batches`` truncates, a batch below one is fatal.

    The trailing partial batch is kept -- rounding down would silently skip data.
    """
    if infer_config.batch_size < 1:
        raise ValueError(f'InferConfig.batch_size must be >= 1, got {infer_config.batch_size}.')
    if infer_config.max_batches:
        cut = infer_config.max_batches * infer_config.batch_size
        return rows[:cut] if isinstance(rows, list) else rows.select(range(min(cut, len(rows))))
    return rows


def _prompt_batch_size(batch_size: Optional[int]) -> int:
    """The prompt-source batch size, widened to the launch's dp width.

    The twinkle loader asserts ``batch_size >= dp_width`` with divisibility, while
    ``infer_config.batch_size`` can be smaller; round up to a multiple of the width.
    """
    from twinkle.utils import Platform

    size = max(1, int(batch_size or 1))
    world = max(1, int(Platform.get_world_size()))
    if world > 1:
        size = -(-size // world) * world
    return size


def compute_metric(results: List[Dict[str, Any]], metric: Literal['acc', 'rouge']) -> Dict[str, float]:
    """Score the first completion of each row against its reference answer.

    ``acc`` is exact string equality, NOT the token-level ``twinkle.metric.Accuracy``. Only the
    first completion is scored; rows without a reference are skipped, not counted as wrong.
    """
    from twinkle.metric import ExactMatch, RougeBleu

    pairs = [(r['response'], r['labels']) for r in results if r.get('labels') is not None and r.get('response')]
    if not pairs:
        logger.warning('metric requested but no row has both a response and a reference answer.')
        return {}
    predictions, references = zip(*pairs)
    scorer = ExactMatch() if metric == 'acc' else RougeBleu()
    scorer.accumulate(predictions=list(predictions), references=list(references))
    return scorer.calculate()


class _CandidateCache:
    """Candidates from earlier runs, keyed by prompt (``cache_files``).

    Keyed on the prompt's messages rather than row order; a prompt is served from cache only when
    it has at least the requested number of candidates. Media rows are keyed media-sensitively on
    both sides via content digests; text-only keys stay md5(messages), so old caches keep hitting.
    """

    def __init__(self, cache_files: List[str]):
        # Values pair each stored sample with ITS OWN row's multi_turn flag: a multi-turn-stored
        # trajectory can serve a single-turn run as a plain completion, never the other way round.
        self.by_prompt: Dict[str, List[Tuple[Any, bool]]] = {}
        for path in cache_files or []:
            if not os.path.exists(path):
                logger.warning(f'cache_files entry {path} does not exist; ignoring it.')
                continue
            self._load(path)
        if self.by_prompt:
            logger.info(f'run_infer: cache covers {len(self.by_prompt)} prompts from {len(cache_files)} file(s)')

    def _load(self, path: str) -> None:
        # Any run output is a store the storage layer reads back (jsonl, arrow directory, or another
        # registered format), so one run's output serves as another run's cache verbatim.
        from swift.dev.dataset.storage import STORAGE_MAPPING, detect_storage_format

        storage_format = detect_storage_format(path)
        if storage_format is None:
            logger.warning(f'cache_files entry {path} is not a store the storage layer reads (no known '
                           'format detected; name the output .jsonl/.json or point at a store '
                           'directory); ignoring it.')
            return
        try:
            rows = STORAGE_MAPPING[storage_format]().iter_rows(path)
        except Exception as e:
            # A cache is an optimisation, not a dependency: an unreadable entry is skipped with the
            # reason stated, and the run pays for the generation itself.
            logger.warning(f'cache_files entry {path} could not be read as {storage_format!r} ({e}); ignoring it.')
            return
        for entry in rows:
            messages = entry.get('messages')
            if not messages or messages[-1].get('role') != 'assistant':
                continue
            multi_turn = bool(entry.get('multi_turn'))
            if multi_turn:
                key = entry.get('id')
                if not key:
                    continue
            else:
                key = _prompt_key(messages[:-1], entry)
            self.by_prompt.setdefault(key, []).append(({
                'messages': copy.deepcopy(messages),
                'truncated': bool(entry.get('truncated'))
            }, multi_turn))

    def lookup(self, trajectory: Dict[str, Any], wanted: int, *, multi_turn: bool = False) -> Optional[List[Any]]:
        if not self.by_prompt:
            return None
        # The trajectory carries the row's media columns, so the lookup key is media-sensitive
        # exactly like the stored side; text-only keys reduce to md5(messages).
        cached = self.by_prompt.get(_prompt_key(trajectory['messages'], trajectory))
        if cached is None:
            return None
        if not multi_turn:
            # A multi-turn-stored entry serves as a plain completion, but the row must carry THIS
            # run's single-turn view: current prompt + completion, never the stored tool trajectory.
            prompt_messages = copy.deepcopy(trajectory['messages'])
            cached = [{
                'messages': prompt_messages + [{
                    'role': 'assistant',
                    'content': _decoded(sample)
                }]
            } for sample, _flag in cached]
        else:
            cached = [copy.deepcopy(sample) for sample, flag in cached if flag]
        return cached[:wanted] if len(cached) >= wanted else None


def _media_content_digest(value: Any) -> bytes:
    """A 16-byte content digest of one media value, stable across runs and reload formats.

    The CONTENT is the identity: the same image re-loaded in another form must digest identically;
    transient paths or object ids must not enter the digest. List order is kept (placeholder order).
    """
    if value is None:
        return hashlib.md5(b'none').digest()
    if isinstance(value, (bytes, bytearray, memoryview)):
        return hashlib.md5(bytes(value)).digest()
    if isinstance(value, dict):
        # An HF media reference: bytes win over the (possibly transient) path; a path is digested by
        # the file's content so the same media at another location keeps its identity.
        if value.get('bytes') is not None:
            return _media_content_digest(value['bytes'])
        if value.get('path') is not None:
            return _media_content_digest(value['path'])
        return hashlib.md5(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode('utf-8')).digest()
    if isinstance(value, str):
        try:
            st = os.stat(value)
            if stat.S_ISREG(st.st_mode):
                return _file_content_digest(value, st.st_mtime_ns, st.st_size)
        except OSError:
            pass
        return hashlib.md5(value.encode('utf-8')).digest()
    if isinstance(value, (list, tuple)):
        return hashlib.md5(b''.join(_media_content_digest(item) for item in value)).digest()
    if isinstance(value, np.ndarray):
        # Raw buffer plus dtype/shape: ``json.dumps(default=str)`` folds arrays past numpy's print
        # threshold to ``[0. 0. 0. ... 0.]``, so different audio/feature arrays digested alike.
        return hashlib.md5(f'{value.dtype.str}:{value.shape}'.encode('utf-8') + value.tobytes()).digest()
    tobytes = getattr(value, 'tobytes', None)
    if callable(tobytes) and hasattr(value, 'mode') and hasattr(value, 'size'):
        # A PIL image: raw pixels plus mode/size (two modes can share pixels yet render differently).
        return hashlib.md5(f'{value.mode}:{value.size}'.encode('utf-8') + tobytes()).digest()
    return hashlib.md5(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode('utf-8')).digest()


@functools.lru_cache(maxsize=4096)
def _file_content_digest(path: str, mtime_ns: int, size: int) -> bytes:
    """md5 of a file's content, memoised on ``(path, mtime_ns, size)``.

    ``_prompt_key`` digests the same media paths several times per row (group id, cache lookup); the
    stat triple is computed by the caller, so a rewritten file misses the cache.
    """
    with open(path, 'rb') as f:
        return hashlib.md5(f.read()).digest()


def _media_fingerprint(row: Optional[Dict[str, Any]]) -> str:
    """md5 over the row's media content, or ``''`` when the row carries no media.

    The empty string is load-bearing: it keeps a text-only row's key byte-identical to
    md5(messages). Columns are the canonical media inputs plus ``objects``, each tagged by name.
    """
    if not row:
        return ''
    parts = []
    for key in MEDIA_INPUT_KEYS + ('objects', ):
        value = row.get(key)
        if not value:
            continue
        parts.append(key.encode('utf-8') + b':' + _media_content_digest(value))
    if not parts:
        return ''
    return hashlib.md5(b'|'.join(parts)).hexdigest()


def _prompt_key(messages: List[Dict[str, Any]], row: Optional[Dict[str, Any]] = None) -> str:
    """The group key of a prompt: md5(messages), made media-sensitive when media is present.

    Messages alone do not identify a multimodal prompt; a content fingerprint of the row's media
    columns is folded into the key. Text-only rows keep md5(messages) exactly. ``row`` may be any
    mapping carrying the media columns.
    """
    key = hashlib.md5(json.dumps(messages, sort_keys=True, ensure_ascii=False, default=str).encode('utf-8')).hexdigest()
    fingerprint = _media_fingerprint(row)
    if fingerprint:
        key = hashlib.md5(f'{key}:{fingerprint}'.encode('utf-8')).hexdigest()
    return key


def _is_too_easy(n_passing: int, n_candidates: int, easy_query_threshold: Optional[float]) -> bool:
    """Whether a prompt is too easy to be worth keeping.

    A prompt almost every candidate already answers correctly carries no learning signal, and
    keeping it biases the dataset toward what the model can do. None disables the filter.
    """
    if easy_query_threshold is None:
        return False
    return n_passing / n_candidates >= easy_query_threshold


def _initialize_for_forward(distributed_config: 'DistributedConfig') -> None:
    """Initialize twinkle for a forward-pass run: the 'model' DeviceGroup under ray, local otherwise.

    Ray placement targets the DeviceGroup named 'model', so it must exist before either forward
    path builds; a local (torchrun) run has no group to declare.
    """
    import twinkle
    from twinkle import DeviceGroup, Platform

    extra_torch_kwargs = {'seed': 42, 'full_determinism': False, 'tf32': None}
    if distributed_config.mode != 'ray':
        twinkle.initialize(mode='local', extra_torch_kwargs=extra_torch_kwargs)
        return
    nproc = distributed_config.world_size
    twinkle.initialize(
        mode='ray',
        extra_torch_kwargs=extra_torch_kwargs,
        name=distributed_config.ray_exp_name,
        groups=[
            DeviceGroup(
                name='model', ranks=list(range(nproc)), device_type=Platform.get_platform().__name__, gpus_per_worker=1)
        ],
    )


def _forward_rows(
    dataset_config: 'DatasetConfig',
    max_rows: Optional[int],
    split_dataset_ratio: float,
    distributed_config: 'DistributedConfig',
) -> List[Dict[str, Any]]:
    """Initialize twinkle for a forward pass, then load the prompt rows it runs over.

    The rows load AFTER the init so a ray-placed model resolves its DeviceGroup.
    """
    from swift.dev.builder import load_prompt_only_rows

    _initialize_for_forward(distributed_config)
    rows = load_prompt_only_rows(dataset_config, max_rows, split_dataset_ratio)
    if not rows:
        raise ValueError('run_infer got an empty dataset. Set DatasetConfig.dataset or .val_dataset.')
    return rows


def _finalize_forward_results(
    rows: List[Dict[str, Any]],
    per_row: List[Any],
    task_type: Optional[str],
    backend: str,
    output_path: Optional[str],
    metric: Optional[str],
) -> List[Dict[str, Any]]:
    """Assemble, write and score the one-value-per-row output of a forward-pass path.

    The label comes from the row's own ``label`` column rather than a trailing assistant turn --
    there is no completion to strip.
    """
    from swift.dev.dataset.storage import STORAGE_MAPPING

    logger.info(f'run_infer: {len(rows)} rows, task_type={task_type}, backend={backend}')
    results = []
    for row, output in zip(rows, per_row):
        passthrough = {key: value for key, value in row.items() if key != 'messages'}
        results.append({
            'response': output,
            'responses': [output],
            'labels': row.get('label'),
            'messages': list(row['messages']),
            **passthrough,
        })
    if output_path:
        STORAGE_MAPPING['jsonl']().write(results, output_path)
        logger.info(f'run_infer: wrote {len(results)} rows to {output_path}')
    if metric:
        logger.info(f'run_infer metric: {compute_metric(results, metric)}')
    return results


def _sigmoid(score: float) -> float:
    """Numerically stable sigmoid, mapping a reranker's raw score into a [0, 1] relevance."""
    if score >= 0:
        return 1.0 / (1.0 + math.exp(-score))
    exp = math.exp(score)
    return exp / (1.0 + exp)


@contextlib.contextmanager
def _forward_sampler(
    model_config: 'ModelConfig',
    template_config: 'TemplateConfig',
    distributed_config: Optional['DistributedConfig'],
    adapters: Optional[List[str]],
    quantize_config: Optional['QuantizeConfig'],
    backend: str,
    engine_args: Optional[Dict[str, Any]],
    shutdown: bool,
    task_type: Optional[str] = None,
):
    """Build a vLLM/SGLang sampler for a forward-pass path, and shut it down afterwards.

    Yields ``(sampler, processor, adapter_path)``; shared by the pooling (``encode``) and
    generative-reranker (``sample``) sampler paths.
    """
    from swift.dev.builder import build_parallel_mesh, build_sampler, build_template, load_model_processor

    _, processor = load_model_processor(model_config)
    template = build_template(template_config, processor, task_type=task_type)
    # The request chunk width of the forward paths, not an engine argument.
    engine_args = {key: value for key, value in (engine_args or {}).items() if key != 'max_batch_size'}
    sampler = build_sampler(
        model_config,
        backend=backend,
        engine_args=engine_args,
        # Same ray contract as the main infer sampler: keep the real dp=1 mesh under ray
        # (the group width is the trainer card count, see _initialize_for_forward).
        device_mesh=build_parallel_mesh(
            distributed_config,
            none_if_single_rank=(distributed_config is None or distributed_config.mode != 'ray'),
        ),
        template=template,
        adapters=adapters,
        quantize_config=quantize_config,
    )
    try:
        yield sampler, processor, (adapters[0] if adapters else None)
    finally:
        if shutdown:
            sampler.shutdown()


def _rows_slice(rows, start: int, width: int) -> List[Dict[str, Any]]:
    """``rows[start:start + width]`` as a list of rows.

    ``rows`` is a map-style Dataset: slicing it returns a column-major dict, so rows are taken by index.
    """
    return [rows[i] for i in range(start, min(start + width, len(rows)))]


#: Row keys with trajectory/engine semantics: never re-forwarded onto a decision trajectory. They
#: are either consumed by ``to_trajectory`` or would hijack the engine's request handling.
_DECISION_ROW_SKIP_KEYS = frozenset({
    'messages',
    'input_ids',
    'response_token_ids',
    'prompt_token_ids',
    'label',
    'loss',
    'loss_scale',
    'request_id',
    'request_ids',
})


def _decision_via_sampler(
    model_config: 'ModelConfig',
    template_config: 'TemplateConfig',
    distributed_config: Optional['DistributedConfig'],
    rows: Any,
    decision_family: str,
    engine_args: Optional[Dict[str, Any]],
    shutdown: bool,
    backend: str,
    adapters: Optional[List[str]] = None,
) -> List[Any]:
    """Score the decision rows on the sampler's native decision pooler, one prediction list per row.

    Rows go in chunks of ``max_batch_size``; the engine scores the checkpoint weights it loaded,
    so an adapter is refused rather than silently ignored.
    """
    from twinkle.data_format import PoolingParams

    from swift.dev.builder import to_trajectory
    from swift.dev.recipe.infer.decision_serving import (row_predictions, validate_sglang_decision_checkpoint,
                                                         validate_vllm_decision_checkpoint)

    if adapters:
        raise ValueError(f'sampler={backend} with a decision checkpoint takes no adapter, got {adapters!r}: the '
                         'engine scores the checkpoint weights it loaded and serves no per-request LoRA on this '
                         'route. Merge the adapter first, or use the transformers forward.')
    validate = validate_vllm_decision_checkpoint if backend == 'vllm' else validate_sglang_decision_checkpoint
    validate(model_config.model, decision_family)
    engine_args = dict(engine_args or {})
    engine_args.setdefault('tensor_parallel_size', 1)
    width = engine_args.get('max_batch_size') or len(rows) or 1
    params = PoolingParams(task='decision', decision_family=decision_family)
    per_row: List[Any] = []
    with _forward_sampler(
            model_config,
            template_config,
            distributed_config,
            None,
            None,
            backend,
            engine_args,
            shutdown,
            task_type='decision') as (sampler, _processor, _adapter):
        for start in range(0, len(rows), width):
            trajectories = []
            for row in _rows_slice(rows, start, width):
                trajectory = to_trajectory(row, list(row['messages']), template_config)
                # Decision templates read their raw record columns (d3's questions/kinds/options,
                # clef's question_ids/kinds/questions/criteria/state) off the inputs' extra_kwargs,
                # which collect every non-standard key of the trajectory dict: forward the rest.
                for key, value in row.items():
                    if key not in _DECISION_ROW_SKIP_KEYS:
                        trajectory.setdefault(key, value)
                trajectories.append(trajectory)
            for response in sampler.encode(trajectories, params):
                n_options = response.meta['n_options']
                # d3's classify head returns the raw logits of every answer code, of which the
                # record's own codes are a prefix; clef scores exactly the options already.
                logits = response.data
                if backend == 'vllm' and len(logits) > sum(n_options):
                    logits = logits[:sum(n_options)]
                # One list of per-question predictions per row, matching decode_decision's
                # transformers-side output shape.
                per_row.append(row_predictions(logits, n_options))
    return per_row


def _pooling_via_sampler(
    model_config: 'ModelConfig',
    template_config: 'TemplateConfig',
    distributed_config: Optional['DistributedConfig'],
    rows: Any,
    adapters: Optional[List[str]],
    quantize_config: Optional['QuantizeConfig'],
    backend: str,
    engine_args: Optional[Dict[str, Any]],
    shutdown: bool,
    reranker_use_activation: bool = True,
) -> List[Any]:
    """Run the pooling forward on a vLLM/SGLang sampler's ``encode``, one plain value per row.

    Requests go in chunks of ``max_batch_size`` (the request width, not an engine argument), so a
    large dataset never holds every trajectory at once; twinkle splits each request over the
    sampler's data-parallel replicas.
    """
    from swift.dev.builder import pooled_data, to_pooling_params, to_trajectory

    width = (engine_args or {}).get('max_batch_size') or len(rows) or 1
    with _forward_sampler(model_config, template_config, distributed_config, adapters, quantize_config, backend,
                          engine_args, shutdown) as (sampler, _processor, adapter_path):
        # A cross-encoder's raw score is a logit; ``use_activation`` sigmoids it into [0, 1]
        # relevance, riding in as a PoolingParams override.
        overrides = {'use_activation': reranker_use_activation} if model_config.task_type == 'reranker' else {}
        pooling_params = to_pooling_params(model_config.task_type, **overrides)
        kwargs: Dict[str, Any] = {}
        if adapter_path is not None:
            kwargs['adapter_path'] = adapter_path
        per_row: List[Any] = []
        for start in range(0, len(rows), width):
            trajectories = [
                to_trajectory(row, list(row['messages']), template_config) for row in _rows_slice(rows, start, width)
            ]
            per_row.extend(pooled_data(sampler.encode(trajectories, pooling_params, **kwargs)))
        return per_row


def _forward_via_transformers(
    model_config: 'ModelConfig',
    template_config: 'TemplateConfig',
    distributed_config: Optional['DistributedConfig'],
    rows: Any,
    adapters: Optional[List[str]],
    quantize_config: Optional['QuantizeConfig'],
    max_batch_size: Optional[int] = None,
    reranker_use_activation: bool = True,
) -> List[Any]:
    """Run one HF ``forward_only`` pass (transformers backend), one plain value per row.

    Serves the pooling tasks and the ``generative_reranker`` yes/no logit-difference path.
    Requests are chunked by ``max_batch_size``; twinkle slices each request over the model's
    data-parallel ranks itself.
    """
    from swift.dev.builder import build_model, build_template, load_model_processor, to_trajectory

    task_type = model_config.task_type
    _, processor = load_model_processor(model_config)
    template = build_template(template_config, processor)
    # build_template leaves 'train' mode, whose pair encoders read contrastive-only columns; the
    # inference mode below takes the anchor-only branch a forward pass wants.
    template.set_mode('transformers')
    model = build_model(model_config, distributed_config, quantize_config=quantize_config)
    if adapters:
        # A trained adapter is loaded from its checkpoint directory rather than built fresh; one that
        # carries its readout head beside it is restored through the attached-head channel.
        from swift.dev.builder.adapter import add_trained_adapter

        for index, adapter in enumerate(adapters):
            add_trained_adapter(
                model,
                adapter,
                f'adapter_{index}' if index else 'default',
                task_type=task_type,
                model_config=model_config)

    # forward_only resolves a generative_reranker's yes/no token ids off the model's template, so
    # it must be attached even with inputs pre-encoded.
    model.set_template(template)

    batch_size = max_batch_size or len(rows) or 1
    per_row: List[Any] = []
    for start in range(0, len(rows), batch_size):
        batch = _rows_slice(rows, start, batch_size)
        chunk = [to_trajectory(row, list(row['messages']), template_config) for row in batch]
        encoded = [template.encode(trajectory) for trajectory in chunk]
        outputs = model.forward_only(inputs=encoded, task=task_type, return_logits=True)
        per_row.extend(_per_row_outputs(outputs, len(chunk)))
    if reranker_use_activation and task_type in ('reranker', 'generative_reranker'):
        # Sigmoid the raw relevance logit into [0, 1], matching the vLLM/SGLang paths;
        # seq_cls / embedding are left untouched.
        per_row = [[_sigmoid(value) for value in row] if isinstance(row, (list, tuple)) else _sigmoid(row)
                   for row in per_row]
    return per_row


def _decision_via_transformers(
    model_config: 'ModelConfig',
    template_config: 'TemplateConfig',
    distributed_config: Optional['DistributedConfig'],
    rows: List[Dict[str, Any]],
    adapters: Optional[List[str]],
    quantize_config: Optional['QuantizeConfig'],
    max_batch_size: Optional[int] = None,
) -> List[Any]:
    """Run the decision (System-1 scoring) forward, one per-record prediction list per row.

    Differs from :func:`_forward_via_transformers`: rows encode from their RAW columns (decision
    templates read ``kinds``/``questions``/``options``/``target_probs``, which ``to_trajectory``
    drops); the DEV InputProcessor is installed so the template's media hooks run; outputs decode
    through ``template.decode_decision`` into per-record ``{'index', 'probs'}``.
    """
    from swift.dev.builder import build_model, build_template, load_model_processor
    from swift.dev.processor import InputProcessor, fp8_seq_align_option, processor_kwargs

    # 'decision' is a first-class forward task in twinkle's task registry
    # (twinkle.processor.tasks); no runtime patching is needed.

    _, processor = load_model_processor(model_config)
    template = build_template(template_config, processor, task_type='decision')
    template.set_mode('transformers')
    model = build_model(model_config, distributed_config, quantize_config=quantize_config)
    if adapters:
        # A trained adapter is loaded from its checkpoint directory rather than built fresh; one that
        # carries its readout head beside it is restored through the attached-head channel.
        from swift.dev.builder.adapter import add_trained_adapter

        for index, adapter in enumerate(adapters):
            add_trained_adapter(
                model,
                adapter,
                f'adapter_{index}' if index else 'default',
                task_type='decision',
                model_config=model_config)
    model.set_processor(
        InputProcessor,
        seq_align_to=fp8_seq_align_option(model_config, distributed_config),
        **processor_kwargs(template))
    model.set_template(template)

    batch_size = max_batch_size or len(rows) or 1
    per_row: List[Any] = []
    for start in range(0, len(rows), batch_size):
        batch = _rows_slice(rows, start, batch_size)
        encoded = [template.encode(row) for row in batch]
        # compute_loss=False: megatron's default CrossEntropyLoss would crash on the per-question
        # readout (labels=None); the head readout still produces the logits.
        outputs = collect(model.forward_only(inputs=encoded, task='decision', return_logits=True, compute_loss=False))
        preds, _logprobs = template.decode_decision(outputs, top_logprobs=1)
        per_row.extend(preds)
    return per_row


def _per_row_outputs(outputs: Any, num_rows: int) -> List[Any]:
    """Unpack ``forward_only``'s output into one plain-Python value per row.

    seq_cls gives logits per row, embedding a vector; returned as lists for jsonl serialisability.
    A lazy remote return is collected here.
    """
    outputs = collect(outputs)
    tensor = outputs
    if isinstance(outputs, dict):
        # The embedding head returns pooled vectors under 'embeddings' (plural), the other heads
        # under 'logits' / 'embedding' / 'last_hidden_state'.
        for key in ('logits', 'embeddings', 'embedding', 'last_hidden_state'):
            if key in outputs:
                tensor = outputs[key]
                break
    if hasattr(tensor, 'tolist'):
        listed = tensor.tolist()
        if isinstance(listed, list) and len(listed) == num_rows:
            return listed
        return [listed]
    return list(tensor) if isinstance(tensor, (list, tuple)) else [tensor] * num_rows


def _generative_reranker_via_sampler(
    model_config: 'ModelConfig',
    template_config: 'TemplateConfig',
    generation_config: Optional['GenerationConfig'],
    distributed_config: Optional['DistributedConfig'],
    rows: Any,
    adapters: Optional[List[str]],
    quantize_config: Optional['QuantizeConfig'],
    backend: str,
    engine_args: Optional[Dict[str, Any]],
    shutdown: bool,
    reranker_use_activation: bool = True,
) -> List[float]:
    """Score a generative reranker on a vLLM/SGLang generation engine, one score per row.

    Requests go in chunks of ``max_batch_size`` (the request width, not an engine argument), so a
    large dataset never holds every trajectory at once.
    """
    from swift.dev.builder import to_sampling_params, to_trajectory

    width = (engine_args or {}).get('max_batch_size') or len(rows) or 1
    # Built as a generation engine: build_sampler treats generative_reranker as a generative
    # task_type, so no pooling runner is injected.
    with _forward_sampler(model_config, template_config, distributed_config, adapters, quantize_config, backend,
                          engine_args, shutdown) as (sampler, processor, adapter_path):
        tokenizer = _tokenizer_of(processor)
        positive_id, negative_id = _generative_reranker_token_ids(tokenizer)
        # temperature=1.0 keeps logprob(yes)-logprob(no) equal to the raw logit difference;
        # max_tokens=1 (not 0) because twinkle's logprobs-only max_tokens==0 path drops the logprobs.
        params = to_sampling_params(
            generation_config, max_tokens=1, temperature=1.0, logprobs=_GENERATIVE_RERANKER_TOP_LOGPROBS)
        kwargs: Dict[str, Any] = {}
        if adapter_path is not None:
            kwargs['adapter_path'] = adapter_path
        responses = [
            response for start in range(0, len(rows), width) for response in sampler.sample(
                [to_trajectory(row, list(row['messages']), template_config) for row in _rows_slice(rows, start, width)],
                params,
                **kwargs,
            )
        ]
        return [
            _score_from_logprobs(response, positive_id, negative_id, reranker_use_activation) for response in responses
        ]


def _score_from_logprobs(response: Any, positive_id: int, negative_id: int, use_activation: bool = True) -> float:
    """``logprob(yes) - logprob(no)`` at the first generated position of one SampleResponse.

    ``use_activation`` sigmoids the log-ratio into a [0, 1] relevance, the counterpart of the
    pooling path's ``PoolingParams.use_activation``.
    """
    sequence = response.sequences[0]
    if not sequence.logprobs:
        raise RuntimeError('generative reranker scoring requested logprobs but the sampler returned none; '
                           'the backend may not honour logprobs on this path.')
    topk = dict(sequence.logprobs[0])
    if positive_id not in topk or negative_id not in topk:
        raise RuntimeError(
            f'generative reranker: the positive/negative tokens ({positive_id}/{negative_id}) are not both '
            f'in the top-{len(topk)} logprobs of the first generated token. Raise '
            '_GENERATIVE_RERANKER_TOP_LOGPROBS (or check GENERATIVE_RERANKER_POSITIVE_TOKEN/'
            'GENERATIVE_RERANKER_NEGATIVE_TOKEN) so both are returned.')
    score = topk[positive_id] - topk[negative_id]
    return _sigmoid(score) if use_activation else score


def _generative_reranker_token_ids(tokenizer: Any) -> Tuple[int, int]:
    """The (positive, negative) token ids, from the same env vars the HF scoring path reads."""
    positive_token = os.environ.get('GENERATIVE_RERANKER_POSITIVE_TOKEN', 'yes')
    negative_token = os.environ.get('GENERATIVE_RERANKER_NEGATIVE_TOKEN', 'no')
    return tokenizer.convert_tokens_to_ids(positive_token), tokenizer.convert_tokens_to_ids(negative_token)


def _tokenizer_of(processor: Any) -> Any:
    """A tokenizer from whatever ``load_model_processor`` returned (a tokenizer, or a processor
    wrapping one)."""
    from swift.dev.template.processor import unwrap_tokenizer

    return unwrap_tokenizer(processor)
