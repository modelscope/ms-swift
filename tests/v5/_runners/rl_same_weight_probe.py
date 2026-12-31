# Copyright (c) ModelScope Contributors. All rights reserved.
"""Standalone same-weight trainer/rollout consistency probe for v5 RL.

Builds the trainer model (TransformersModel via ``build_model``) and an independent vLLM sampler on
the same checkpoint, then compares per-token logprobs on the same token sequence:
  P1 prefill: prompt+response scored by engine ``prompt_logprobs`` vs trainer ``forward_only`` logps.
  P2 greedy decode: the engine decodes at temperature 0; the trainer scores the tokens it emitted.
``refit`` / ``lora_only`` modes also install a LoRA adapter with a non-zero B, run presync and
post-sync stages through ``CheckpointEngineManager.sync_weights`` (merged vs adapter-only), so a
weight-sync bug surfaces as a residual drift after a sync that claims success.

Writes one JSON artifact (``--out``); ``tests/v5/feature/rl/test_train_infer_consistency.py`` reads
the stage summaries and gates on them. Each invocation owns its own process and GPU.
"""
import argparse
import copy
import json
import numpy as np
import os
import time
import torch
from pathlib import Path

os.environ.setdefault('SWIFT_AUDIO_LOAD_BACKEND', 'soundfile_pyav')

TEXT_PROMPTS = [
    ('What is 2 + 2? Answer briefly.', False),
    ('请用一句话解释什么是训推一致性。', False),
    ('Write a short Python function that adds two numbers, then explain it.', False),
    ('Name three primary colors and put a comma between them.', False),
]

PROMPTS = {
    'text_dense':
    TEXT_PROMPTS,
    'text_moe':
    TEXT_PROMPTS,
    'vl': [
        ('<image>Describe this image.', True),
        ('What is 2 + 2? Answer briefly.', False),
        ('<image>What do you see in this picture? Answer with one word.', True),
        ('请用一句话解释什么是训推一致性。', False),
        ('<image>请描述这张图片的颜色和形状。', True),
        ('<image>Count the main objects in the picture.', True),
    ],
    'omni': [
        ('<audio>Describe this audio.', True),
        ('What is 2 + 2? Answer briefly.', False),
        ('<audio>Is this sound high or low pitched?', True),
        ('请用一句话解释什么是训推一致性。', False),
        ('<audio>请描述这段音频。', True),
        ('<audio>How long does this audio last?', True),
    ],
}

RESPONSE_POOL = [
    'The answer is 4.',
    '这是一个简短的答案。',
    'def add(a, b): return a + b',
    'Red, green, and blue.',
    'Consistency means both sides agree.',
]


def _build_media(media_dir: Path):
    """One image pair and one audio pair; each alt has the base's shape/duration so prompt token ids
    stay identical when only the payload changes."""
    import soundfile as sf
    from PIL import Image

    media_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for seed in (0, 1):
        path = media_dir / f'img_56_r{seed}.png'
        if not path.exists():
            arr = (np.random.RandomState(seed + 56).rand(56, 56, 3) * 255).astype('uint8')
            Image.fromarray(arr).save(path)
        paths.append(str(path))
    image_pairs = [{'base': paths[0], 'alt': paths[1]}]
    audio_pairs = []
    wavs = {}
    for freq in (440.0, 880.0):
        path = media_dir / f'aud_d1.0_f{int(freq)}.wav'
        if not path.exists():
            sr = 16000
            t = np.arange(sr) / sr
            sf.write(str(path), (0.1 * np.sin(2 * np.pi * freq * t)).astype(np.float32), sr)
        wavs[freq] = str(path)
    audio_pairs.append({'base': wavs[440.0], 'alt': wavs[880.0]})
    return image_pairs, audio_pairs


def _pick_specs(family, image_pairs, audio_pairs, max_new_tokens, limit):
    """One spec per prompt (media variant 0) so a truncated list still mixes media and text prompts."""
    specs = []
    for idx, (prompt, has_media) in enumerate(PROMPTS[family][:limit]):
        spec = {
            'prompt_idx': idx,
            'prompt': prompt,
            'has_media': has_media,
            'media': None,
            'media_variant': 0,
            'max_new_tokens': max_new_tokens,
        }
        if has_media:
            spec['media'] = image_pairs[0] if family == 'vl' else audio_pairs[0]
        specs.append(spec)
    return specs


def _build_sample(family, spec, media_path):
    sample = {'messages': [{'role': 'user', 'content': spec['prompt']}]}
    if family == 'vl' and spec['has_media']:
        sample['images'] = [media_path]
    if family == 'omni' and spec['has_media']:
        sample['audios'] = [media_path]
    return sample


def _encode_infer(template, sample):
    from swift.dev.template import INFER
    return template.encode(copy.deepcopy(sample), intent=INFER, engine='vllm')


def _make_p1_feats(template, prompt_feat, response_tokens):
    full = template.append_completion(copy.deepcopy(prompt_feat), list(response_tokens))
    full_ids = list(full['input_ids'])
    trainer = copy.deepcopy(full)
    trainer['labels'] = list(full_ids[1:]) + [-100]
    trainer['completion_mask'] = [1] * len(full_ids)
    trainer.pop('loss_scale', None)
    return full, trainer, full_ids


def _trainer_logps(model, features):
    from twinkle.utils import collect
    out = model.forward_only(inputs=features, output_fields=('logps', ), temperature=1.0)
    logps = collect(out['logps'])
    logps = torch.as_tensor(logps).detach().float().cpu()
    if logps.dim() == 2 and logps.shape[0] == 1:
        logps = logps[0]
    return logps


def _placeholder_ids(template):
    ids = set()
    for kind in ('image', 'video', 'audio'):
        for owner in (template, getattr(template, 'processor', None)):
            val = getattr(owner, f'{kind}_token_id', None) if owner is not None else None
            if isinstance(val, int):
                ids.add(val)
    for name in ('<|image_pad|>', '<|video_pad|>', '<|audio_pad|>', '<|IMAGE|>', '<|AUDIO|>', '<|image|>', '<|video|>',
                 '<|audio|>', '<image_pad>', '<audio_pad>'):
        try:
            tid = template.tokenizer.convert_tokens_to_ids(name)
        except Exception:
            tid = None
        if isinstance(tid, int) and tid >= 0:
            ids.add(tid)
    return ids


def _metrics(pairs):
    if not pairs:
        return {'count': 0}
    train = np.asarray([p[1] for p in pairs], dtype=np.float64)
    eng = np.asarray([p[2] for p in pairs], dtype=np.float64)
    adiff = np.abs(train - eng)
    return {
        'count': len(pairs),
        'mean_abs': float(adiff.mean()),
        'p95_abs': float(np.percentile(adiff, 95)),
        'max_abs': float(adiff.max()),
        'mismatch_gt_0.1': float((adiff > 0.1).mean()),
        'token_mult_prob_error': float(np.exp(adiff).mean()),
    }


def _evaluate_p1(ids, trainer_arr, engine_logprobs, placeholder_ids):
    last_media = max((i for i, tok in enumerate(ids) if tok in placeholder_ids), default=-1)
    groups = {'all': [], 'media_pad': [], 'text': []}
    for pos in range(1, len(ids)):
        groups['all'].append(pos)
        if ids[pos] in placeholder_ids:
            groups['media_pad'].append(pos)
        elif pos > last_media:
            groups['text'].append(pos)
    out = {}
    for name, positions in groups.items():
        pairs = []
        for pos in positions:
            if engine_logprobs[pos] is not None:
                pairs.append((pos, float(trainer_arr[pos - 1]), float(engine_logprobs[pos])))
        out[name] = _metrics(pairs)
        out[name]['expected_count'] = len(positions)
    bad = []
    for pos in groups['all']:
        if engine_logprobs[pos] is None:
            continue
        t, e = float(trainer_arr[pos - 1]), float(engine_logprobs[pos])
        if abs(t - e) > 0.1:
            bad.append({'pos': pos, 'token_id': int(ids[pos]), 'train': t, 'engine': e, 'diff': t - e})
    out['worst_samples'] = sorted(bad, key=lambda x: -abs(x['diff']))[:3]
    return out


def _engine_ids_match(template, engine_ids, expected_ids, sampler, placeholder_ids):
    """Compare engine-reported prompt ids with the template ids.

    SGLang's ``input_token_logprobs`` mask media embedding positions with token id ``0``; accept
    that only where the template id is a media placeholder, while keeping text ids exact.
    """
    engine_ids = list(engine_ids or [])
    expected_ids = list(expected_ids or [])
    if engine_ids == expected_ids:
        return True
    if len(engine_ids) != len(expected_ids) or getattr(sampler, 'template_backend', None) != 'sglang':
        return False
    placeholders = set(placeholder_ids) if placeholder_ids is not None else _placeholder_ids(template)
    return all(a == b or (b in placeholders and a == 0) for a, b in zip(engine_ids, expected_ids))


def _p2_stage(template, model, sampler, prompt_feat, prompt_ids, max_new_tokens, placeholder_ids=None):
    from twinkle.data_format.sampling import SamplingParams

    max_tokens = min(max_new_tokens, max(1, 512 - len(prompt_ids) - 8))
    p2_params = dict(max_tokens=max_tokens, temperature=0.0, top_p=1.0, logprobs=1, num_samples=1)
    if getattr(sampler, 'template_backend', None) == 'sglang':
        # SGLang only reports the media-expanded prompt ids through input_token_logprobs.
        p2_params['prompt_logprobs'] = 0
    resp = sampler.sample([copy.deepcopy(prompt_feat)], SamplingParams(**p2_params))[0]
    seq = resp.sequences[0]
    gen_tokens = [int(t) for t in seq.tokens]
    eng_lp = [float(entry[0][1]) if entry else None for entry in (seq.logprobs or [])]
    p2 = {
        'prompt_ids_match': _engine_ids_match(template, resp.prompt_token_ids, prompt_ids, sampler, placeholder_ids),
        'gen_len': len(gen_tokens),
        'gen_text': template.tokenizer.decode(gen_tokens, skip_special_tokens=True)[:120],
        'ids_match': False,
    }
    if not p2['prompt_ids_match']:
        return p2
    if not gen_tokens:
        # A greedy EOS at step 0 leaves no decode tokens to compare; the prompt ids matched.
        p2['ids_match'] = True
        return p2
    full = template.append_completion(copy.deepcopy(prompt_feat), gen_tokens)
    p2_ids = list(full['input_ids'])
    p2['ids_match'] = p2_ids == prompt_ids + gen_tokens
    if not p2['ids_match']:
        return p2
    trainer_arr = _trainer_logps(model, [copy.deepcopy(full)])
    prompt_len = len(prompt_ids)
    pairs = []
    for j in range(len(gen_tokens)):
        if j < len(eng_lp) and eng_lp[j] is not None:
            pos = prompt_len - 1 + j
            pairs.append((pos, float(trainer_arr[pos]), eng_lp[j]))
    p2['metrics'] = _metrics(pairs)
    return p2


def _run_media_stage(family, template, model, sampler, rec, spec, media_alt, prompt_ids, full_ids, trainer_arr, eng_lp,
                     response_tokens, placeholder_ids):
    from twinkle.data_format.sampling import SamplingParams

    if not (spec['has_media'] and media_alt is not None):
        return
    prompt_alt = _encode_infer(template, _build_sample(family, spec, media_alt))
    if [int(x) for x in prompt_alt['input_ids']] != prompt_ids:
        rec['ok'] = False
        rec['errors'].append('alt media changed prompt ids')
        return
    alt_feat, alt_trainer, alt_ids = _make_p1_feats(template, prompt_alt, response_tokens)
    resp_alt = sampler.sample([alt_feat],
                              SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0, num_samples=1))[0]
    if not _engine_ids_match(template, resp_alt.prompt_token_ids, alt_ids, sampler, placeholder_ids):
        rec['ok'] = False
        rec['errors'].append('alt media engine ids mismatch')
        return
    alt_arr = _trainer_logps(model, [copy.deepcopy(alt_trainer)])
    last_media = max((i for i, tok in enumerate(full_ids) if tok in placeholder_ids), default=-1)
    # Positions before/at the media placeholders are prompt-only; the media effect shows on text
    # tokens after the last media item and in the response.
    positions = [
        p for p in range(last_media + 1, len(full_ids))
        if eng_lp[p] is not None and resp_alt.prompt_logprobs[p] is not None
    ]
    t_delta = np.asarray([float(trainer_arr[p - 1] - alt_arr[p - 1]) for p in positions])
    e_delta = np.asarray([float(eng_lp[p] - resp_alt.prompt_logprobs[p]) for p in positions])
    t_mean = float(np.abs(t_delta).mean()) if len(t_delta) else 0.0
    e_mean = float(np.abs(e_delta).mean()) if len(e_delta) else 0.0
    rec['media_sensitivity'] = {
        'count': len(positions),
        'trainer_mean_abs_delta': t_mean,
        'engine_mean_abs_delta': e_mean,
        'changed': bool(t_mean > 1e-3 and e_mean > 1e-3),
    }
    if not rec['media_sensitivity']['changed']:
        rec['drift'] = True


def _run_case(family, template, model, sampler, placeholder_ids, spec, response_tokens):
    from twinkle.data_format.sampling import SamplingParams

    t0 = time.time()
    media_path = spec['media']['base'] if spec['has_media'] else None
    media_alt = spec['media']['alt'] if spec['has_media'] else None
    prompt_feat = _encode_infer(template, _build_sample(family, spec, media_path))
    prompt_ids = [int(x) for x in prompt_feat['input_ids']]
    rec = {
        'family': family,
        'prompt_idx': spec['prompt_idx'],
        'has_media': spec['has_media'],
        'prompt_len': len(prompt_ids),
        'ok': True,
        'ids_match': True,
        'drift': False,
        'errors': [],
    }

    engine_feat, trainer_feat, full_ids = _make_p1_feats(template, prompt_feat, response_tokens)
    resp_p1 = sampler.sample([engine_feat],
                             SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0, num_samples=1))[0]
    engine_ids = list(resp_p1.prompt_token_ids or [])
    if not _engine_ids_match(template, engine_ids, full_ids, sampler, placeholder_ids):
        first_diff = next((i for i, (a, b) in enumerate(zip(engine_ids, full_ids)) if a != b), None)
        rec['ok'] = rec['ids_match'] = False
        rec['errors'].append(f'p1 ids mismatch len {len(engine_ids)} vs {len(full_ids)} first_diff={first_diff}')
        rec['elapsed_s'] = round(time.time() - t0, 3)
        return rec
    trainer_arr = _trainer_logps(model, [copy.deepcopy(trainer_feat)])
    eng_lp = resp_p1.prompt_logprobs
    if len(trainer_arr) != len(full_ids) or eng_lp is None or len(eng_lp) != len(full_ids):
        rec['ok'] = False
        eng_len = None if eng_lp is None else len(eng_lp)
        rec['errors'].append(f'p1 logps len trainer={len(trainer_arr)} engine={eng_len}')
        rec['elapsed_s'] = round(time.time() - t0, 3)
        return rec
    rec['p1'] = _evaluate_p1(full_ids, trainer_arr, eng_lp, placeholder_ids)
    if rec['p1']['all'].get('mismatch_gt_0.1', 0.0) > 0.0:
        rec['drift'] = True
    _run_media_stage(family, template, model, sampler, rec, spec, media_alt, prompt_ids, full_ids, trainer_arr, eng_lp,
                     response_tokens, placeholder_ids)

    p2 = _p2_stage(template, model, sampler, prompt_feat, prompt_ids, spec['max_new_tokens'], placeholder_ids)
    rec['p2'] = p2
    if not (p2['prompt_ids_match'] and p2['ids_match']):
        rec['ok'] = rec['ids_match'] = False
        rec['errors'].append('p2 ids mismatch')
    if p2.get('metrics', {}).get('mismatch_gt_0.1', 0.0) > 0.0:
        rec['drift'] = True
    rec['elapsed_s'] = round(time.time() - t0, 3)
    return rec


def _response_tokens(template, idx):
    text = RESPONSE_POOL[idx % len(RESPONSE_POOL)]
    toks = template.tokenizer(text, add_special_tokens=False)['input_ids'][:16]
    return toks or [template.tokenizer.eos_token_id or 0]


def _run_stage(tag, family, template, model, sampler, placeholder_ids, specs):
    recs = []
    for idx, spec in enumerate(specs):
        rec = _run_case(family, template, model, sampler, placeholder_ids, spec, _response_tokens(template, idx))
        rec['stage'] = tag
        recs.append(rec)
        p1 = rec.get('p1', {}).get('all', {}).get('mean_abs', -1)
        p2 = rec.get('p2', {}).get('metrics', {}).get('mean_abs', -1)
        print(
            f'[stage={tag}] idx={idx} ok={rec["ok"]} drift={rec["drift"]} p1={p1:.3e} p2={p2:.3e} '
            f't={rec["elapsed_s"]:.2f}s',
            flush=True)
    return recs


def _summarize(recs):
    p1 = [r['p1']['all'] for r in recs if r.get('p1', {}).get('all')]
    p2 = [r['p2']['metrics'] for r in recs if r.get('p2', {}).get('metrics')]
    media = [r['media_sensitivity'] for r in recs if r.get('media_sensitivity')]
    p1_tokens = sum(m.get('count', 0) for m in p1)
    p1_tokens_expected = sum(m.get('expected_count', 0) for m in p1)
    p1_mism = sum(round(m.get('mismatch_gt_0.1', 0.0) * m.get('count', 0)) for m in p1)
    p2_tokens = sum(m.get('count', 0) for m in p2)
    p2_means = [m['mean_abs'] for m in p2]
    return {
        'cases': len(recs),
        'ok': int(sum(1 for r in recs if r['ok'])),
        'drift': int(sum(1 for r in recs if r['drift'])),
        'ids_all_match': bool(all(r['ids_match'] for r in recs)),
        'p1_mean_abs_avg': float(np.mean([m['mean_abs'] for m in p1])) if p1 else None,
        'p1_mean_abs_max': float(np.max([m['mean_abs'] for m in p1])) if p1 else None,
        'p1_p95_abs_max': float(np.max([m['p95_abs'] for m in p1])) if p1 else None,
        'p1_token_max_abs': float(np.max([m['max_abs'] for m in p1])) if p1 else None,
        'p1_tokens': int(p1_tokens),
        'p1_tokens_expected': int(p1_tokens_expected),
        'p1_mismatch_gt_0.1_tokens': int(p1_mism),
        'p2_mean_abs_avg': float(np.mean(p2_means)) if p2 else None,
        'p2_mean_abs_median': float(np.median(p2_means)) if p2 else None,
        'p2_token_max_abs': float(np.max([m['max_abs'] for m in p2])) if p2 else None,
        'p2_tokens': int(p2_tokens),
        'media_checked': len(media),
        'media_changed': int(sum(1 for m in media if m.get('changed'))),
        'errors': [e for r in recs for e in r['errors']],
    }


def _build_bundle(model_path, model_type, template_name, attn_impl, template_max_length=512, trust_remote_code=False):
    from swift.dev.builder import build_template
    from swift.dev.builder.model import build_model
    from swift.dev.config import DistributedConfig, ModelConfig, TemplateConfig
    from swift.model import get_model_processor

    _, proc = get_model_processor(
        model_path,
        model_type=model_type,
        load_model=False,
        **({
            'trust_remote_code': True
        } if trust_remote_code else {}))
    template_config = TemplateConfig(template=template_name, max_length=template_max_length)
    template = build_template(template_config, proc)
    model_config = ModelConfig(
        model=model_path,
        model_type=model_type,
        torch_dtype='bfloat16',
        attn_impl=attn_impl,
        trust_remote_code=True if trust_remote_code else None)
    dist = DistributedConfig(mode='local')
    model = build_model(model_config, dist, None, None)
    return {
        'template': template,
        'template_config': template_config,
        'model_config': model_config,
        'dist': dist,
        'model': model
    }


def _configure_runtime(bundle):
    from swift.dev.loss import configure_loss
    from swift.dev.processor import InputProcessor, input_processor_kwargs

    template, model = bundle['template'], bundle['model']
    options = input_processor_kwargs(template, bundle['template_config'], bundle['dist'], bundle['model_config'])
    model.set_processor(InputProcessor, **options)
    model.set_template(template)
    configure_loss(model, reduction='sum')
    model.set_eval_mode()


def _build_sampler(model_path,
                   template,
                   max_model_len,
                   gpu_memory_utilization,
                   enable_lora,
                   gdn_prefill_backend=None,
                   vllm_tp=1,
                   cuda_graph=False,
                   backend='vllm',
                   vllm_attn_backend=None,
                   vllm_moe_backend=None,
                   vllm_limit_mm=None,
                   vllm_kv_cache_dtype=None):
    if backend == 'sglang':
        from twinkle.sampler.sglang_sampler import SGLangSampler

        engine_args = {
            'tensor_parallel_size': vllm_tp,
            'data_parallel_size': 1,
            'mem_fraction_static': gpu_memory_utilization,
            'disable_cuda_graph': not cuda_graph,
            'enable_memory_saver': enable_lora,
            'context_length': max_model_len,
            'trust_remote_code': True,
        }
        sampler = SGLangSampler(model_id=model_path, engine_args=engine_args)
        sampler.set_template(template)
        return sampler
    from twinkle.sampler.vllm_sampler.vllm_sampler import vLLMSampler

    engine_args = {
        'tensor_parallel_size': vllm_tp,
        'gpu_memory_utilization': gpu_memory_utilization,
        'max_model_len': max_model_len,
        'enforce_eager': not cuda_graph,
        'attention_backend': vllm_attn_backend or 'FLASH_ATTN',
    }
    if vllm_moe_backend:
        engine_args['moe_backend'] = vllm_moe_backend
    if vllm_limit_mm:
        engine_args['limit_mm_per_prompt'] = json.loads(vllm_limit_mm)
    if vllm_kv_cache_dtype:
        engine_args['kv_cache_dtype'] = vllm_kv_cache_dtype
    if gdn_prefill_backend:
        # Qwen3.5 GDN prefill defaults to flashinfer on SM90+/SM100; older flashinfer builds lack
        # the kwargs vLLM 0.35 passes. Force the in-tree triton path when the flashinfer GDN is broken.
        engine_args['additional_config'] = {'gdn_prefill_backend': gdn_prefill_backend}
    if enable_lora:
        engine_args.update(enable_lora=True, max_loras=1, max_lora_rank=8)
    sampler = vLLMSampler(model_id=model_path, engine_args=engine_args)
    sampler.set_template(template)
    return sampler


def _install_lora(bundle, lora_rank, lora_alpha):
    from swift.dev.builder.adapter import apply_tuner
    from swift.dev.config import TunerConfig

    cfg = TunerConfig(
        tuner='lora',
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        target_modules=['all-linear'],
        init_weights='true')
    apply_tuner(bundle['model'], cfg)
    _configure_runtime(bundle)


def _fill_lora_b(model, seed, scale=0.02):
    inner = model.model
    strategy = getattr(model, 'strategy', None)
    if strategy is not None and hasattr(strategy, 'unwrap_model'):
        inner = strategy.unwrap_model(inner)
    gen = torch.Generator(device='cpu').manual_seed(seed)
    matched = []
    with torch.no_grad():
        for name, param in inner.named_parameters():
            if '.lora_B.' in name:
                vals = torch.randn(param.shape, generator=gen, dtype=torch.float32) * scale
                param.copy_(vals.to(device=param.device, dtype=param.dtype))
                matched.append(name)
    if not matched:
        raise RuntimeError('no .lora_B. parameters found after apply_tuner')
    return {'seed': seed, 'scale': scale, 'num_tensors': len(matched)}


def _sync(mgr, result, sampler_mode, merged):
    import gc

    gc.collect()
    torch.cuda.empty_cache()
    result.setdefault('trainer_mem_before_sync',
                      []).append({'allocated_gib': round(torch.cuda.memory_allocated() / 2**30, 2)})
    t0 = time.time()
    if merged:
        mgr.sync_weights()
    else:
        mgr.sync_weights(merge_and_sync=False, skip_base_sync=True)
    entry = {
        'mode': sampler_mode,
        'seconds': round(time.time() - t0, 3),
        'version': mgr.version(),
        'base_sync_done': mgr.base_sync_done
    }
    result.setdefault('syncs', []).append(entry)
    print(
        f'[sync] mode={sampler_mode} sec={entry["seconds"]} version={entry["version"]} '
        f'base_sync_done={entry["base_sync_done"]}',
        flush=True)


def run(args):
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    media_dir = Path(args.media_dir) if args.media_dir else out_path.parent / f'{out_path.stem}_media'
    family = args.family
    print(
        f'[start] family={family} mode={args.mode} model={args.model_path} '
        f'gpu={os.environ.get("CUDA_VISIBLE_DEVICES")}',
        flush=True)
    t0 = time.time()
    result = {
        'model_path': args.model_path,
        'model_type': args.model_type,
        'template': args.template,
        'family': family,
        'mode': args.mode,
        'attn_impl': args.attn_impl,
        'gdn_prefill_backend': args.gdn_prefill_backend,
        'vllm_attn_backend': args.vllm_attn_backend,
        'vllm_moe_backend': args.vllm_moe_backend,
        'vllm_tp': args.vllm_tp,
        'vllm_cuda_graph': args.vllm_cuda_graph,
        'rollout_backend': args.rollout_backend,
        'gpu_memory_utilization': args.gpu_mem_util,
        'max_model_len': args.max_model_len,
        'stages': {},
    }
    sampler = None
    try:
        bundle = _build_bundle(
            args.model_path,
            args.model_type,
            args.template,
            args.attn_impl,
            args.template_max_length,
            trust_remote_code=args.trust_remote_code)
        _configure_runtime(bundle)
        template, model = bundle['template'], bundle['model']
        lora_only = args.mode == 'lora_only'
        sampler = _build_sampler(
            args.model_path,
            template,
            args.max_model_len,
            args.gpu_mem_util,
            enable_lora=lora_only,
            gdn_prefill_backend=args.gdn_prefill_backend,
            vllm_tp=args.vllm_tp,
            cuda_graph=args.vllm_cuda_graph,
            vllm_attn_backend=args.vllm_attn_backend,
            vllm_moe_backend=args.vllm_moe_backend,
            vllm_limit_mm=args.vllm_limit_mm,
            vllm_kv_cache_dtype=args.vllm_kv_cache_dtype,
            backend=args.rollout_backend)
        image_pairs, audio_pairs = _build_media(media_dir)
        specs = _pick_specs(family, image_pairs, audio_pairs, args.max_new_tokens, args.limit_specs)
        result['cases_requested'] = len(specs)
        placeholder_ids = _placeholder_ids(template)
        print(f'[ready] template+model+vllm in {time.time() - t0:.1f}s specs={len(specs)}', flush=True)

        raw = _run_stage('baseline', family, template, model, sampler, placeholder_ids, specs)
        result['stages']['baseline'] = _summarize(raw)
        if args.mode != 'same_weight':
            _install_lora(bundle, args.lora_rank, args.lora_alpha)
            fill_scale = args.lora_fill_scale
            result['lora_fill_1'] = _fill_lora_b(model, args.seed, scale=fill_scale)
            raw = _run_stage('lora_presync_1', family, template, model, sampler, placeholder_ids, specs)
            result['stages']['lora_presync_1'] = _summarize(raw)
            import inspect
            from twinkle.checkpoint_engine.manager import CheckpointEngineManager
            if 'mode' in inspect.signature(CheckpointEngineManager.__init__).parameters:
                mgr = CheckpointEngineManager(model, sampler, mode='naive')
            else:
                # newer twinkle replaced the `mode` alias with an explicit `transport`.
                mgr = CheckpointEngineManager(model, sampler, transport='local')
            for round_no, seed in ((1, args.seed + 7), (2, args.seed + 14)):
                _sync(mgr, result, args.mode, merged=not lora_only)
                raw = _run_stage(f'post_sync_{round_no}', family, template, model, sampler, placeholder_ids, specs)
                result['stages'][f'post_sync_{round_no}'] = _summarize(raw)
                if round_no == 1:
                    result['lora_fill_2'] = _fill_lora_b(model, seed, scale=fill_scale)
                    raw = _run_stage('lora_presync_2', family, template, model, sampler, placeholder_ids, specs)
                    result['stages']['lora_presync_2'] = _summarize(raw)
    except Exception as exc:  # keep the artifact for a failing stage so the gate can report the error
        import traceback
        result['error'] = f'{type(exc).__name__}: {exc}'
        result['traceback'] = traceback.format_exc()
        print(f'[error] {result["error"]}\n{result["traceback"]}', flush=True)
    result['elapsed_s'] = round(time.time() - t0, 1)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(f'[saved] {out_path}', flush=True)
    if sampler is not None:
        try:
            sampler.shutdown()
        except Exception as exc:
            print(f'[warn] sampler shutdown: {exc}', flush=True)
    return 0 if 'error' not in result else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--model-type', default=None, help='optional; inferred from --model-path when omitted')
    parser.add_argument('--template', required=True)
    parser.add_argument('--family', required=True, choices=sorted(PROMPTS))
    parser.add_argument('--mode', choices=['same_weight', 'refit', 'lora_only'], default='same_weight')
    parser.add_argument('--out', required=True)
    parser.add_argument('--media-dir', default=None)
    parser.add_argument('--max-new-tokens', type=int, default=16)
    parser.add_argument('--max-model-len', type=int, default=512)
    parser.add_argument('--gpu-mem-util', type=float, default=0.12)
    parser.add_argument('--limit-specs', type=int, default=4)
    parser.add_argument('--attn-impl', default=None)
    parser.add_argument(
        '--gdn-prefill-backend', default=None, help='vLLM additional_config.gdn_prefill_backend (e.g. triton)')
    parser.add_argument(
        '--vllm-attn-backend',
        default=None,
        help='vLLM attention_backend override (default FLASH_ATTN; e.g. TRITON_MLA for MLA models)')
    parser.add_argument(
        '--vllm-moe-backend', default=None, help='vLLM moe_backend override (e.g. triton to avoid flashinfer MoE JIT)')
    parser.add_argument(
        '--template-max-length',
        type=int,
        default=512,
        help='TemplateConfig.max_length used to build the template (default 512)')
    parser.add_argument(
        '--trust-remote-code',
        action='store_true',
        help='Explicitly allow checkpoint custom code in config/model/processor loading')
    parser.add_argument(
        '--vllm-limit-mm', default=None, help='JSON dict passed as vLLM limit_mm_per_prompt (e.g. {"image": 0})')
    parser.add_argument(
        '--vllm-kv-cache-dtype', default=None, help='vLLM kv_cache_dtype override (e.g. bfloat16 to disable fp8 KV)')
    parser.add_argument('--vllm-tp', type=int, default=1)
    parser.add_argument('--vllm-cuda-graph', action='store_true')
    parser.add_argument('--rollout-backend', choices=['vllm', 'sglang'], default='vllm')
    parser.add_argument('--lora-rank', type=int, default=8)
    parser.add_argument('--lora-alpha', type=int, default=32)
    parser.add_argument('--lora-fill-scale', type=float, default=0.02)
    parser.add_argument('--seed', type=int, default=1234)
    args = parser.parse_args()
    raise SystemExit(run(args))


if __name__ == '__main__':
    main()
