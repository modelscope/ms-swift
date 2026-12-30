#!/usr/bin/env python3
"""Real-model T2 regression: same-weight refit sweep with relative-baseline gates.

Runs a shard of the cached real-model matrix through ``rl_same_weight_probe.py`` and checks the
same per-model gates used during T2 calibration. Cold-cache models are skipped (never downloaded).

Real bf16 baselines sit at 0.02-0.18 mean-abs logprob difference across trainer/vLLM kernels, so
the gates are relative to the measured baseline rather than absolute; in that regime a sync bug
smaller than the baseline noise itself is not separable from cross-kernel bf16 noise.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

MODELS = [
    # (model_id, template, family, gpu_mem_util, max_model_len, extra); model_type is auto-inferred.
    ('Qwen/Qwen2.5-0.5B-Instruct', 'qwen2_5', 'text_dense', 0.15, 512, ()),
    ('Qwen/Qwen3.5-35B-A3B', 'qwen3_5', 'text_moe', 0.4, 512, ('--gdn-prefill-backend', 'triton')),
    ('Qwen/Qwen2.5-VL-3B-Instruct', 'qwen2_5_vl', 'vl', 0.2, 1024, ()),
    ('LLM-Research/Meta-Llama-3.1-8B-Instruct', 'llama3', 'text_dense', 0.25, 512, ()),
    ('Qwen/Qwen3.5-4B', 'qwen3_5', 'text_dense', 0.2, 1024, ('--gdn-prefill-backend', 'triton')),
    ('Qwen/Qwen2.5-Omni-3B', 'qwen2_5_omni', 'omni', 0.25, 1024, ()),
    ('Qwen/Qwen3-30B-A3B', 'qwen3', 'text_moe', 0.4, 512, ()),
    ('LLM-Research/Meta-Llama-3-8B-Instruct', 'llama3', 'text_dense', 0.25, 512, ()),
    ('Qwen/Qwen2.5-7B-Instruct', 'qwen2_5', 'text_dense', 0.25, 512, ()),
    ('Qwen/Qwen3.5-2B', 'qwen3_5', 'text_dense', 0.15, 1024, ('--gdn-prefill-backend', 'triton')),
    ('Qwen/Qwen2.5-VL-7B-Instruct', 'qwen2_5_vl', 'vl', 0.3, 1024, ()),
    ('Qwen/Qwen2.5-3B-Instruct', 'qwen2_5', 'text_dense', 0.2, 512, ()),
    ('nanbeige/Nanbeige4.3-3B', 'nanbeige', 'text_dense', 0.2, 512, ()),
    ('Qwen/Qwen3-0.6B', 'qwen3', 'text_dense', 0.12, 1024, ()),
    ('InfiniAI/Megrez-3b-Instruct', 'megrez', 'text_dense', 0.2, 512, ()),
    ('AIDC-AI/Marco-o1', 'qwen2_5', 'text_dense', 0.25, 512, ()),
    ('modelscope/Llama-2-7b-chat-ms', 'llama', 'text_dense', 0.25, 512, ()),
    ('Qwen/Qwen3.5-27B', 'qwen3_5', 'text_dense', 0.4, 512, ('--gdn-prefill-backend', 'triton')),
]


def _slug(model_id):
    return model_id.replace('/', '__').replace('-', '_').replace('.', '_')


def _local_model_dir(model_id):
    from modelscope import snapshot_download
    candidates = []
    try:
        candidates.append(snapshot_download(model_id, local_files_only=True))
    except Exception:
        pass
    extra_root = os.environ.get('SWIFT_REAL_MODELS_DIR')
    if extra_root:
        candidates.append(os.path.join(extra_root, model_id.rsplit('/', 1)[-1]))
    for path in candidates:
        if path and (glob.glob(os.path.join(path, '*.safetensors')) or glob.glob(os.path.join(path, '*.bin'))):
            return path
    raise FileNotFoundError(f'no weight file in cached snapshot for {model_id}: {candidates}')


def _assert_refit(result, family):
    stages = result['stages']
    for tag in ('baseline', 'lora_presync_1', 'lora_presync_2', 'post_sync_1', 'post_sync_2'):
        stage = stages[tag]
        assert stage['cases'] > 0 and stage['ok'] == stage['cases'], f'{tag}: {stage.get("ok")}/{stage.get("cases")}'
        assert stage['ids_all_match'], f'{tag}: ids diverged'
        if family in ('vl', 'omni'):
            assert stage['media_checked'] > 0 and stage['media_changed'] == stage['media_checked'], (
                f'{tag}: media sensitivity {stage.get("media_changed")}/{stage.get("media_checked")}')
    p1 = {tag: stages[tag]['p1_mean_abs_avg'] for tag in stages}
    base = p1['baseline']
    presync = (p1['lora_presync_1'], p1['lora_presync_2'])
    post = (p1['post_sync_1'], p1['post_sync_2'])
    # Both presync rounds must show a clear adapter-induced drift above the bf16 noise floor.
    for tag in ('lora_presync_1', 'lora_presync_2'):
        assert p1[tag] >= 1.5 * base, f'{tag} sentinel too weak: {p1[tag]} vs baseline {base}'
    assert min(post) <= 0.8 * max(presync), f'post fallback: {post} vs presync {presync}'
    # `drift` counts cases with any >0.1 mismatch and is expected nonzero at the bf16 noise floor;
    # gate the post-sync mismatch *ratio* relative to baseline instead.
    base_ratio = stages['baseline'].get('p1_mismatch_gt_0.1_tokens', 0) / max(stages['baseline'].get('p1_tokens', 0), 1)
    for tag, value in (('post_sync_1', post[0]), ('post_sync_2', post[1])):
        assert value <= 2.0 * base, f'{tag}: {value} > 2x baseline {base}'
        stage = stages[tag]
        ratio = stage.get('p1_mismatch_gt_0.1_tokens', 0) / max(stage.get('p1_tokens', 0), 1)
        assert ratio <= max(3.0 * base_ratio,
                            0.05), (f'{tag}: mismatch ratio {ratio:.3f} > limit (baseline {base_ratio:.3f})')
        p2b = stages['baseline'].get('p2_mean_abs_median')
        p2 = stage.get('p2_mean_abs_median')
        if p2 is not None:
            assert p2 <= max(2.0 * (p2b or 0.0), 0.05), f'{tag}: P2 median {p2} > limit (baseline {p2b})'
    assert [s['version'] for s in result['syncs']] == [1, 2], f'sync versions {result["syncs"]}'
    assert all(s['base_sync_done'] for s in result['syncs'])
    assert all(s['seconds'] > 0 for s in result['syncs'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--probe', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--nshards', type=int, default=1)
    parser.add_argument('--timeout', type=int, default=2400)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    my_models = [m for idx, m in enumerate(MODELS) if idx % args.nshards == args.shard]
    status_path = out_dir / f'shard{args.shard}_status.txt'
    with status_path.open('a') as sf:
        for model_id, template, family, util, max_len, extra in my_models:
            slug = _slug(model_id)
            try:
                model_dir = _local_model_dir(model_id)
            except Exception as exc:
                print(f'[SKIP] {model_id}: {exc}', flush=True)
                sf.write(f'SKIP {model_id} {type(exc).__name__}\n')
                sf.flush()
                continue
            out_json = out_dir / f'{slug}.json'
            log_path = out_dir / f'{slug}.log'
            try:
                from vllm.model_executor.models.registry import ModelRegistry
                from vllm.transformers_utils.config import get_config
                cfg = get_config(model_dir, trust_remote_code=True)
                archs = getattr(cfg, 'architectures', None) or []
                if not archs:
                    raise ValueError('config has no architectures')
                supported = set(ModelRegistry.get_supported_archs())
                missing = [arch for arch in archs if arch not in supported]
                if missing:
                    raise ValueError(f'architectures not registered in vLLM: {missing}')
            except Exception as exc:
                msg = f'vLLM unsupported: {type(exc).__name__}: {str(exc)[:160]}'
                print(f'[SKIP] {model_id}: {msg}', flush=True)
                sf.write(f'SKIP {model_id} {msg}\n')
                sf.flush()
                continue
            cmd = [
                sys.executable,
                args.probe,
                '--model-path',
                model_dir,
                '--template',
                template,
                '--family',
                family,
                '--mode',
                'refit',
                '--lora-fill-scale',
                '0.005',
                '--attn-impl',
                'flash_attention_2',
                '--limit-specs',
                '4',
                '--max-model-len',
                str(max_len),
                '--gpu-mem-util',
                str(util),
                '--out',
                str(out_json),
                *extra,
            ]
            print(f'[RUN] {model_id} shard={args.shard}', flush=True)
            started = time.time()
            try:
                with log_path.open('w') as lf:
                    proc = subprocess.run(
                        cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=args.timeout, env=os.environ.copy())
                rc = proc.returncode
                if rc != 0 or not out_json.exists():
                    raise RuntimeError(f'probe rc={rc}')
                result = json.loads(out_json.read_text())
                if result.get('error'):
                    raise RuntimeError(str(result['error'])[:300])
                _assert_refit(result, family)
                elapsed = time.time() - started
                print(f'[PASS] {model_id} in {elapsed:.0f}s', flush=True)
                sf.write(f'PASS {model_id} {elapsed:.0f}s\n')
            except Exception as exc:
                elapsed = time.time() - started
                print(f'[FAIL] {model_id} after {elapsed:.0f}s: {exc}', flush=True)
                sf.write(f'FAIL {model_id} {elapsed:.0f}s {str(exc)[:200]}\n')
            sf.flush()


if __name__ == '__main__':
    main()
