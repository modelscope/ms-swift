# Copyright (c) ModelScope Contributors. All rights reserved.
"""Report one-shot success rate from an eval_pro.sh completion log.

Run: python eval_pro.py output/eval_pro/completions.jsonl eval_prompts_pro.jsonl
Success = not truncated AND rewards.env == 1 (run gate + every checklist item; eval serves no RM,
so the env reward is the check score alone). Also reports the mean/std of rewards.env per tier:
a near-zero std across a prompt's samples means the group carries no gradient signal (the
all-fail / all-pass failure mode), which is the first thing to check when a training run does
not move.
"""
import argparse
import json
import statistics
from collections import defaultdict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('log')
    ap.add_argument('prompts')
    args = ap.parse_args()
    meta = {}
    for line in open(args.prompts, encoding='utf-8'):
        row = json.loads(line)
        meta[row['messages'][0]['content']] = (row.get('tier'), row.get('domain'))
    by_tier = defaultdict(list)
    by_domain = defaultdict(list)
    checks = []
    for line in open(args.log, encoding='utf-8'):
        row = json.loads(line)
        user = next((m['content'] for m in row.get('prompt') or [] if m.get('role') == 'user'), '')
        tier, domain = meta.get(user, (None, None))
        check = float((row.get('rewards') or {}).get('env', 0.0))
        success = (not row.get('truncated')) and check >= 1.0 - 1e-6
        checks.append(check)
        by_tier[tier].append(success)
        by_domain[domain].append(success)
    total = sum(len(v) for v in by_tier.values())
    wins = sum(sum(v) for v in by_tier.values())
    print(f'one-shot success: {wins}/{total} = {wins / total:.3f}' if total else 'no rows')
    for tier in sorted(k for k in by_tier if k is not None):
        v = by_tier[tier]
        print(f'  tier {tier}: {sum(v)}/{len(v)} = {sum(v) / len(v):.3f}')
    for domain in sorted(k for k in by_domain if k is not None):
        v = by_domain[domain]
        print(f'  {domain}: {sum(v)}/{len(v)}')
    if checks:
        mean = statistics.mean(checks)
        std = statistics.pstdev(checks)
        print(f'rewards.env mean {mean:.3f} std {std:.3f}')
        if std < 1e-3:
            print('WARNING: check scores are constant -- no group variance, hence no GRPO gradient; '
                  'adjust task difficulty or reward shape before training longer.')


if __name__ == '__main__':
    main()
