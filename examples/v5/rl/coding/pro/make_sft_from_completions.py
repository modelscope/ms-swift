# Copyright (c) ModelScope Contributors. All rights reserved.
"""Rejection-sample cold-start SFT data from a GRPO completion log.

Run: python make_sft_from_completions.py output/coding_pro/completions.jsonl [--out sft_coldstart.jsonl]
Keeps rows whose check score == 1 (episode_end.check_report.score: gate + every checklist item
passed) and that were not truncated, at most --max-per-prompt rows per requirement, messages kept
verbatim so the multi-turn harness skill is trained. --flatten instead emits single-turn rows whose
assistant reply is the final index.html content, for templates that do not render tool messages.
"""
import argparse
import json
from collections import defaultdict
from make_rm_data_pro import reconstruct_html


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('log')
    ap.add_argument('--out', default='sft_coldstart.jsonl')
    ap.add_argument('--max-per-prompt', type=int, default=2)
    ap.add_argument('--flatten', action='store_true')
    args = ap.parse_args()
    per_prompt = defaultdict(int)
    kept = 0
    with open(args.out, 'w', encoding='utf-8') as out:
        for line in open(args.log, encoding='utf-8'):
            row = json.loads(line)
            if row.get('truncated'):
                continue
            if float(((row.get('episode_end') or {}).get('check_report') or {}).get('score', 0.0)) < 1.0 - 1e-6:
                continue
            messages = row.get('messages') or []
            key = json.dumps(row.get('prompt') or messages[:1], ensure_ascii=False)
            if per_prompt[key] >= args.max_per_prompt:
                continue
            if args.flatten:
                html = reconstruct_html(messages)
                if not html:
                    continue
                user = next((m['content'] for m in messages if m.get('role') == 'user'), '')
                messages = [{'role': 'user', 'content': user}, {'role': 'assistant', 'content': html}]
            per_prompt[key] += 1
            kept += 1
            out.write(json.dumps({'messages': messages}, ensure_ascii=False) + '\n')
    print(f'{args.out}: {kept} rows over {len(per_prompt)} prompts')
    if kept == 0:
        print('WARNING: no successful trajectory yet -- run GRPO longer or loosen the checklist before cold start.')


if __name__ == '__main__':
    main()
