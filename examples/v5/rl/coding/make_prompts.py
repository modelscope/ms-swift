# Copyright (c) ModelScope Contributors. All rights reserved.
"""Build the GRPO prompt dataset: one natural-language page requirement per row.

Run: python make_prompts.py [--out prompts.jsonl]
Each row is a single user turn; the policy writes the requested page to index.html in the sandbox.
prompts.jsonl already ships with 8 ready-to-use rows -- run this script to generate a larger set
(8 domains x 3 page types = 24 rows).
"""
import argparse
import json

DOMAINS = [
    'a coffee shop', 'a bicycle store', 'a music festival', 'a book club', 'a fitness studio', 'a travel agency',
    'a bakery', 'a tech startup'
]
PAGE_TYPES = ['landing page', 'product page', 'event page']
COLORS = ['blue', 'green', 'red', 'warm', 'dark', 'light', 'purple', 'orange']


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='prompts.jsonl')
    args = ap.parse_args()
    rows = []
    for i, domain in enumerate(DOMAINS):
        for j, page_type in enumerate(PAGE_TYPES):
            color = COLORS[(i + j) % len(COLORS)]
            requirement = f'Build a {color} {page_type} for {domain}. Write the complete page to index.html.'
            rows.append({'messages': [{'role': 'user', 'content': requirement}]})
    with open(args.out, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(f'{args.out}: {len(rows)} prompts')


if __name__ == '__main__':
    main()
