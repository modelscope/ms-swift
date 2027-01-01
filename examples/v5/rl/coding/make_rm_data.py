# Copyright (c) ModelScope Contributors. All rights reserved.
"""Build the screenshot reward-model dataset from real human aesthetics preferences.

Run: python make_rm_data.py [--out-dir rm_data] [--pairs 150]
Emits rm_data/rm_data.jsonl: a seq_cls regression set where each preference pair becomes two rows,
chosen image label=1.0 and rejected image label=0.0. Train it with rm.sh.

Source: ms://AI-ModelScope/image-preferences-results (Apache License 2.0, ~10K text-to-image pairs
annotated by the Argilla community for prompt adherence and aesthetics). We keep only
aesthetics-focused pairs (evolution == 'quality') with a decisive winner: one image strictly beats
the other AND all ties combined, at least 2 votes, no toxic flag. The annotation rows reference
images by URL; the same image files are downloaded from the ModelScope mirror
(data-is-better-together/open-image-preferences-v1).
"""
import argparse
import collections
import concurrent.futures
import json
import os
import urllib.request

IMAGE_DATASET = 'data-is-better-together/open-image-preferences-v1'


def image_url(row_url):
    """Map an image URL from the annotation rows to its file on ModelScope."""
    path = row_url.split('/resolve/main/', 1)[1]
    return f'https://modelscope.cn/api/v1/datasets/{IMAGE_DATASET}/repo?Revision=master&FilePath={path}'


def decisive(votes):
    c = collections.Counter(votes)
    n1, n2 = c.get('image_1', 0), c.get('image_2', 0)
    ties = c.get('both_good', 0) + c.get('both_bad', 0) + c.get('toxic_content', 0)
    if c.get('toxic_content', 0):
        return None
    if n1 > n2 and n1 > ties and n1 >= 2:
        return 'image_1'
    if n2 > n1 and n2 > ties and n2 >= 2:
        return 'image_2'
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default='rm_data')
    ap.add_argument('--pairs', type=int, default=150)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    img_dir = os.path.join(args.out_dir, 'imgs')
    os.makedirs(img_dir, exist_ok=True)

    from modelscope import MsDataset
    ds = MsDataset.load('AI-ModelScope/image-preferences-results', split='train')

    pairs = []
    for i in range(len(ds)):
        row = ds[i]
        if row.get('evolution') != 'quality':
            continue
        winner = decisive(row['preference.responses'])
        if not winner:
            continue
        loser = 'image_2' if winner == 'image_1' else 'image_1'
        pairs.append((row['images'][winner], row['images'][loser], row['id']))
        if len(pairs) >= args.pairs:
            break
    print(f'selected {len(pairs)} decisive aesthetics pairs', flush=True)

    def fetch(url, idx, side):
        fn = os.path.join(img_dir, f'{idx:04d}_{side}.jpg')
        if os.path.exists(fn) and os.path.getsize(fn) > 1000:
            return fn
        try:
            req = urllib.request.Request(image_url(url), headers={'User-Agent': 'Mozilla/5.0'})
            data = urllib.request.urlopen(req, timeout=60).read()
            if len(data) < 1000:
                return None
            with open(fn, 'wb') as f:
                f.write(data)
            return fn
        except Exception as e:
            print(f'fetch fail {idx} {side}: {e}', flush=True)
            return None

    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {}
        for idx, (win_url, lose_url, pid) in enumerate(pairs):
            futs[pool.submit(fetch, win_url, idx, 'win')] = (idx, 'win', 1.0, pid)
            futs[pool.submit(fetch, lose_url, idx, 'lose')] = (idx, 'lose', 0.0, pid)
        for fut in concurrent.futures.as_completed(futs):
            idx, side, label, pid = futs[fut]
            fn = fut.result()
            if fn:
                rows.append({
                    'messages': [{
                        'role': 'user',
                        'content': '<image>Rate the visual aesthetics of this image.'
                    }],
                    'images': [fn],
                    'label':
                    label,
                    'pair_id':
                    pid,
                    'side':
                    side
                })

    rows.sort(key=lambda r: (r['pair_id'], r['side']))
    out = os.path.join(args.out_dir, 'rm_data.jsonl')
    with open(out, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    n_pos = sum(1 for r in rows if r['label'] == 1.0)
    print(f'{out}: {len(rows)} rows ({n_pos} chosen / {len(rows) - n_pos} rejected)', flush=True)


if __name__ == '__main__':
    main()
