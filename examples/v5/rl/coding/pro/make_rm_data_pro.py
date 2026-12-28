# Copyright (c) ModelScope Contributors. All rights reserved.
"""Build screenshot-RM training data from rollout completion logs.

Run: python make_rm_data_pro.py output/eval_pro/completions.jsonl [more logs ...] --out-dir rm_data
Each kept row: the page reconstructed from the trajectory's last write_file(index.html) tool call,
rendered locally to a full-page PNG, labelled with the episode's check score
(episode_end.check_report.score -- a programmatic quality proxy, see rm_pro.sh). Rows without a
reconstructable page or truncated are skipped.
Needs Playwright + Chromium locally: pip install playwright && playwright install chromium.
"""
import argparse
import json
import os
from pathlib import Path


def reconstruct_html(messages: list) -> str:
    """The content of the last write_file call whose path ends in index.html."""
    html = ''
    for message in messages:
        for call in message.get('tool_calls') or []:
            fn = call.get('function') or {}
            if fn.get('name') != 'write_file':
                continue
            args = fn.get('arguments')
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    continue
            if not isinstance(args, dict):
                continue
            if str(args.get('path', '')).endswith('index.html') and args.get('content'):
                html = args['content']
    return html


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('logs', nargs='+')
    ap.add_argument('--out-dir', default='rm_data')
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    from playwright.sync_api import sync_playwright

    rows, labels = [], []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={'width': 1280, 'height': 900})
        for log in args.logs:
            for line in open(log, encoding='utf-8'):
                row = json.loads(line)
                if row.get('truncated'):
                    continue
                html = reconstruct_html(row.get('messages') or [])
                if not html:
                    continue
                label = float(((row.get('episode_end') or {}).get('check_report') or {}).get('score', 0.0))
                work = out / f'page_{len(rows)}'
                work.mkdir(exist_ok=True)
                (work / 'index.html').write_text(html, encoding='utf-8')
                page.goto(f'file://{(work / "index.html").resolve()}', wait_until='networkidle', timeout=30000)
                page.wait_for_timeout(300)
                png = work / 'screenshot.png'
                page.screenshot(path=str(png), full_page=True)
                rows.append({
                    'messages': [{
                        'role': 'user',
                        'content': 'How good is the web page in this screenshot?',
                    }],
                    'images': [str(png.resolve())],
                    'label': label,
                })
                labels.append(label)
        browser.close()
    with open(out / 'rm_data.jsonl', 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    hist = {}
    for label in labels:
        hist[round(label, 1)] = hist.get(round(label, 1), 0) + 1
    print(f'{out / "rm_data.jsonl"}: {len(rows)} rows; label histogram {dict(sorted(hist.items()))}')
    if len(set(round(x, 3) for x in labels)) <= 1:
        print('WARNING: labels are constant -- the RM would learn a constant; collect more varied runs first.')


if __name__ == '__main__':
    main()
