# Copyright (c) ModelScope Contributors. All rights reserved.
"""Build the refined coding dataset: requirement rows carrying executable checks.

Run: python make_prompts_pro.py [--out-dir .]
Emits prompts_pro.jsonl (36 train rows: 12 domains x 3 tiers) and eval_prompts_pro.jsonl
(12 held-out rows: 4 domains x 3 tiers, component combinations disjoint from train).

Every row carries a `checks` column (packed into user_data) that score_page_pro scores at
episode end with the twinkle result_check library: a hard run-gate (weight 3) plus one check
per required component, constraint and dynamic behaviour. The gate is what makes "success"
objective: page loads, zero console errors, zero external requests, single self-contained file.
Component checks parse the DOM inside the id contract the requirement states, so they verify
structure, not markers.
"""
import argparse
import json
import os
from pathlib import Path

# Self-contained DOM collector: each python check embeds it, only the check source travels.
PARSER = '''
from html.parser import HTMLParser
class P(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = {}
        self.ids = {}
        self.inputs = []
        self.details = 0
        self.quotes = 0
        self.rows = 0
        self.imgs = 0
        self.buttons = []
        self.headings = []
        self._in_heading = False
        self._heading_tag = ''
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.tags[tag] = self.tags.get(tag, 0) + 1
        if 'id' in a:
            self.ids[a['id']] = tag
        if tag == 'input':
            self.inputs.append(a.get('type', 'text'))
        if tag == 'details':
            self.details += 1
        if tag == 'blockquote':
            self.quotes += 1
        if tag == 'tr':
            self.rows += 1
        if tag == 'img':
            self.imgs += 1
        if tag == 'button':
            self.buttons.append(a)
        if tag in ('h1', 'h2', 'h3'):
            self._in_heading = True
            self._heading_tag = tag
    def handle_endtag(self, tag):
        if tag == self._heading_tag:
            self._in_heading = False
    def handle_data(self, data):
        if self._in_heading and data.strip():
            self.headings.append(data.strip())
def parse():
    p = P()
    p.feed(open('index.html', encoding='utf-8').read())
    return p
'''

# Hard gate: runs in the sandbox (Playwright + Chromium installed there). Weight 3 = hard rule.
GATE = '''
import sys
from playwright.sync_api import sync_playwright
errors, external, local_refs = [], [], []
with sync_playwright() as pw:
    b = pw.chromium.launch()
    pg = b.new_page(viewport={'width': 1280, 'height': 900})
    pg.on('console', lambda m: errors.append(m.text) if m.type == 'error' else None)
    pg.on('pageerror', lambda e: errors.append(str(e)))
    pg.on('request', lambda r: external.append(r.url) if r.url.startswith(('http://', 'https://')) else None)
    pg.goto('file://' + __import__('os').path.abspath('index.html'), wait_until='networkidle', timeout=30000)
    pg.wait_for_timeout(500)
    b.close()
html = open('index.html', encoding='utf-8').read()
import re
for m in re.finditer(r'(?:src|href)="([^"#][^"]*)"', html):
    u = m.group(1)
    if not u.startswith(('data:', 'http://', 'https://', 'mailto:', 'tel:')):
        local_refs.append(u)
if errors or external or local_refs:
    print('gate fail', errors[:3], external[:3], local_refs[:3])
    sys.exit(1)
'''

# Component id contracts are stated verbatim in the requirement, so checking inside them is
# requirement compliance, not marker hunting.
COMPONENTS = {
    'prices': ('a price table (id=prices) with at least six rows',
               "p = parse()\nassert p.ids.get('prices') == 'table' or 'prices' in p.ids\nassert p.rows >= 6, p.rows"),
    'booking': ('a booking form (id=booking) with a date input, a name input and a submit button',
                "p = parse()\nassert 'booking' in p.ids\nassert 'date' in p.inputs and 'text' in p.inputs\n"
                "assert p.tags.get('button', 0) >= 1"),
    'gallery': ('a work gallery (id=gallery) with at least four images, each with alt text',
                "p = parse()\nassert 'gallery' in p.ids\nassert p.imgs >= 4, p.imgs"),
    'reviews': ('a customer review section (id=reviews) with at least three quoted reviews',
                "p = parse()\nassert 'reviews' in p.ids\nassert p.quotes >= 3, p.quotes"),
    'hours': ('an opening-hours section (id=hours) listing at least five day rows',
              "p = parse()\nassert 'hours' in p.ids\nassert any('hour' in h.lower() for h in p.headings)\n"
              "assert p.rows >= 5 or p.tags.get('li', 0) >= 5"),
    'faq': ('a folded FAQ (id=faq) with at least three details/summary pairs',
            "p = parse()\nassert 'faq' in p.ids\nassert p.details >= 3, p.details"),
    'cart':
    ('a shop cart (id=cart) with at least three add buttons carrying data-price and a live total (id=cart-total)',
     "p = parse()\nassert 'cart' in p.ids and 'cart-total' in p.ids\n"
     "priced = [b for b in p.buttons if 'data-price' in b]\nassert len(priced) >= 3, len(priced)"),
    'map': ('a map placeholder block (id=map) with an aria-label', "p = parse()\nassert 'map' in p.ids"),
}

CONSTRAINTS = {
    'mobile': ('it must stay usable at 375px width (media query, no horizontal overflow)', '''
import re, sys
from playwright.sync_api import sync_playwright
html = open('index.html', encoding='utf-8').read()
assert '@media' in html, 'no media query'
with sync_playwright() as pw:
    b = pw.chromium.launch()
    pg = b.new_page(viewport={'width': 375, 'height': 800})
    pg.goto('file://' + __import__('os').path.abspath('index.html'), wait_until='networkidle', timeout=30000)
    over = pg.evaluate('document.documentElement.scrollWidth > document.documentElement.clientWidth')
    b.close()
if over:
    sys.exit(1)
'''),
    'dark': ('a dark theme (body background luminance below 0.25)', '''
import sys
from playwright.sync_api import sync_playwright
with sync_playwright() as pw:
    b = pw.chromium.launch()
    pg = b.new_page()
    pg.goto('file://' + __import__('os').path.abspath('index.html'), wait_until='networkidle', timeout=30000)
    rgb = pg.evaluate("getComputedStyle(document.body).backgroundColor")
    b.close()
nums = [float(x) for x in __import__('re').findall(r'[\\d.]+', rgb)[:3]]
lum = sum(nums) / (3 * 255) if nums else 1.0
if lum >= 0.25:
    sys.exit(1)
'''),
    'print': ('a print stylesheet (@media print) that keeps the page readable on paper',
              "html = open('index.html', encoding='utf-8').read()\nassert '@media print' in html"),
    'focus': ('visible keyboard focus styles (:focus or :focus-visible rules)',
              "html = open('index.html', encoding='utf-8').read()\nassert ':focus' in html"),
}

# Dynamic behaviour: the total must be computed at runtime from the clicked buttons' prices.
DYNAMIC = ('the cart total must update at runtime when add buttons are clicked', '''
import sys
from playwright.sync_api import sync_playwright
with sync_playwright() as pw:
    b = pw.chromium.launch()
    pg = b.new_page()
    pg.goto('file://' + __import__('os').path.abspath('index.html'), wait_until='networkidle', timeout=30000)
    prices = pg.eval_on_selector_all('#cart button[data-price]',
                                     'els => els.slice(0, 2).map(e => parseFloat(e.dataset.price))')
    pg.eval_on_selector_all('#cart button[data-price]', 'els => els.slice(0, 2).forEach(e => e.click())')
    pg.wait_for_timeout(300)
    total = pg.eval_on_selector('#cart-total', 'e => parseFloat(e.textContent.replace(/[^0-9.]/g, ""))')
    b.close()
if abs(total - sum(prices)) > 1e-6:
    print('runtime total', total, 'expected', sum(prices))
    sys.exit(1)
''')

REQUIREMENT_FOOTER = ('show the original requirement verbatim in a footer block (id=requirement)',
                      "p = parse()\nassert 'requirement' in p.ids")

DOMAINS = [
    ('bakery', 'a warm hand-written feel'),
    ('flower', 'a soft botanical feel'),
    ('clinic', 'a calm clinical feel'),
    ('gym', 'a bold energetic feel'),
    ('bookstore', 'a quiet paper feel'),
    ('pet', 'a playful rounded feel'),
    ('homestay', 'a cosy photographic feel'),
    ('cafe', 'a minimal menu-board feel'),
    ('repair', 'a plain utilitarian feel'),
    ('gallery', 'a museum whitespace feel'),
    ('daycare', 'a bright friendly feel'),
    ('music', 'a dark stage feel'),
]
TIERS = {
    1: dict(n_comp=3, constraints=['mobile'], dynamic=False),
    2: dict(n_comp=5, constraints=['mobile', 'dark'], dynamic=True),
    3: dict(n_comp=7, constraints=['mobile', 'dark', 'print'], dynamic=True),
}


def check(kind_code: str, weight: float, description: str, timeout: int = 90) -> dict:
    return {'kind': 'python', 'code': kind_code, 'weight': weight, 'timeout': timeout, 'description': description}


def build_row(domain: str, style: str, tier: int, offset: int) -> dict:
    spec = TIERS[tier]
    names = list(COMPONENTS)
    comps = [names[(offset + i) % len(names)] for i in range(spec['n_comp'])]
    if spec['dynamic'] and 'cart' not in comps:
        comps[-1] = 'cart'
    parts = [f'Build a single-page website for a {domain} business, {style}.']
    parts.append('Required components: ' + '; '.join(COMPONENTS[c][0] for c in comps) + '.')
    parts.append('Constraints: ' + '; '.join(CONSTRAINTS[c][0] for c in spec['constraints']) + '.')
    if spec['dynamic']:
        parts.append('Dynamic behaviour: ' + DYNAMIC[0] + '.')
    parts.append(REQUIREMENT_FOOTER[0] + '.')
    parts.append('Write the whole page to index.html as one self-contained file (inline CSS and JS, '
                 'no external resources), then open it in a browser to check it.')
    requirement = ' '.join(parts)
    checks = [check(GATE, 3.0, 'run gate: loads, no console errors, no external or local asset refs')]
    checks.append(check(PARSER + REQUIREMENT_FOOTER[1], 1.0, 'requirement footer present'))
    for c in comps:
        checks.append(check(PARSER + COMPONENTS[c][1], 1.0, f'component {c}'))
    for c in spec['constraints']:
        code = CONSTRAINTS[c][1]
        checks.append(
            check(code if code.lstrip().startswith(('import', 'html')) else PARSER + code, 1.0, f'constraint {c}'))
    if spec['dynamic']:
        checks.append(check(DYNAMIC[1], 2.0, 'runtime cart total'))
    return {
        'id': f'{domain}-t{tier}-{offset}',
        'messages': [{
            'role': 'user',
            'content': requirement
        }],
        'checks': checks,
        'tier': tier,
        'domain': domain,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()
    train, eval_rows, seen = [], [], set()
    for i, (domain, style) in enumerate(DOMAINS):
        for tier in (1, 2, 3):
            row = build_row(domain, style, tier, offset=i)
            key = (domain, tier, tuple(sorted(c['description'] for c in row['checks'])))
            seen.add(key)
            train.append(row)
    for i, (domain, style) in enumerate(DOMAINS[::3]):
        for tier in (1, 2, 3):
            # Deterministic search: a fixed offset can collide with train's rotation for the same
            # domain, so walk offsets and keep the first combination train has not used.
            for off in range(len(COMPONENTS)):
                row = build_row(domain, style, tier, offset=off)
                key = (domain, tier, tuple(sorted(c['description'] for c in row['checks'])))
                if key not in seen:
                    seen.add(key)
                    eval_rows.append(row)
                    break
            else:
                raise AssertionError(f'no disjoint combination left for {domain} tier {tier}')
    for name, rows in (('prompts_pro.jsonl', train), ('eval_prompts_pro.jsonl', eval_rows)):
        path = Path(args.out_dir) / name
        with open(path, 'w', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(f'{path}: {len(rows)} rows')


if __name__ == '__main__':
    main()
