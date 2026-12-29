"""从逐步指标生成 122B GRPO 稳定性和吞吐图，中英文共用数据与坐标。

手动执行时传入含 metrics.jsonl、metrics_raw.jsonl 的运行目录。
仅输出公开数值，不写入运行目录、机器地址或内部实验标识。
"""
import argparse
import json
import math
from html import escape
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'docs/v5/assets'
INK, MUTED, GRID = '#243448', '#67778b', '#e2e8f0'
BLUE, TEAL, ORANGE = '#386ac4', '#188c88', '#cc8545'
FONT = "system-ui,-apple-system,'Segoe UI','Noto Sans CJK SC','Microsoft YaHei',sans-serif"
TEXT = {
    'zh': {
        'stability': '122B LoRA GRPO · 训练稳定性',
        'performance': '122B LoRA GRPO · 迭代耗时与生成长度',
        'subtitle': '32 卡 · 16 卡训练 + 16 卡 rollout · 50 次更新',
        'gradient': '梯度范数',
        'reward': '训练 reward（MathAccuracy）',
        'gradient_note': '均值 0.013；第 26 步零优势，梯度为 0',
        'reward_note': 'reward 从 {first:.3f} 升至 {last:.3f}，峰值 {peak:.3f}',
        'step_time': '每步耗时（秒）',
        'length': '平均响应长度（token）',
        'time_note': '橙色点：保存 checkpoint；第 50 步未发布权重',
        'length_note': '实线：响应长度；虚线：8,192 token 生成上限',
        'step': 'optimizer step',
        'mean': '均值',
    },
    'en': {
        'stability': '122B LoRA GRPO · Training stability',
        'performance': '122B LoRA GRPO · Step time and response length',
        'subtitle': '32 devices · 16 training + 16 rollout devices · 50 updates',
        'gradient': 'Gradient norm',
        'reward': 'Training reward (MathAccuracy)',
        'gradient_note': 'Mean 0.013; zero advantage gives zero gradient at step 26',
        'reward_note': 'Reward rises from {first:.3f} to {last:.3f}; peak {peak:.3f}',
        'step_time': 'Step time (seconds)',
        'length': 'Mean response length (tokens)',
        'time_note': 'Orange dots: checkpoint steps; no weight publication at step 50',
        'length_note': 'Solid: response length; dashed: 8,192-token generation limit',
        'step': 'optimizer step',
        'mean': 'Mean',
    },
}


def text(x, y, value, size=15, color=INK, anchor='start', weight=400):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{escape(str(value))}</text>')


def panel(ox, title, note, values, limits, ticks, color, lang, mean_line=False, limit_line=None, checkpoint=False):
    left, top, width, height = ox + 70, 122, 452, 218
    low, high = limits

    def x(i):
        return left + i / 49 * width

    def y(v):
        return top + (high - v) / (high - low) * height

    out = [text(ox + 24, 98, title, 18, weight=600)]
    for v in ticks:
        out += [
            f'<line x1="{left}" x2="{left + width}" y1="{y(v):.2f}" y2="{y(v):.2f}" stroke="{GRID}"/>',
            text(left - 12,
                 y(v) + 5, f'{v:g}', 13, MUTED, 'end')
        ]
    for step in (1, 10, 20, 30, 40, 50):
        out.append(text(x(step - 1), top + height + 25, step, 13, MUTED, 'middle'))
    if low < 0 < high:
        out.append((f'<line x1="{left}" x2="{left + width}" y1="{y(0):.2f}" y2="{y(0):.2f}" stroke="{MUTED}" '
                    'stroke-dasharray="4 4"/>'))
    if mean_line:
        avg = mean(values)
        out.append((f'<line x1="{left}" x2="{left + width}" y1="{y(avg):.2f}" y2="{y(avg):.2f}" stroke="{color}" '
                    'stroke-dasharray="4 4" opacity=".45"/>'))
    if limit_line is not None:
        out.append((f'<line x1="{left}" x2="{left + width}" y1="{y(limit_line):.2f}" y2="{y(limit_line):.2f}" '
                    f'stroke="{ORANGE}" stroke-dasharray="5 4"/>'))
    points = ' '.join(f'{x(i):.2f},{y(v):.2f}' for i, v in enumerate(values))
    out.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.4"/>')
    for i, v in enumerate(values):
        saved = checkpoint and (i + 1) % 4 == 0
        out.append(
            f'<circle cx="{x(i):.2f}" cy="{y(v):.2f}" r="{4 if saved else 2.8}" fill="{ORANGE if saved else color}"/>')
    out += [
        text(left + width / 2, top + height + 49, TEXT[lang]['step'], 13, MUTED, 'middle'),
        text(ox + 24, 418, note, 13, MUTED)
    ]
    return '\n'.join(out)


def svg(lang, title, panels):
    return '\n'.join([
        ('<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="446" viewBox="0 0 1160 446" '
         f'font-family="{FONT}" role="img">'),
        f'<title>{escape(title)}</title>',
        '<rect width="1160" height="446" rx="16" fill="#fafcfe"/>',
        text(24, 33, title, 22, weight=700),
        text(24, 57, TEXT[lang]['subtitle'], 14, MUTED),
        '<line x1="578" x2="578" y1="80" y2="424" stroke="#e2e8f0"/>',
        *panels,
        '</svg>',
    ])


def load(run_dir):
    records = [json.loads(line) for line in (run_dir / 'metrics.jsonl').read_text().splitlines() if line.strip()]
    records.sort(key=lambda r: r['step'])
    rollout = [
        r['values'] for r in map(json.loads, (run_dir / 'metrics_raw.jsonl').read_text().splitlines())
        if r['stage'] == 'rollout'
    ]
    rollout.sort(key=lambda r: r['training/optimizer_step'])
    assert [r['step'] for r in records] == list(range(1, 51))
    assert [r['training/optimizer_step'] for r in rollout] == list(range(1, 51))
    assert all(math.isfinite(v) for r in records for v in (r['train/MathAccuracy_reward'], r['grad_norm']))
    assert rollout[-1]['training/weight_publications_this_iteration'] == 0
    return records, rollout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    records, rollout = load(args.run_dir)
    grad = [r['grad_norm'] for r in records]
    reward = [r['train/MathAccuracy_reward'] for r in records]
    times = [r['timing_s/step'] for r in rollout]
    lengths = [r['train/completion_length'] for r in records]
    for lang, t in TEXT.items():
        panels = [
            panel(
                0,
                t['gradient'],
                t['gradient_note'],
                grad, (0, .025), (0, .005, .01, .015, .02, .025),
                BLUE,
                lang,
                mean_line=True),
            panel(
                580,
                t['reward'],
                t['reward_note'].format(first=reward[0], last=reward[-1], peak=max(reward)),
                reward, (0, 1), (0, .2, .4, .6, .8, 1),
                TEAL,
                lang),
        ]
        (ASSETS / f'grpo-122b-stability.{lang}.svg').write_text(svg(lang, t['stability'], panels) + '\n')
        panels = [
            panel(
                0,
                t['step_time'],
                t['time_note'],
                times, (0, 1100), (0, 250, 500, 750, 1000),
                BLUE,
                lang,
                checkpoint=True),
            panel(
                580,
                t['length'],
                t['length_note'],
                lengths, (0, 9000), (0, 2000, 4000, 6000, 8000),
                TEAL,
                lang,
                limit_line=8192),
        ]
        (ASSETS / f'grpo-122b-performance.{lang}.svg').write_text(svg(lang, t['performance'], panels) + '\n')
    steady = [r for r in rollout if 2 <= r['training/optimizer_step'] <= 49 and r['training/optimizer_step'] % 4]
    assert len(steady) == 36
    print(f'稳态 {len(steady)} 步：{mean(r["timing_s/step"] for r in steady):.3f} s/步')
    print('已生成两类图表的中英文 SVG。')


if __name__ == '__main__':
    main()
