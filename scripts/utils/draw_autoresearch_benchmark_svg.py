"""生成 webui benchmarks 页的 AutoResearch 对比图（zh / en 两版）。

手动执行：python3 scripts/utils/draw_autoresearch_benchmark_svg.py
输出：docs/v5/assets/autoresearch-jev.{zh,en}.svg。两种语言共用坐标，文案放在 _T[lang]。
图中分别展示首次研究开销、统一评测准确率和代表子任务差异；续训开销另计。
数值来自 JEV-9B 实验报告与 tasksource 评测结果（1471 题）。
"""
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'docs/v5/assets'

TB, CX = '#3566a0', '#98a2ab'  # TrainBench / codex
INK, MUTED, GRID = '#1f262d', '#5b656e', '#dfe4e9'
FONT = "system-ui,-apple-system,'Segoe UI','PingFang SC','Microsoft YaHei',sans-serif"
W, H = 1200, 560

_T = {
    'en':
    dict(
        title='JEV-9B automated tuning',
        sub='8 GPUs · Initial research results; follow-up training recorded separately',
        p_eff='Research cost',
        p_acc='Common evaluation: accuracy (%)',
        p_sub='Selected subtask gaps (percentage points)',
        wall='Research time (hours)',
        samples='Training examples (×10k)',
        tb='TrainBench + ms-swift',
        cx='codex + custom training code',
        faster='About 55% less time',
        fewer='About 1/8.7 as many samples',
        m_weighted='choice+score',
        m_exact='choice',
        m_score='score',
        m_noul='noul',
        tb_wins='+ TrainBench higher',
        cx_wins='− codex higher',
        subtasks=[
            ('goal-directed planning', 5.4),
            ('graph navigation', 3.6),
            ('evidence sufficiency', 1.7),
            ('record eligibility', 1.5),
            ('table lookup', -3.7),
            ('state reconstruction', -5.2),
            ('instruction execution', -5.5),
            ('policy applicability', -6.9),
            ('state perturbation', -7.1),
        ],
        note=('Of 17 subtasks, TrainBench scores higher on 4, codex on 9, and 4 tie; 9 are shown. Overall accuracy: '
              'McNemar p=0.18.'),
        per_round='Total training steps',
        cx_round='codex: 7,222',
        tb_round='TrainBench: about 1,656',
        legend_x=700,
        sub_label_size=11,
    ),
    'zh':
    dict(
        title='JEV-9B 自动调优',
        sub='8 卡 GPU · 首次研究结果；后续续训另计',
        p_eff='研究开销',
        p_acc='统一评测准确率（%）',
        p_sub='代表子任务差异（百分点）',
        wall='研究用时（小时）',
        samples='累计训练样本（万次）',
        tb='TrainBench + ms-swift',
        cx='codex + 自研训练代码',
        faster='用时减少约 55%',
        fewer='累计样本约为 1/8.7',
        m_weighted='choice+score',
        m_exact='choice',
        m_score='score',
        m_noul='noul',
        tb_wins='+ TrainBench 较高',
        cx_wins='− codex 较高',
        subtasks=[
            ('目标导向规划', 5.4),
            ('图导航', 3.6),
            ('证据充分性', 1.7),
            ('记录资格判定', 1.5),
            ('表项查找', -3.7),
            ('事件状态重构', -5.2),
            ('指令执行', -5.5),
            ('策略适用性', -6.9),
            ('状态扰动', -7.1),
        ],
        note='17 个子任务中 TrainBench 4 项较高、codex 9 项较高、4 项同分，图示其中 9 项。综合准确率 McNemar p=0.18。',
        per_round='总训练步数',
        cx_round='codex：7,222',
        tb_round='TrainBench：约 1,656',
        legend_x=800,
        sub_label_size=12,
    ),
}

# 效率面板：两组横向条；数值按组内最大值归一化。
EFF = [  # (label, codex, trainbench, scale_max, caption)
    ('wall', 5.09, 2 + 16 / 60, 5.5, 'faster'),
    ('samples', 92.4, 10.6, 100, 'fewer'),
]
ACC = [  # (label key, codex, trainbench)
    ('m_weighted', 68.6, 67.0),
    ('m_exact', 73.6, 72.0),
    ('m_score', 58.8, 57.2),
    ('m_noul', 80.6, 80.3),
]


def text(x, y, value, size=13, fill=INK, anchor='start', weight=400, extra=''):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}" {extra}>{escape(value)}</text>')


def panel_title(x, label):
    return text(x, 90, label, 15, INK, weight=600)


def legend(T, x0, y):
    gap = 150 if T['legend_x'] == 800 else 170
    out = [
        f'<rect x="{x0}" y="{y - 10}" width="12" height="12" rx="2" fill="{TB}"/>',
        text(x0 + 18, y, T['tb'], 12), f'<rect x="{x0 + gap}" y="{y - 10}" width="12" height="12" rx="2" fill="{CX}"/>',
        text(x0 + gap + 18, y, T['cx'], 12)
    ]
    return ''.join(out)


def svg(lang):
    T = _T[lang]
    o = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'font-family="{FONT}">', f'<rect width="{W}" height="{H}" fill="#ffffff"/>'
    ]
    o.append(text(40, 30, T['title'], 18, INK, weight=600))
    o.append(text(40, 50, T['sub'], 12, MUTED))
    o.append(legend(T, T['legend_x'], 30))
    for x in (400, 780):
        o.append(f'<line x1="{x}" y1="104" x2="{x}" y2="{H - 24}" stroke="{GRID}"/>')
    for x, label in ((40, 'p_eff'), (430, 'p_acc'), (810, 'p_sub')):
        o.append(panel_title(x, T[label]))

    # 效率：横向条，codex 在上、TrainBench 在下。
    bx, bw = 230, 150  # 条起点与最大长度
    for i, (key, cx_v, tb_v, vmax, cap) in enumerate(EFF):
        y0 = 124 + i * 150
        o.append(text(40, y0 + 12, T[key], 13, INK))
        o.append(f'<rect x="{bx}" y="{y0}" width="{bw}" height="22" fill="{GRID}" rx="3"/>')
        o.append(f'<rect x="{bx}" y="{y0 + 32}" width="{bw}" height="22" fill="{GRID}" rx="3"/>')
        o.append(f'<rect x="{bx}" y="{y0 + 32}" width="{bw * tb_v / vmax:.1f}" height="22" fill="{TB}" rx="3"/>')
        o.append(f'<rect x="{bx}" y="{y0}" width="{bw * cx_v / vmax:.1f}" height="22" fill="{CX}" rx="3"/>')
        o.append(text(bx + bw * cx_v / vmax + 8, y0 + 16, f'{cx_v:g}', 13, INK))
        value_label = f'{tb_v:.2f}' if key == 'wall' else f'{tb_v:g}'
        o.append(text(bx + bw * tb_v / vmax + 8, y0 + 48, value_label, 13, INK, weight=700))
        o.append(text(40, y0 + 84, T[cap], 13, TB, weight=600))
    o.append(text(40, 466, T['per_round'], 12, MUTED))
    o.append(text(40, 486, T['cx_round'], 12, MUTED))
    o.append(text(40, 504, T['tb_round'], 12, MUTED))

    # 准确率从 0 起画，不用截断坐标轴放大分差。
    ax, ay, aw, ah = 450, 124, 310, 290  # 原点左下角 (ax, ay+ah)

    def y_of(v):
        return ay + ah - v / 100 * ah

    for tick in (0, 25, 50, 75, 100):
        o.append(f'<line x1="{ax}" y1="{y_of(tick):.1f}" x2="{ax + aw}" y2="{y_of(tick):.1f}" stroke="{GRID}"/>')
        o.append(text(ax - 8, y_of(tick) + 4, str(tick), 11, MUTED, anchor='end'))
    o.append(f'<line x1="{ax}" y1="{ay + ah}" x2="{ax + aw}" y2="{ay + ah}" stroke="#9aa4ad"/>')
    group = aw / len(ACC)
    for i, (key, cx_v, tb_v) in enumerate(ACC):
        gx = ax + group * i + group / 2
        for dx, v, color in ((-24, cx_v, CX), (4, tb_v, TB)):
            top = y_of(v)
            o.append(
                f'<rect x="{gx + dx:.1f}" y="{top:.1f}" width="20" height="{ay + ah - top:.1f}" fill="{color}" rx="2"/>'
            )
            o.append(text(gx + dx + 10, top - 6, f'{v:.1f}', 11, INK, anchor='middle', weight=600))
        o.append(text(gx, ay + ah + 18, T[key], 11, INK, anchor='middle'))

    # 子任务差异：正值为 TrainBench 较高，负值为 codex 较高。
    sx, smax = 1020, 7.5  # 零点与最大绝对值（百分点）
    scale = 110 / smax  # 最长条 104px，左侧留给子任务名
    top0, step = 128, 40
    o.append(f'<line x1="{sx}" y1="{top0 - 16}" x2="{sx}" y2="{top0 + step * 9 - 8}" stroke="#9aa4ad"/>')
    o.append(text(sx, top0 - 22, '0', 11, MUTED, anchor='middle'))
    for i, (name, d) in enumerate(T['subtasks']):
        y = top0 + step * i
        color = TB if d > 0 else CX
        x = sx if d > 0 else sx + d * scale
        o.append(f'<rect x="{x:.1f}" y="{y}" width="{abs(d) * scale:.1f}" height="18" fill="{color}" rx="2"/>')
        o.append(text(sx - 118, y + 14, name, T['sub_label_size'], INK, anchor='end'))
        # 负向条的数值写在零线右侧，避免压到左侧的子任务名。
        o.append(
            text(x + abs(d) * scale + 6 if d > 0 else sx + 6, y + 14, f'{d:+.1f}', 11, INK, anchor='start', weight=600))
    o.append(text(810, top0 + step * 9 + 20, T['cx_wins'], 12, '#6f7982', weight=600))
    o.append(text(1010, top0 + step * 9 + 20, T['tb_wins'], 12, TB, weight=600))
    o.append(text(40, H - 6, T['note'], 11, MUTED))
    o.append('</svg>')
    return '\n'.join(o)


def main():
    for lang in _T:
        out = ASSETS / f'autoresearch-jev.{lang}.svg'
        out.write_text(svg(lang), encoding='utf-8')
        print(f'wrote {out.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
