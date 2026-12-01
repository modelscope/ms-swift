"""沿用原图的横向分层与蓝绿紫配色，生成 Agentic 数据流动画。

浏览器渲染拓扑底图；Pillow 绘制持续行进的虚线、并发样本和就绪队列。
以 fully_async + disaggregated 示意训推重叠，不把五个逻辑阶段串行播放。
Ray 图区分 recipe driver、control/rollout/env CPU actors 和 GPU actors；
远端训练服务图保留客户端 CPU 组件，仅把模型与采样引擎标为 server。
只生成文档资源，不启动训练、模型或环境。
"""
import asyncio
import io
from html import escape
from math import hypot
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'docs/v5/assets/agentic-rollout-flow.zh.gif'
TMP = ROOT / '.temp/agentic_flow_frames'

W, H = 1440, 900
FPS = 12
CYCLE_FRAMES = 144
BLUE, GREEN, PURPLE = '#23669c', '#148471', '#7952b3'
INK, MUTED = '#17384e', '#597387'
# 坐标沿用原图的横向层级：调度与评分、多轮交互、训练与权重同步。
NODES = {
    'dl': (96, 225, 200, 70, 'Dataloader', 'prompt 行', 'control'),
    'drv': (396, 225, 260, 70, 'StreamingDriver', '准入 · 调度 · 整组就绪', 'control'),
    'sc': (1052, 225, 284, 70, 'ORM / PRM scorers', '规则评分 · 奖励模型句柄', 'control'),
    'ro': (440, 365, 435, 78, 'MultiTurnRollout', '生成 → 工具调用 → 观察写回', 'rollout'),
    'ca': (1052, 365, 284, 78, 'ClusterAdapter', '可选 adaptive · 增减副本 / 借还 GPU', 'control'),
    'env': (96, 510, 300, 70, 'Env', 'local · AgentENV · OpenEnv', 'env'),
    'tool': (510, 510, 300, 70, 'ToolManager', '共享工具插件 · 每个样本一份', 'rollout'),
    'smp': (1030, 510, 306, 70, 'Sampler', 'vLLM / SGLang · 当前策略权重', 'gpu'),
    'adv': (160, 668, 270, 70, 'Advantage Stage', '组内归一化 · KL', 'control'),
    'tm': (565, 668, 360, 70, 'TrainableModel', 'forward_backward / clip_grad_and_step', 'gpu'),
    'ck': (1060, 668, 276, 70, 'CheckpointEngine', '权重发布 · 版本更新', 'control'),
}
# 路径同时用于 SVG 连线与移动标记；不读取或修改原 SVG 文件。
EDGES = {
    'prompt': ('M296 260 L396 260', 'prompt', 346, 242, BLUE),
    'step': ('M526 295 L526 365', 'step / stop', 476, 340, BLUE),
    'episode': ('M626 365 L626 295', 'rows + status', 691, 340, GREEN),
    'score': ('M656 247 L1052 247', '轨迹引用', 850, 232, BLUE),
    'scores': ('M1052 279 C920 311 792 311 656 279', '分数 · 按行对齐', 847, 296, GREEN),
    'sample': ('M875 412 C947 412 983 475 1125 510', '生成', 971, 461, GREEN),
    'tokens': ('M1030 555 L930 555 Q920 555 920 545 L920 466 Q920 457 909 455 L833 443', '采样 token', 960, 490, GREEN),
    'env': ('M548 443 C457 465 372 481 272 510', 'env session', 389, 478, GREEN),
    'tool': ('M658 443 L658 510', '工具 / 观察', 740, 482, GREEN),
    'batch': ('M470 295 L470 314 L20 314 L20 703 L160 703', '(rows, facts)', 83, 616, BLUE),
    'advantage': ('M430 703 L565 703', 'advantage', 498, 687, GREEN),
    'update': ('M925 703 L1060 703', 'step', 992, 687, BLUE),
    'weights': ('M1198 668 L1198 619 L1183 619 L1183 580', '权重同步 · NCCL / IPC / 分片 patch', 989, 615, PURPLE),
    'adjust': ('M650 295 L650 314 L1194 314 L1194 365', '', 0, 0, BLUE),
    'replicas': ('M1290 443 L1290 510', '副本调整', 1332, 481, BLUE),
    'lend': ('M1336 404 L1380 404 L1380 771 L745 771 L745 738', 'adaptive：副本调整与 GPU 借还', 1098, 790, BLUE),
}
STEPS = (
    ('准入', 'prompt 行进入有界窗口', ('dl', 'drv'), ('prompt',)),
    ('多轮交互', '生成 → 工具调用 → 观察写回', ('drv', 'ro', 'smp', 'tool', 'env'), ('step', 'sample', 'tokens', 'env', 'tool')),
    ('评分与就绪', '完成即评分，整组就绪后交付', ('ro', 'drv', 'sc'), ('episode', 'score', 'scores')),
    ('策略更新', '优势估计 → forward_backward → optimizer step', ('drv', 'adv', 'tm'), ('batch', 'advantage')),
    ('权重同步', '新策略发布给 sampler，进入下一轮', ('tm', 'ck', 'smp', 'ca'), ('update', 'weights', 'adjust', 'replicas', 'lend')),
)
DETAILS = {
    'ray': 'StreamingDriver 在 control actor 管理有界窗口；完整组进入就绪队列，上一批训练与新样本采样重叠。',
    'remote': '调度、rollout 与评分留在本地 driver，模型与采样在远端训练服务；按完整组交付，策略版本差由 max_staleness 约束。',
}
# 仅示意并发状态，不代表实测耗时、队列长度或固定样本阶段。
EPISODES = (('样本 A · 生成', 72, 0), ('样本 B · 工具', 96, 29), ('样本 C · 评分', 60, 41))


def text(x, y, value, *, size=16, color=MUTED, anchor='start', weight=400):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{escape(value)}</text>')


def pill(x, y, value, color, *, width=None):
    width = width or (len(value) * 7 + 22)
    return (f'<rect x="{x}" y="{y}" width="{width}" height="22" rx="11" '
            f'fill="{color}"/>' + text(x + width / 2, y + 15.5, value, size=12,
                                     color='white', anchor='middle', weight=600))


def scope(group, mode):
    if mode == 'remote':
        return ('server · GPU', PURPLE) if group == 'gpu' else ('driver', BLUE)
    return ('actor · GPU', PURPLE) if group == 'gpu' else (f'actor · {group}', GREEN)


def frame_svg(mode):
    remote = mode == 'remote'
    caption = '异步执行：多个样本在途，采样与上一批训练重叠'
    active_nodes = set(NODES) - {'ca'}
    active_edges = set(EDGES) - {'adjust', 'replicas', 'lend'}
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
             f'font-family="Noto Sans CJK SC, sans-serif" viewBox="0 0 {W} {H}">',
             '<defs><filter id="shadow" x="-15%" y="-30%" width="130%" height="180%">'
             '<feDropShadow dx="0" dy="3" stdDeviation="4" flood-color="#17384e" flood-opacity=".06"/>'
             '</filter></defs>', '<rect width="1440" height="900" fill="white"/>']
    parts += [text(52, 54, 'Agentic RL · 组件与数据流', size=30, color=INK, weight=700),
              text(52, 85, 'async_mode = fully_async · sampler_mode = disaggregated · 并发状态示意', size=17),
              pill(1170, 34, '远端训练服务 · 2 / 2' if remote else 'Ray · 1 / 2', PURPLE if remote else GREEN, width=218),
              text(1388, 83, 'Recipe / 训练循环：driver（CPU）', size=16, anchor='end', color=BLUE)]
    for i, (label, _, _, _) in enumerate(STEPS):
        x = 52 + i * 274
        col = (BLUE, GREEN, GREEN, PURPLE, PURPLE)[i]
        parts.append(f'<rect x="{x}" y="108" width="260" height="49" rx="12" fill="#f5f9fb"/>')
        parts.append(f'<circle cx="{x + 27}" cy="132.5" r="15" fill="{col}"/>')
        parts += [text(x + 27, 138, str(i + 1), size=16, color='white', anchor='middle', weight=700),
                  text(x + 54, 138, label, size=17, color=col, weight=600)]
    for y, h, label, fill, color in (
        (184, 126, '调度与评分 · CPU', '#f2f7fb', BLUE),
        (322, 280, '多轮交互 · rollout / env / sampler', '#f2f9f6', GREEN),
        (630, 124, '策略更新 · 优势估计 / 训练 / 同步', '#f8f5fb', PURPLE),
    ):
        parts += [f'<rect x="32" y="{y}" width="1376" height="{h}" rx="18" fill="{fill}"/>',
                  text(52, y + 24, label, size=15, color=color, weight=600)]
    parts.append(text(1379, 207, '节点标签 = 执行位置', size=13, anchor='end'))
    parts.append(text(52, 376, '并发在途样本', size=16, color=GREEN, weight=600))
    for i, (label, _, _) in enumerate(EPISODES):
        y = 400 + i * 25
        parts.append(text(52, y, label, size=14))
        parts.append(f'<rect x="236" y="{y - 8}" width="156" height="5" rx="2.5" fill="#dcece5"/>')
    parts.append(text(52, 480, '就绪队列', size=14, color=BLUE))
    parts.append(text(52, 498, '完整组交付', size=13, color=BLUE))
    if remote:
        # 只围住两个 GPU 节点，不把客户端 rollout / Env 错标为 server。
        for nid in ('smp', 'tm'):
            x, y, w, h, *_ = NODES[nid]
            parts.append(f'<rect x="{x - 9}" y="{y - 21}" width="{w + 18}" height="{h + 30}" '
                         f'rx="18" fill="none" stroke="{PURPLE}" stroke-width="1.3" stroke-dasharray="5 5"/>')
    for eid, (path, label, lx, ly, col) in EDGES.items():
        # 此动画展示分离式异步，GPU 借还不是主执行路径。
        if eid == 'lend' or (remote and eid in ('adjust', 'replicas')):
            continue
        on = eid in active_edges
        if eid == 'weights' and remote:
            label = 'HTTP：save → adapter_uri → sampler'
        marker = f'arr-{eid}'
        parts.append(f'<defs><marker id="{marker}" markerWidth="7" markerHeight="7" refX="6.5" refY="3.5" orient="auto-start-reverse">'
                     f'<path d="M0 0 L7 3.5 L0 7 Z" fill="{col}"/></marker></defs>')
        start_marker = f' marker-start="url(#{marker})"' if eid in ('env', 'tool') else ''
        parts.append(f'<path id="{eid}" d="{path}" fill="none" stroke="{col}" stroke-width="1.5" '
                     f'opacity="{.28 if on else .15}" stroke-dasharray="8 8" '
                     f'marker-end="url(#{marker})"{start_marker}/>')
        if label:
            parts.append(text(lx, ly, label, size=14, color=col if on else '#8ba3b1', anchor='middle'))
    for nid, (x, y, w, h, label, sub, group) in NODES.items():
        on = nid in active_nodes and not (remote and nid == 'ca')
        col = PURPLE if group == 'gpu' or nid == 'adv' else GREEN if group in ('rollout', 'env') else BLUE
        fill = '#f0ebf8' if group == 'gpu' or nid == 'adv' else '#eaf6f0' if nid == 'ro' else 'white'
        tag, tag_color = scope(group, mode)
        if nid == 'ck' and remote:
            label, sub = 'RemoteWeightSync', '保存 LoRA · 发布 adapter_uri'
        if nid == 'sc' and remote:
            sub = '规则在本地 driver · 奖励模型在远端'
        if nid == 'ca' and remote:
            tag, tag_color, col, fill = '未启用', '#91a5af', '#b9c9cf', '#f5f7f7'
            sub = '远端训练服务不使用 adaptive / GPU 借还'
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="13" fill="{fill}" '
                     f'stroke="{col if on else "#aec4cf"}" stroke-width="{2.4 if on else 1.3}" filter="url(#shadow)"/>')
        if on:
            parts.append(f'<rect x="{x + 17}" y="{y + h - 3}" width="{w - 34}" height="3" rx="1.5" fill="{col}"/>')
        parts += [text(x + w / 2, y + 30, label, size=21, color=INK, anchor='middle', weight=600),
                  text(x + w / 2, y + 53, sub, size=14 if nid in ('sc', 'ca', 'tm') else 15, anchor='middle')]
        bw = len(tag) * 7 + 22
        parts.append(pill(x + w - bw - 12, y - 12, tag, tag_color))
    parts.append(f'<rect x="32" y="808" width="1376" height="74" rx="15" fill="#f8fafb" stroke="#e5edf1"/>')
    parts += [text(52, 840, caption, size=21, color=INK, weight=600),
              text(52, 865, DETAILS[mode], size=16),
              text(1030, 600, '持续采样', size=13, color=GREEN),
              text(565, 760, '上一批训练', size=13, color=PURPLE)]
    return ''.join(parts)


def moving_dashes(draw, points, length, phase, color, *, reverse=False):
    if reverse:
        points = points[::-1]
    scale = (len(points) - 1) / length
    position = (phase % 28) - 28
    while position < length:
        lo, hi = max(position, 0), min(position + 12, length)
        if hi > lo:
            start, stop = int(lo * scale), min(int(hi * scale) + 1, len(points) - 1)
            draw.line([tuple(p) for p in points[start:stop + 1]], fill=color, width=3)
        position += 28


def async_indicators(draw, tick):
    for i, (_, period, offset) in enumerate(EPISODES):
        progress = ((tick + offset) % period) / period
        y = 392 + i * 25
        draw.rounded_rectangle((236, y, 236 + max(3, 156 * progress), y + 5), radius=2, fill=GREEN)
    # 不同时间入队和消费的完整组；采样进度与训练进度不同步。
    queue_length = (tick // 13 + 2) % 5
    for i in range(4):
        x = 145 + i * 37
        draw.rounded_rectangle((x, 464, x + 28, 480), radius=3,
                               fill=BLUE if i < queue_length else '#dce7ef')
    for x, y, w, progress, color in (
        (1047, 585, 270, ((tick + 16) % 54) / 54, GREEN),
        (582, 744, 326, ((tick + 41) % 87) / 87, PURPLE),
    ):
        draw.rounded_rectangle((x, y, x + w, y + 4), radius=2, fill='#e3eaf0')
        draw.rounded_rectangle((x, y, x + max(3, w * progress), y + 4), radius=2, fill=color)


async def main():
    from playwright.async_api import async_playwright
    TMP.mkdir(parents=True, exist_ok=True)
    scenes, paths = {}, {}
    async with async_playwright() as pw:
        browser = await pw.chromium.launch()
        page = await browser.new_page(viewport={'width': W, 'height': H}, device_scale_factor=1)
        for mode in ('ray', 'remote'):
            await page.set_content(f'<body style="margin:0">{frame_svg(mode)}</body>')
            await page.evaluate('document.fonts.ready')
            data = await page.screenshot()
            scenes[mode] = Image.open(io.BytesIO(data)).convert('RGB')
            scenes[mode].save(TMP / f'{mode}_async_base.png')
            if not paths:
                paths = await page.evaluate('''() => Object.fromEntries(
                    [...document.querySelectorAll('path[id]')].map(p => {
                        const length = p.getTotalLength();
                        return [p.id, Array.from({length: 1001}, (_, i) => {
                            const v = p.getPointAtLength(length * i / 1000); return [v.x, v.y];
                        })];
                    }))''')
        await browser.close()
    # 共用调色板避免逐帧换色造成闪烁；静态部分由 GIF 的差分帧复用。
    atlas = Image.new('RGB', (W // 2, H), 'white')
    for i, scene in enumerate(scenes.values()):
        atlas.paste(scene.resize((W // 2, H // 2)), (0, i * H // 2))
    palette = atlas.quantize(colors=248)
    colors = palette.getpalette()
    colors[744:768] = [35, 102, 156, 20, 132, 113, 121, 82, 179, 255, 255, 255] * 2
    palette.putpalette(colors)
    lengths = {eid: sum(hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))
               for eid, points in paths.items()}
    frames = []
    for mode in ('ray', 'remote'):
        for tick in range(CYCLE_FRAMES):
            image = scenes[mode].copy()
            draw = ImageDraw.Draw(image)
            for index, (eid, points) in enumerate(paths.items()):
                if eid in ('adjust', 'replicas', 'lend'):
                    continue
                if eid == 'weights' and tick % 72 < 52:
                    continue  # 周期发布，不把同步画成每时每刻持续发生。
                moving_dashes(draw, points, lengths[eid], tick * (2.4 + index % 3 * .5) + index * 7,
                              EDGES[eid][4], reverse=eid in ('env', 'tool') and tick % 48 >= 24)
            async_indicators(draw, tick)
            if tick in (0, 36, 72, 108):
                image.save(TMP / f'{mode}_async_{tick:03d}.png')
            frames.append(image.quantize(palette=palette, dither=Image.Dither.NONE))
    frames[0].save(OUT, save_all=True, append_images=frames[1:], duration=1000 // FPS,
                   loop=0, optimize=True, disposal=1)
    print(f'GIF_READY {OUT} {OUT.stat().st_size // 1024} KB; {len(frames)} frames; {W} × {H}', flush=True)


if __name__ == '__main__':
    asyncio.run(main())