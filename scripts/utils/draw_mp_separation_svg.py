"""生成 mp-separation 页的架构图（zh / en 两版）：入口 → SWIFT 层 → twinkle 组件 → twinkle infra。

手动执行：python3 scripts/utils/draw_mp_separation_svg.py
输出：docs/v5/assets/mp-separation.{zh,en}.svg。两种语言共用同一套坐标，文案放在 T[lang]；
卡片宽度固定，每行文字要控制在一行内。
"""
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'docs/v5/assets'

W, H = 1280, 900
BLUE, GREEN, GRAY = '#3b6fd8', '#1f9d74', '#6b7f99'

STYLE = ('text{font-family:%(font)s;fill:#1e2f47}\n'
         '.t{font-size:26px;font-weight:700}.st{font-size:14px;fill:#5b6f88}'
         '.h{font-size:16px;font-weight:700;fill:#fff}.ct{font-size:15px;font-weight:700}'
         '.cs{font-size:12.5px;fill:#5b6f88}.zh{font-size:15px;font-weight:700;fill:#3b6fd8}\n'
         '.zone{fill:#fff;stroke:#d7e0ea;stroke-width:1.5;filter:url(#shadow)}\n'
         '.card{fill:#f4f7fb;stroke:#dfe7f0;stroke-width:1.2}.cardb{fill:#eaf1fd;stroke:#c9d9f5;stroke-width:1.2}'
         '.cardg{fill:#f2faf7;stroke:#cfe8df;stroke-width:1.2}.cardy{fill:#fff8e8;stroke:#f1dfae;stroke-width:1.2}\n'
         '.c{fill:none;stroke:#3b6fd8;stroke-width:2.2;marker-end:url(#b)}'
         '.r{fill:none;stroke:#1f9d74;stroke-width:2.2;marker-end:url(#g)}'
         '.s{fill:none;stroke:#6b7f99;stroke-width:2;stroke-dasharray:6 5;marker-end:url(#k)}\n')

T = {
    'zh':
    dict(
        font='system-ui,-apple-system,"Segoe UI","PingFang SC","Noto Sans CJK SC","Microsoft YaHei",sans-serif',
        title='SWIFT 组件化与 M/P 分离架构',
        desc=('三种入口共用 SWIFT 层：命令行，Python 与 TrainBench 画布都经过 Config，Builders 与 Recipe。SWIFT 调用 twinkle 组件，组件把分布式执行交给 '
              'twinkle infra。infra 有三种形态：local 进程，Ray worker，remote 经 twinkle-server。TrainBench '
              '画布读同一份组件注册表，拖拽组件并按通道类型连线，运行时仍落到同一套 builders。'),
        h1='SWIFT：组件化与算法/执行分离',
        sub='SWIFT 负责配置，适配和训练流程；twinkle 提供可复用组件与执行机制。三种入口最终落到同一套组件。',
        entry='入口',
        entries=[('命令行', 'swift sft / grpo / infer 等命令'), ('Python', 'Config + recipe，或组件组装与自定义循环'),
                 ('TrainBench 画布', '拖拽组件，按通道类型连线，点击节点运行')],
        swift_layer='SWIFT 层',
        swift_cards=[('Config', '模型，数据，训练，分布式的旋钮', '默认值与组合校验'), ('Builders', '模型族识别，模板，数据集', '插件注册与组件构建'),
                     ('Recipe', '组装组件，定义目标', '训练循环，日志，保存与恢复'), ('TrainBench session', '读组件注册表，校验连线', '按节点依赖调度组件执行')],
        comp_layer='twinkle 组件：统一操作，不感知放置',
        comp_cards=[('数据', ['Dataset / PackingDataset', 'Template / Preprocessor', 'DataLoader']),
                    ('模型',
                     ['TransformersModel / MegatronModel', 'Loss / Metric', 'forward_backward / clip_grad_and_step']),
                    ('生成', ['vLLMSampler / SGLangSampler', 'Rollout / Env / Tool', 'CheckpointEngineManager']),
                    ('算法', ['Reward / Scorer', 'Advantage（grpo / gae / rloo ...）', '自定义公式与自定义代码组件'])],
        infra_layer='twinkle infra：同一段组件代码，三种执行形态',
        infra_cards=[('local', ['进程内调用或 torchrun 多进程', 'DeviceMesh 决定 dp / tp / pp / fsdp', '适合单机训练与调试']),
                     ('ray', ['DeviceGroup 放置 Ray actor，remote_class 调用', '训练模型，采样器，辅助模型各自成组', '单机与多机 RL 的默认形态']),
                     ('remote', ['twinkle_client 句柄经 HTTP 访问 twinkle-server', '权重，优化器与采样引擎常驻服务端', '客户端只保留算法与数据'])],
        legend='图例：',
        legend_items=('配置与控制', '训练数据流', '权重同步'),
        note='各层组件可单独替换；切换 infra 形态只改执行配置',
    ),
    'en':
    dict(
        font='system-ui,-apple-system,"Segoe UI",sans-serif',
        title='SWIFT componentization and mechanism / policy separation',
        desc=
        ('Three entry points share the SWIFT layer: the CLI, Python and the TrainBench canvas all pass through '
         'Config, Builders and Recipe. SWIFT calls twinkle components, which hand distributed execution to twinkle '
         'infra. infra has three modes: a local process, Ray workers, or remote through twinkle-server. The '
         'TrainBench canvas reads the same component registry, lets users drag components and connect them by channel '
         'type, and still lands on the same builders at run time.'),
        h1='SWIFT: components and algorithm / execution separation',
        sub=('SWIFT owns configuration, adaptation and the training flow; twinkle provides reusable components and '
             'execution. Three entry points land on the same components.'),
        entry='Entry points',
        entries=[('CLI', 'swift sft / grpo / infer commands'),
                 ('Python', 'Config + recipe, or components and custom loops'),
                 ('TrainBench canvas', 'Drag components, connect by channel type, run a node')],
        swift_layer='SWIFT layer',
        swift_cards=[
            ('Config', 'Model, data, training, parallel knobs', 'Defaults and combination checks'),
            ('Builders', 'Model family detection, template, dataset', 'Plugin registry and component building'),
            ('Recipe', 'Assemble components, define the objective', 'Training loop, logging, checkpointing'),
            ('TrainBench session', 'Reads registry, validates connections', 'Schedules components by node dependency')
        ],
        comp_layer='twinkle components: placement-agnostic',
        comp_cards=[('Data', ['Dataset / PackingDataset', 'Template / Preprocessor', 'DataLoader']),
                    ('Model',
                     ['TransformersModel / MegatronModel', 'Loss / Metric', 'forward_backward / clip_grad_and_step']),
                    ('Generation', ['vLLMSampler / SGLangSampler', 'Rollout / Env / Tool', 'CheckpointEngineManager']),
                    ('Algorithms',
                     ['Reward / Scorer', 'Advantage (grpo / gae / rloo ...)', 'Custom formulas and code components'])],
        infra_layer='twinkle infra: one component code base, three execution modes',
        infra_cards=[('local', [
            'In-process or torchrun multi-process', 'DeviceMesh decides dp / tp / pp / fsdp',
            'For single-node training and debugging'
        ]),
                     ('ray', [
                         'DeviceGroup places Ray actors, remote_class calls',
                         'Model, sampler and auxiliary models form groups', 'Default for single- and multi-node RL'
                     ]),
                     ('remote', [
                         'twinkle_client handles reach twinkle-server over HTTP',
                         'Weights, optimizer and sampler stay on the server', 'Client keeps only algorithms and data'
                     ])],
        legend='Legend:',
        legend_items=('Configuration & control', 'Training data', 'Weight sync'),
        note='Components are replaceable; switching infra only changes execution config',
    ),
}

# 横向四列（入口三列 / SWIFT 四列 / 组件四列 / infra 三列）的 x, w。
COL3 = ((40, 384), (448, 384), (856, 384))
COL4 = ((60, 268), (348, 268), (636, 268), (924, 296))


def text(x, y, value, cls, extra=''):
    return f'<text class="{cls}" x="{x}" y="{y}"{extra}>{escape(value)}</text>'


def card(x, y, w, h, cls, title, lines, title_dy=26, line_dy0=48, line_dy=18):
    out = f'<rect class="{cls}" x="{x}" y="{y}" width="{w}" height="{h}" rx="8"/>' if cls else \
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8"/>'
    out += text(x + 16, y + title_dy, title, 'ct')
    for i, line in enumerate(lines):
        out += text(x + 16, y + line_dy0 + line_dy * i, line, 'cs')
    return out


def svg(lang):
    L = T[lang]
    p = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(L["title"])}</title>',
        f'<desc id="desc">{escape(L["desc"])}</desc>',
        '<defs>',
        ('<linearGradient id="bg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fbfdff"/><stop offset="1" '
         'stop-color="#eef3f9"/></linearGradient>'),
        ('<filter id="shadow" x="-10%" y="-10%" width="120%" height="130%"><feDropShadow dx="0" dy="3" '
         'stdDeviation="6" flood-color="#1d3557" flood-opacity="0.10"/></filter>'),
        ('<marker id="b" markerWidth="10" markerHeight="10" refX="8" refY="4" orient="auto"><path d="M0 0L8 4L0 8Z" '
         f'fill="{BLUE}"/></marker>'),
        ('<marker id="g" markerWidth="10" markerHeight="10" refX="8" refY="4" orient="auto"><path d="M0 0L8 4L0 8Z" '
         f'fill="{GREEN}"/></marker>'),
        ('<marker id="k" markerWidth="10" markerHeight="10" refX="8" refY="4" orient="auto"><path d="M0 0L8 4L0 8Z" '
         f'fill="{GRAY}"/></marker>'),
        f'<style>{STYLE % dict(font=L["font"])}</style>',
        '</defs>',
        f'<rect width="{W}" height="{H}" rx="18" fill="url(#bg)"/>',
        text(48, 54, L['h1'], 't'),
        text(48, 82, L['sub'], 'st'),
        # 入口：三张卡片，各有一条控制箭头落到 SWIFT 层。
        text(48, 118, L['entry'], 'zh')
    ]
    for (x, w), (title, sub) in zip(COL3, L['entries']):
        p.append(f'<rect class="card" x="{x}" y="132" width="{w}" height="76" rx="10"/>'
                 + text(x + 20, 160, title, 'ct') + text(x + 20, 186, sub, 'cs'))
    # SWIFT 层：标题条 + 底板 + 四张卡片。
    p.append(f'<rect x="40" y="236" width="1200" height="40" rx="10" fill="{BLUE}"/>'
             + text(60, 262, L['swift_layer'], 'h'))
    p.append('<rect class="cardb" x="40" y="276" width="1200" height="112" rx="10"/>')
    for (x, w), (title, *lines) in zip(COL4, L['swift_cards']):
        p.append(card(x, 292, w, 80, 'card', title, lines, title_dy=26, line_dy0=50, line_dy=18))
    p += [
        '<path class="c" d="M232 208V292"/>', '<path class="c" d="M640 208V292"/>',
        '<path class="c" d="M1048 208V292"/>'
    ]
    # twinkle 组件：数据 → 模型 →（权重同步）→ 生成；SWIFT 层落到模型列。
    p.append(f'<rect x="40" y="412" width="1200" height="40" rx="10" fill="{GREEN}"/>'
             + text(60, 438, L['comp_layer'], 'h'))
    p.append(
        '<rect x="40" y="452" width="1200" height="150" rx="10" fill="#f2faf7" stroke="#cfe8df" stroke-width="1.2"/>')
    for (x, w), (title, lines) in zip(COL4, L['comp_cards']):
        p.append(card(x, 470, w, 114, 'cardg', title, lines, title_dy=26, line_dy0=50, line_dy=18))
    p += [
        '<path class="r" d="M330 527H348"/>', '<path class="r" d="M618 527H636"/>',
        '<path class="s" d="M906 527H924"/>', '<path class="c" d="M482 388V470"/>'
    ]
    # twinkle infra：三种执行形态，三条箭头分别从组件层的各列落下。
    p.append(f'<rect x="40" y="626" width="1200" height="40" rx="10" fill="{GRAY}"/>'
             + text(60, 652, L['infra_layer'], 'h'))
    p.append(
        '<rect x="40" y="666" width="1200" height="150" rx="10" fill="#f6f7f9" stroke="#dde3ea" stroke-width="1.2"/>')
    for (x, w), (title, lines) in zip(COL3, L['infra_cards']):
        p.append(card(x, 684, w, 114, 'card', title, lines, title_dy=26, line_dy0=50, line_dy=18))
    p += [
        '<path class="c" d="M195 602V684"/>',
        '<path class="c" d="M640 602V684"/>',
        '<path class="c" d="M1048 602V684"/>',
        # 图例。
        '<rect class="cardy" x="40" y="836" width="1200" height="44" rx="8"/>',
        text(60, 863, L['legend'], 'cs'),
        '<path class="c" d="M110 858H160"/>' + text(172, 863, L['legend_items'][0], 'cs'),
        '<path class="r" d="M330 858H380"/>' + text(392, 863, L['legend_items'][1], 'cs'),
        '<path class="s" d="M540 858H590"/>' + text(602, 863, L['legend_items'][2], 'cs'),
        text(760, 863, L['note'], 'cs'),
        '</svg>'
    ]
    return '\n'.join(p) + '\n'


def main():
    for lang in ('zh', 'en'):
        out = ASSETS / f'mp-separation.{lang}.svg'
        out.write_text(svg(lang))
        print(f'SVG_READY {out}', flush=True)


if __name__ == '__main__':
    main()
