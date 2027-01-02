"""生成 SWIFT5 组件横纵设计图（中英文、三种布局）。

初稿：python3 scripts/utils/draw_component_axes_svg.py --drafts
正式版：python3 scripts/utils/draw_component_axes_svg.py --layout panels
默认输出 docs/v5/assets/component-axes.{zh,en}.svg；初稿单独放在 design-demos 下。
"""
import argparse
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'docs/v5/assets'
W, H = 1280, 900
BLUE, GREEN = '#3b6fd8', '#1f9d74'
LAYOUTS = ('layered', 'panels', 'matrix')

# 方法名来自 twinkle 各组件基类；Infra 只列机制，不将其画成业务组件。
T = {
    'zh':
    dict(
        title='SWIFT5：组件横向组合，执行纵向隔离',
        sub='组件定义训练过程，Infra 定义执行位置；业务流程与部署规模分别变化。',
        horizontal='横向：弱耦合组件，按标准 API 组合训练流程',
        horizontal_short='横向：组件组合',
        horizontal_note='各司其职，可单独替换；公共输入输出契约连接各组件。',
        caller='调用侧：SWIFT Recipe / Python 自定义循环',
        caller_short='调用侧',
        caller_note='定义训练流程，调用组件公共 API',
        components=[
            ('数据', '读取与编码', ('DataLoader', 'Template / Processor'), ('__iter__()', 'encode()')),
            ('采样', '生成训练样本', ('vLLMSampler', 'SGLangSampler'), ('sample()', )),
            ('损失', '定义优化目标', ('CrossEntropyLoss', 'DPOLoss / GRPOLoss'), ('__call__()', )),
            ('模型', '计算与参数更新', ('TransformersModel', 'MegatronModel'), ('forward_backward()', 'clip_grad_and_step()')),
            ('指标', '统计与评估', ('Metric', 'LossMetric / Accuracy'), ('accumulate()', 'calculate()')),
        ],
        contract='标准 API + 公共数据契约：InputFeature / Trajectory / ModelOutput',
        recipe='Recipe 选择并组合组件，形成 SFT / DPO / GRPO 等训练流程',
        extra='RL 还可组合 Rollout、Reward、Advantage；保存与恢复由模型 API 提供。',
        vertical='纵向：Infra 隔离调用侧与执行侧',
        vertical_short='纵向：执行隔离',
        infra='twinkle Infra',
        infra_note='屏蔽 Ray 的分布式调用细节，不承载训练算法',
        mechanisms=[('调用分发与结果收集', '@remote_class / @remote_function'), ('设备分组与并行拓扑', 'DeviceGroup / DeviceMesh'),
                    ('worker 管理与路由', '生命周期 / 副本 / 负载分配')],
        execution='执行侧：组件实例与计算后端',
        execution_short='执行侧',
        resources=[('单 GPU', 'local 直接调用', '进程内执行'), ('多 GPU / 多节点集群', 'Ray workers', '各组件独立配置设备与并行度'),
                   ('训练服务', 'twinkle-client → twinkle-server', '通过 HTTP 连接服务端执行')],
        scale='同一组件接口，从单 GPU 到多节点集群；改变执行配置，不把 Ray API 写入业务流程。',
        scope='范围：local / ray 是核心 Infra 模式；remote 经 client/server 接入；SWIFT5 RL 使用 ray。',
        legend=('组件组合 / 公共契约', '组件调用 / 执行分发'),
        matrix_headers=('组件', '职责', '标准 API', '组件实现'),
        matrix_note='API 在同类实现间保持一致；组件之间不依赖对方的并行内部结构。',
        panel_title='SWIFT5：组件组合与 RPC 管理',
        panel_sub='组件通过标准 API 组合训练流程，RPC 管理统一本地与集群执行。',
        panel_components='组件库',
        panel_contract='标准 API · 按需组合 · 独立替换',
        panel_cards=[('数据', '读取与组批', 'DataLoader', '__iter__()'), ('采样', '生成训练样本', 'vLLM / SGLang', 'sample()'),
                     ('损失', '定义优化目标', 'CE / DPO / GRPO', '__call__()'),
                     ('模型', '计算与参数更新', 'Transformers / Megatron', 'forward_backward()'),
                     ('指标', '统计与评估', 'LossMetric / Accuracy', 'accumulate()'),
                     ('扩展', 'Rollout / Reward', '环境与工具交互', 'rollout()')],
        panel_recipe='按需组合，形成训练流程',
        panel_bus='InputFeature / Trajectory / ModelOutput',
        panel_bus_note='公共数据契约',
        panel_rpc='RPC 管理',
        panel_rpc_items=('调用代理', '超时与异常'),
        panel_group='设备分组与 worker 路由',
        panel_group_note='DeviceGroup / DeviceMesh',
        panel_rpc_note='统一调用方式',
        panel_execution='执行侧',
        panel_execution_note='三种执行方式，按部署配置选择',
        panel_call='Recipe / 自定义循环',
        panel_local='单 GPU',
        panel_local_note='local · 进程内调用',
        panel_scale='多 GPU / 多节点',
        panel_scale_note='Ray 集群 · 独立并行',
        panel_remote='远程服务',
        panel_remote_note='client / server',
    ),
    'en':
    dict(
        title='SWIFT5: compose components, separate execution',
        sub=('Components define training operations; Infra defines where they run. '
             'Workflow and scale vary independently.'),
        horizontal='Horizontal: loosely coupled components with standard APIs',
        horizontal_short='Horizontal: composition',
        horizontal_note='Replace each component independently; connect them through explicit input/output contracts.',
        caller='Caller: SWIFT recipes / custom Python loops',
        caller_short='Caller',
        caller_note='Define the workflow; call public component APIs',
        components=[
            ('Data', 'Read and encode', ('DataLoader', 'Template / Processor'), ('__iter__()', 'encode()')),
            ('Sampler', 'Generate samples', ('vLLMSampler', 'SGLangSampler'), ('sample()', )),
            ('Loss', 'Define the objective', ('CrossEntropyLoss', 'DPOLoss / GRPOLoss'), ('__call__()', )),
            ('Model', 'Compute and update', ('TransformersModel', 'MegatronModel'), ('forward_backward()',
                                                                                     'clip_grad_and_step()')),
            ('Metric', 'Track and evaluate', ('Metric', 'LossMetric / Accuracy'), ('accumulate()', 'calculate()')),
        ],
        contract='Standard APIs + shared data contracts: InputFeature / Trajectory / ModelOutput',
        recipe='Recipes compose selected components into SFT / DPO / GRPO training workflows',
        extra='RL also composes Rollout, Reward and Advantage; model APIs handle save and resume.',
        vertical='Vertical: Infra separates caller from execution',
        vertical_short='Vertical: execution isolation',
        infra='twinkle Infra',
        infra_note='Hides Ray distributed-call details; contains no training algorithm',
        mechanisms=[('Dispatch and collection', '@remote_class / @remote_function'),
                    ('Device placement and topology', 'DeviceGroup / DeviceMesh'),
                    ('Worker lifecycle and routing', 'Lifecycle / replicas / load balancing')],
        execution='Execution: component instances and compute backends',
        execution_short='Execution',
        resources=[('Single GPU', 'local direct calls', 'In-process execution'),
                   ('Multi-GPU / multi-node cluster', 'Ray workers', 'Per-component placement and parallelism'),
                   ('Training service', 'twinkle-client → twinkle-server', 'HTTP access to server-side execution')],
        scale=('One component interface, from a single GPU to a multi-node cluster; '
               'configure execution, not business-level Ray calls.'),
        scope='Scope: core Infra supports local / ray; remote uses client/server; SWIFT5 RL runs in ray mode.',
        legend=('Composition / shared contracts', 'Component calls / dispatch'),
        matrix_headers=('Component', 'Responsibility', 'Standard API', 'Implementations'),
        matrix_note='Same APIs across implementations; no dependency on another component’s parallel internals.',
        panel_title='SWIFT5: components + RPC management',
        panel_sub='Standard APIs compose the training flow; RPC management unifies local and cluster execution.',
        panel_components='Components',
        panel_contract='Standard APIs · compose · replace',
        panel_cards=[('Data', 'Read and batch', 'DataLoader', '__iter__()'),
                     ('Sampler', 'Generate samples', 'vLLM / SGLang', 'sample()'),
                     ('Loss', 'Define the objective', 'CE / DPO / GRPO', '__call__()'),
                     ('Model', 'Compute and update', 'Transformers / Megatron', 'forward_backward()'),
                     ('Metric', 'Track and evaluate', 'LossMetric / Accuracy', 'accumulate()'),
                     ('Extension', 'Rollout / Reward', 'Environment and tools', 'rollout()')],
        panel_recipe='Compose components into a training flow',
        panel_bus='InputFeature / Trajectory / ModelOutput',
        panel_bus_note='Shared data contracts',
        panel_rpc='RPC management',
        panel_rpc_items=('Call proxy', 'Timeout and errors'),
        panel_group='Device groups and worker routing',
        panel_group_note='DeviceGroup / DeviceMesh',
        panel_rpc_note='Unified calling',
        panel_execution='Execution',
        panel_execution_note='Three execution modes, selected by deployment configuration',
        panel_call='Recipes / custom loops',
        panel_local='Single GPU',
        panel_local_note='local · in-process calls',
        panel_scale='Multi-GPU / multi-node',
        panel_scale_note='Ray · per-component parallelism',
        panel_remote='Remote service',
        panel_remote_note='client / server',
    ),
}


def text(x, y, value, cls='body', anchor='start'):
    return (f'<text x="{x}" y="{y}" class="{cls}" text-anchor="{anchor}">'
            f'{escape(value)}</text>')


def box(x, y, w, h, cls='card', radius=10):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" class="{cls}"/>'


def path(d, cls='call'):
    return f'<path d="{d}" class="{cls}"/>'


def lines(x, y, values, cls='body', step=22):
    return ''.join(text(x, y + i * step, value, cls) for i, value in enumerate(values))


def component_card(component, x, y, w=216, h=164):
    name, role, implementations, apis = component
    return (box(x, y, w, h, 'component') + text(x + 16, y + 29, name, 'cardtitle')
            + text(x + 16, y + 53, role, 'muted') + lines(x + 16, y + 80, implementations, 'body', 21)
            + lines(x + 16, y + 130, apis, 'api', 20))


def infra_band(L, x, y, w=1200):
    out = box(x, y, w, 128, 'infra') + text(x + 20, y + 30, L['infra'], 'whitehead')
    out += text(x + 192, y + 30, L['infra_note'], 'whitebody')
    col = (w - 40) / 3
    for i, (name, detail) in enumerate(L['mechanisms']):
        left = x + 20 + i * col
        out += text(left, y + 72, name, 'whitehead') + text(left, y + 98, detail, 'whitebody')
    return out


def resource_card(resource, x, y, w):
    name, mode, detail = resource
    return (box(x, y, w, 114) + text(x + 16, y + 28, name, 'cardtitle') + text(x + 16, y + 56, mode, 'body')
            + text(x + 16, y + 80, detail, 'muted'))


def layered(L):
    out = text(48, 120, L['horizontal'], 'greenhead') + text(48, 146, L['horizontal_note'], 'muted')
    out += box(40, 164, 1200, 316, 'zone') + text(60, 196, L['caller'], 'bluehead')
    for i, component in enumerate(L['components']):
        x = 60 + i * 236
        out += component_card(component, x, 220)
        out += path(f'M{x + 108} 384V407', 'join')
        out += f'<circle cx="{x + 108}" cy="407" r="4" fill="{GREEN}"/>'
    out += path('M168 407H1112', 'join')
    out += text(640, 439, L['contract'], 'greenbody', 'middle')
    out += text(640, 465, L['recipe'], 'body', 'middle')
    out += text(48, 518, L['vertical'], 'bluehead')
    out += infra_band(L, 40, 552)
    out += path('M640 480V549')
    out += text(1240, 718, L['execution_short'], 'bluehead', 'end')
    for resource, x, w in zip(L['resources'], (40, 376, 868), (312, 468, 372)):
        out += resource_card(resource, x, 736, w)
        out += path(f'M{x + w / 2} 680V734')
    return out


def execution_card(x, y, w, h, title, detail):
    return (box(x, y, w, h) + text(x + 20, y + 36, title, 'panelrolehead') + text(x + 20, y + 72, detail, 'panelnote'))


def panels(L):
    out = box(40, 140, 756, 500, 'zone') + box(820, 140, 420, 500, 'zone')
    out += text(68, 188, L['panel_components'], 'panelhead')
    out += text(768, 188, L['panel_contract'], 'panelnote', 'end')
    for i, (name, role, implementation, api) in enumerate(L['panel_cards']):
        x, y = 68 + (i % 3) * 236, 210 + (i // 3) * 152
        out += box(x, y, 224, 136, 'component')
        out += text(x + 18, y + 34, name, 'panelcard')
        out += text(x + 18, y + 61, role, 'panelrole')
        out += text(x + 18, y + 94, implementation, 'panelimplementation')
        out += text(x + 18, y + 119, api, 'panelapi')
        out += f'<circle cx="{x + 205}" cy="{y + 28}" r="4" fill="{GREEN}"/>'
    out += path('M68 518H768', 'join')
    out += path('M418 518V548', 'compose')
    out += box(68, 552, 700, 76, 'bluecard')
    out += text(92, 582, 'Recipe', 'panelhead')
    out += text(92, 607, L['panel_recipe'], 'panelnote')
    out += text(92, 623, L['panel_bus'], 'panelnote')
    out += text(740, 596, 'SFT / DPO / GRPO', 'panelrecipe', 'end')
    out += box(848, 170, 364, 100, 'bluecard')
    out += text(876, 208, L['caller_short'], 'panelcard')
    out += text(876, 243, L['panel_call'], 'panelrole')
    out += path('M1030 270V306')
    out += box(848, 310, 364, 296, 'infra')
    out += text(876, 350, L['panel_rpc'], 'panelwhitehead')
    out += text(876, 382, L['panel_rpc_note'], 'panelwhite')
    out += path('M876 402H1184', 'whiteline')
    for i, item in enumerate(L['panel_rpc_items']):
        out += text(876 + i * 166, 432, item, 'panelwhite')
    out += text(876, 500, L['panel_group'], 'panelwhitehead')
    out += text(876, 532, L['panel_group_note'], 'panelwhite')
    out += path('M1030 606V660')
    out += path('M768 590H806V220H846')
    out += box(40, 664, 1200, 172, 'zone')
    out += text(68, 694, L['panel_execution'], 'panelcard')
    out += text(1212, 694, L['panel_execution_note'], 'panelnote', 'end')
    out += execution_card(68, 712, 376, 100, L['panel_local'], L['panel_local_note'])
    out += execution_card(452, 712, 376, 100, L['panel_scale'], L['panel_scale_note'])
    out += execution_card(836, 712, 376, 100, L['panel_remote'], L['panel_remote_note'])
    return out


def matrix(L):
    out = text(48, 122, L['horizontal'], 'greenhead')
    out += text(48, 148, L['matrix_note'], 'muted')
    out += box(40, 170, 1200, 354, 'zone')
    out += box(40, 170, 1200, 44, 'greenbar')
    cols = (60, 226, 472, 840)
    for x, name in zip(cols, L['matrix_headers']):
        out += text(x, 198, name, 'whitehead')
    for i, (name, role, implementations, apis) in enumerate(L['components']):
        y = 214 + i * 62
        if i % 2 == 0:
            out += box(42, y, 1196, 62, 'tint', 0)
        out += text(cols[0], y + 36, name, 'cardtitle')
        out += text(cols[1], y + 36, role)
        out += lines(cols[2], y + 24, apis, 'api', 21)
        out += lines(cols[3], y + 24, implementations, 'body', 21)
    out += box(40, 548, 1200, 62, 'bluecard')
    out += text(60, 574, L['caller'], 'bluehead')
    out += text(60, 598, L['recipe'], 'muted')
    out += infra_band(L, 40, 642)
    out += path('M640 610V640')
    out += text(1240, 802, L['execution_short'], 'bluehead', 'end')
    for resource, x, w in zip(L['resources'], (40, 376, 868), (312, 468, 372)):
        name, mode, _ = resource
        out += box(x, 814, w, 36) + text(x + 12, 838, name + ' / ' + mode, 'small')
        out += path(f'M{x + w / 2} 770V812')
    return out


def svg(lang, layout):
    L = T[lang]
    title = L['panel_title'] if layout == 'panels' else L['title']
    subtitle = L['panel_sub'] if layout == 'panels' else L['sub']
    height = 860 if layout == 'panels' else H
    font = ('system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",'
            '"Hiragino Sans GB","Microsoft YaHei","Noto Sans CJK SC",sans-serif')
    style = (f'text{{font-family:{font};fill:#1e2f47}}'
             '.title{font-size:28px;font-weight:700}.body{font-size:15px}'
             '.muted{font-size:14px;fill:#50637c}.small{font-size:13px;fill:#50637c}'
             '.cardtitle{font-size:18px;font-weight:700}.api{font-size:14px;fill:#24684f;'
             'font-family:ui-monospace,SFMono-Regular,Consolas,monospace}'
             f'.bluehead{{font-size:18px;font-weight:700;fill:{BLUE}}}'
             f'.greenhead{{font-size:19px;font-weight:700;fill:{GREEN}}}'
             '.greenbody{font-size:15px;fill:#24684f}'
             '.whitehead{font-size:16px;font-weight:700;fill:white}.whitebody{font-size:14px;fill:white}'
             '.zone{fill:white;stroke:#d7e0ea;stroke-width:1.5;filter:url(#shadow)}'
             '.card{fill:#f4f7fb;stroke:#dfe7f0;stroke-width:1.2}'
             '.component{fill:#f2faf7;stroke:#cfe8df;stroke-width:1.2}'
             '.bluecard{fill:#eaf1fd;stroke:#c9d9f5;stroke-width:1.2}'
             f'.infra{{fill:{BLUE};stroke:#2b58b3;stroke-width:1.2}}'
             f'.greenbar{{fill:{GREEN}}}.tint{{fill:#f2faf7;stroke:none}}'
             f'.call{{fill:none;stroke:{BLUE};stroke-width:2.2;marker-end:url(#arrow)}}'
             f'.join{{fill:none;stroke:{GREEN};stroke-width:2}}'
             f'.compose{{fill:none;stroke:{GREEN};stroke-width:2.2;marker-end:url(#greenarrow)}}'
             '.paneltitle{font-size:34px;font-weight:700}.panelsub{font-size:19px;fill:#50637c}'
             '.panelhead{font-size:27px;font-weight:700;fill:#24684f}'
             '.panelcard{font-size:25px;font-weight:700}.panelrole{font-size:18px;fill:#50637c}'
             '.panelrolehead{font-size:17px;font-weight:700}'
             '.panelimplementation{font-size:15px;fill:#394f6d}'
             '.panelapi{font-size:15px;fill:#24684f;'
             'font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}'
             '.panelnote{font-size:15px;fill:#50637c}.panelrecipe{font-size:18px;fill:#394f6d}'
             '.panelremote{font-size:15px;font-weight:700}'
             '.panelwhitehead{font-size:20px;font-weight:700;fill:white}'
             '.panelwhite{font-size:16px;fill:white}'
             f'.whiteline{{stroke:white;stroke-opacity:.35;stroke-width:1}}')
    description = (
        subtitle + ' ' + L['panel_recipe'] if layout == 'panels' else ' '.join(
            (L['horizontal_note'], L['recipe'], L['infra_note'], L['scale'], L['scope'])))
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" '
        'role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title><desc id="desc">{escape(description)}</desc>',
        '<defs><linearGradient id="bg" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0" stop-color="#fbfdff"/><stop offset="1" stop-color="#eef3f9"/></linearGradient>',
        '<filter id="shadow" x="-10%" y="-10%" width="120%" height="130%">'
        '<feDropShadow dx="0" dy="3" stdDeviation="5" flood-color="#1d3557" flood-opacity="0.08"/></filter>',
        f'<marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">'
        f'<path d="M0 0L7 4L0 8Z" fill="{BLUE}"/></marker>',
        f'<marker id="greenarrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">'
        f'<path d="M0 0L7 4L0 8Z" fill="{GREEN}"/></marker>',
        f'<style>{style}</style></defs>',
        f'<rect width="{W}" height="{height}" rx="18" fill="url(#bg)"/>',
        text(48, 64 if layout == 'panels' else 52, title, 'paneltitle' if layout == 'panels' else 'title'),
        text(48, 102 if layout == 'panels' else 82, subtitle, 'panelsub' if layout == 'panels' else 'muted'),
        {
            'layered': layered,
            'panels': panels,
            'matrix': matrix
        }[layout](L),
    ]
    if layout != 'panels':
        out.extend([
            path('M48 878H84', 'join') + text(96, 883, L['legend'][0], 'small'),
            path('M374 878H410') + text(424, 883, L['legend'][1], 'small'),
            text(680, 877, 'local / ray: twinkle Infra', 'small'),
            text(680, 894, 'remote: twinkle-client / twinkle-server; SWIFT5 RL: ray', 'small'),
        ])
    out.append('</svg>')
    return '\n'.join(out) + '\n'


def preview_html(layout):
    return (f'<!doctype html><html lang="zh"><meta charset="utf-8"><title>SWIFT5 {layout}</title>'
            '<style>body{margin:0;background:#eef3f9;font-family:system-ui}nav{padding:12px 24px;'
            'display:flex;gap:24px}a{color:#2b58b3}img{display:block;width:1280px;max-width:100%;margin:auto}</style>'
            f'<nav><b>{layout}</b><a href="{layout}.zh.svg">中文 SVG</a>'
            f'<a href="{layout}.en.svg">English SVG</a></nav>'
            f'<img src="{layout}.zh.svg" alt="SWIFT5 组件横纵设计"><img src="{layout}.en.svg" '
            'alt="SWIFT5 component composition and execution isolation"></html>\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layout', choices=LAYOUTS, default='panels')
    parser.add_argument('--drafts', action='store_true', help='生成三种布局初稿，不覆盖正式资产')
    args = parser.parse_args()
    destination = ASSETS / 'design-demos/component-axes' if args.drafts else ASSETS
    destination.mkdir(parents=True, exist_ok=True)
    for layout in LAYOUTS if args.drafts else (args.layout, ):
        name = layout if args.drafts else 'component-axes'
        for lang in ('zh', 'en'):
            output = destination / f'{name}.{lang}.svg'
            output.write_text(svg(lang, layout), encoding='utf-8')
            print(f'SVG_READY {output}', flush=True)
        if args.drafts:
            (destination / f'{layout}.html').write_text(preview_html(layout), encoding='utf-8')


if __name__ == '__main__':
    main()
