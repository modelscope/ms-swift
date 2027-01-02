"""生成 installation 页的包依赖关系图（zh / en 两版）。

手动执行：python3 scripts/utils/draw_package_dependencies_svg.py
输出：docs/v5/assets/package-dependencies.{zh,en}.svg。两层语言共用同一套坐标，
文案放在 T[lang]；卡片宽度固定，每行文字要控制在一行内。
"""
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'docs/v5/assets'

RED, BLUE = '#c0392b', '#3566a0'

T = {
    'zh':
    dict(
        title='ms-swift 与 twinkle 三包的依赖关系',
        desc=('ms-swift 的 base 依赖 twinkle-kit，extras [server] 与 [client] 分别依赖 twinkle-server 与 '
              'twinkle-client；twinkle-server 与 twinkle-client 只依赖 twinkle-kit，都不依赖 ms-swift。'),
        font='system-ui,-apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif',
        band_top='业务编排层',
        band_mid='服务与 SDK 层',
        band_kit='通用组件层',
        swift=('ms-swift', '训练 / 推理 / 部署 / 评测的 CLI 与 Python API',
               'base 依赖 twinkle-kit · extras：[server] [client] [megatron] [eval]'),
        server=('twinkle-server', '多租户训练与采样服务', 'Ray Serve · 部署在提供 GPU 的机器'),
        client=('twinkle-client', '远程训练的 Python SDK 与命令行', '无需本地 GPU'),
        kit=('twinkle-kit', '训练 / 推理 / agentic 通用组件库', 'infra · sampler · template · storage · strategy'),
        base_dep='base 依赖',
        extras_server='extras [server]',
        extras_client='extras [client]',
        no_dep='不依赖 ms-swift',
        legend_dep='pip 依赖，箭头指向被依赖方',
        legend_no='不存在的反向依赖：twinkle-server / twinkle-client 均不依赖 ms-swift',
    ),
    'en':
    dict(
        title='Package dependencies between ms-swift and the three twinkle distributions',
        desc=(
            'The base dependencies of ms-swift include twinkle-kit; the [server] and [client] extras pull in '
            'twinkle-server and twinkle-client. twinkle-server and twinkle-client depend only on twinkle-kit; neither '
            'depends on ms-swift.'),
        font='system-ui,-apple-system,"Segoe UI",sans-serif',
        band_top='Orchestration layer',
        band_mid='Service and SDK layer',
        band_kit='Shared component layer',
        swift=('ms-swift', 'CLI and Python API for training / inference / deployment / evaluation',
               'base dependency: twinkle-kit · extras: [server] [client] [megatron] [eval]'),
        server=('twinkle-server', 'Multi-tenant training and sampling service',
                'Ray Serve · runs on machines with GPUs'),
        client=('twinkle-client', 'Python SDK and CLI for remote training', 'no local GPU required'),
        kit=('twinkle-kit', 'Training / inference / agentic component library',
             'infra · sampler · template · storage · strategy'),
        base_dep='base dependency',
        extras_server='extras [server]',
        extras_client='extras [client]',
        no_dep='independent of ms-swift',
        legend_dep='pip dependency; arrow → dependency',
        legend_no='No reverse dependency: neither server nor client depends on ms-swift',
        legend2_x=460,
    ),
}

# 一行三张同宽卡片的横坐标：ms-swift 与 twinkle-kit 居中，server / client 分列两侧。
SWIFT_BOX, KIT_BOX = (260, 90, 480, 90), (260, 420, 480, 90)
SERVER_BOX, CLIENT_BOX = (100, 250, 320, 100), (580, 250, 320, 100)


def text(x, y, value, cls, extra=''):
    return f'<text class="{cls}" x="{x}" y="{y}"{extra}>{escape(value)}</text>'


def box(x, y, w, h, cls, title, *lines):
    out = f'<rect class="box {cls}" x="{x}" y="{y}" width="{w}" height="{h}" rx="10"/>' if cls \
        else f'<rect class="box" x="{x}" y="{y}" width="{w}" height="{h}" rx="10"/>'
    out += text(x + 20, y + 32, title, 'hd')
    for i, line in enumerate(lines):
        out += text(x + 20, y + 58 + 22 * i, line, 'p' if i == 0 else 's')
    return out


def cross(x, y, r=11):
    return (f'<g transform="translate({x} {y})"><circle r="{r}" fill="#fff" stroke="{RED}" stroke-width="2"/>'
            f'<path d="M-5 -5L5 5M-5 5L5 -5" stroke="{RED}" stroke-width="2.2"/></g>')


def svg(lang):
    L = T[lang]
    # 第二条图例的横坐标可按语言右移，给较长的英文第一条图例让位。
    l2 = L.get('legend2_x', 320)
    p = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 55 1000 545" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(L["title"])}</title><desc id="desc">{escape(L["desc"])}</desc>',
        '<defs>',
        '<marker id="b" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8" '
        f'fill="{BLUE}"/></marker>',
        '<filter id="sh" x="-5%" y="-5%" width="110%" height="115%"><feDropShadow dx="0" dy="2" stdDeviation="3" '
        'flood-color="#20354e" flood-opacity="0.1"/></filter>',
        f'<style>\ntext{{font-family:{L["font"]};fill:#20354e}}\n'
        '.band{fill:#f7fafc;stroke:#e3ebf3}\n.lbl{fill:#6b7f94;font-size:15px}\n'
        '.box{fill:#edf4fb;stroke:#9bb7d0;filter:url(#sh)}\n.top{fill:#e6effa;stroke:#7fa3c9}\n.kit{fill:#eaf6f1;str'
        'oke:#8fc3ae}\n'
        '.hd{font-size:20px;font-weight:600}\n.p{font-size:14px}.s{font-size:12.5px;fill:#4a5d70}\n'
        f'.c{{fill:none;stroke:{BLUE};stroke-width:2;marker-end:url(#b)}}\n'
        f'.n{{fill:none;stroke:{RED};stroke-width:2;stroke-dasharray:6 5}}\n'
        f'.a{{font-size:13px;fill:{BLUE}}}.x{{font-size:13px;fill:{RED}}}\n</style></defs>',
        '<rect width="1000" height="600" rx="16" fill="#fff"/>',
        # 三条横带：业务编排层、服务与 SDK 层、通用组件层。
        '<rect class="band" x="20" y="70" width="960" height="130" rx="12"/>' + text(35, 95, L['band_top'], 'lbl'),
        box(*SWIFT_BOX, 'top', *L['swift']),
        '<rect class="band" x="20" y="225" width="960" height="150" rx="12"/>' + text(35, 247, L['band_mid'], 'lbl'),
        box(*SERVER_BOX, '', *L['server']),
        box(*CLIENT_BOX, '', *L['client']),
        '<rect class="band" x="20" y="400" width="960" height="130" rx="12"/>' + text(35, 425, L['band_kit'], 'lbl'),
        box(*KIT_BOX, 'kit', *L['kit']),
        # 依赖箭头：ms-swift 直依赖 twinkle-kit，并经 extras 依赖 server / client；后两者再落到 twinkle-kit。
        '<path class="c" d="M500 180V420"/>' + text(500, 214, L['base_dep'], 'a', ' text-anchor="middle"'),
        '<path class="c" d="M300 180L262 248"/>' + text(312, 226, L['extras_server'], 'a'),
        '<path class="c" d="M700 180L738 248"/>' + text(688, 226, L['extras_client'], 'a', ' text-anchor="end"'),
        '<path class="c" d="M262 350L300 418"/>',
        '<path class="c" d="M738 350L700 418"/>',
        # 不存在的反向依赖：server / client 不依赖 ms-swift。
        '<path class="n" d="M160 250V140H258"/><path class="n" d="M840 250V140H742"/>',
        cross(160, 195),
        cross(840, 195),
        text(145, 200, L['no_dep'], 'x', ' text-anchor="end"'),
        text(825, 200, L['no_dep'], 'x', ' text-anchor="end"'),
        # 图例。
        '<path class="c" d="M40 565H90"/>' + text(100, 570, L['legend_dep'], 's'),
        f'<path class="n" d="M{l2} 565H{l2 + 50}"/><g transform="translate({l2 + 25} 565)"><circle r="9" fill="#fff" '
        f'stroke="{RED}" stroke-width="2"/>'
        f'<path d="M-4 -4L4 4M-4 4L4 -4" stroke="{RED}" stroke-width="2"/></g>'
        + text(l2 + 65, 570, L['legend_no'], 's'),
        '</svg>'
    ]
    return '\n\n'.join(p) + '\n'


def main():
    for lang in ('zh', 'en'):
        out = ASSETS / f'package-dependencies.{lang}.svg'
        out.write_text(svg(lang))
        print(f'SVG_READY {out}', flush=True)


if __name__ == '__main__':
    main()
