"""生成 server-client 文档与首页共用的 twinkle-server 架构图（zh / en 两版）。

三栏固定：客户端、Gateway、计算应用（Ray Serve）。两种语言共用同一套坐标，
文案放在 T[lang]；卡片宽度有限，每行文字要控制在一行内，不要塞长句。
只生成文档资源，不启动服务。
"""
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'docs/v5/assets'

W, H = 1280, 820
BLUE, PURPLE, GREEN, GRAY = '#3b6fd8', '#6d5bd0', '#1f9d74', '#6b7f99'

T = {
    'zh':
    dict(
        font='system-ui,-apple-system,"Segoe UI","PingFang SC","Noto Sans CJK SC","Microsoft YaHei",sans-serif',
        title='twinkle-server 远程训练架构',
        desc=
        ('客户端在 CPU 进程运行 swift recipe 或 twinkle_client，经 HTTP 把控制请求发给 gateway；gateway 负责认证，限流，会话与模型句柄，future 与 server '
         'state，再转发给 model，sampler，processor 三个计算应用。采样 token，logprobs 与训练指标作为 future 结果回到客户端，checkpoint 以 twinkle 协议 '
         'URI 引用，model 应用向 sampler 应用同步权重。'),
        h1='twinkle-server：远程训练的服务端架构',
        sub='客户端只运行算法与数据；权重，优化器与采样引擎常驻服务端。控制请求与结果都经 gateway，checkpoint 以 twinkle:// URI 引用。',
        client='客户端（CPU 进程）',
        gateway='Gateway（/api/v1）',
        compute='计算应用（Ray Serve：GPU / CPU worker）',
        # (标题, 副标题) 列表，宽度 240 / 260 的卡片各一行。
        client_cards=[
            ('swift CLI / Python', '--mode remote：recipe 与训练循环'),
            ('twinkle_client', 'HTTP 客户端，不加载基础权重'),
            ('OpenAI 客户端 / Tinker SDK', '兼容入口，走同一个 gateway'),
            ('数据 / tokenizer', '输入在客户端编码后提交'),
            ('日志，指标，checkpoint URI', 'twinkle:// 引用，不是本地路径'),
        ],
        gateway_cards=[
            ('认证与限流', 'API key 中间件；rps / tps 配额'),
            ('Session / Model 句柄', 'SessionManager，ModelManager 路由'),
            ('Future 异步结果', 'FutureManager：提交后轮询'),
            ('协议 handler', 'twinkle / tinker / OpenAI bridge'),
            ('ServerState', 'memory 或 redis 后端'),
        ],
        # 计算应用卡片：(x, y, w, h, 标题, [行...])，行数决定高度。
        compute_cards=[
            (780, 196, 210, 150, 'Model app',
             ['transformers / megatron', '多 LoRA（max_loras）常驻', 'forward / optimizer step', 'TaskQueue：排队与并发准入']),
            (1010, 196, 210, 150, 'Sampler app',
             ['vLLM / SGLang 引擎', 'enable_lora：按 adapter 采样', '返回 token 与 logprobs', '采样会话与并发控制']),
            (780, 376, 210, 96, 'Processor app（CPU）', ['tokenize / encode', '模板与多模态预处理']),
            (1010, 376, 210, 96, 'Checkpoint 管理', ['训练运行与 checkpoint 记录', '返回 twinkle:// URI']),
            (780, 502, 440, 96, '任务执行与结果',
             ['每个请求进入 TaskQueue 排队，执行完成后结果写入 future', '客户端轮询 future 取回 token，logprobs 与训练指标']),
        ],
        ops_title='Telemetry（OTLP）· 资源分配 · 副本注册 · ServerLauncher',
        ops_sub='对应配置：examples/v5/server/server_config.yaml',
        http='HTTP',
        http_sub='控制请求',
        future='future',
        future_sub='结果轮询',
        forward='内部转发',
        sync='权重 / adapter 同步',
        save_load='保存 / 加载',
        legend=('控制请求（HTTP / JSON）', '结果与数据', '权重同步 / checkpoint 引用'),
        tenant='多租户：session 标识调用方 · max_loras 限制 adapter 容量',
    ),
    'en':
    dict(
        font='system-ui,-apple-system,"Segoe UI",sans-serif',
        title='twinkle-server remote training architecture',
        desc=(
            'The client runs swift recipes or twinkle_client in a CPU process and sends control requests over HTTP to '
            'the gateway. The gateway handles authentication, rate limits, sessions and model handles, futures and '
            'server state, then forwards to the model, sampler and processor applications. Sampled tokens, logprobs '
            'and training metrics return to the client as future results, checkpoints are referenced by twinkle URIs, '
            'and the model application synchronises weights to the sampler application.'),
        h1='twinkle-server: server-side architecture for remote training',
        sub=('The client only runs algorithms and data; weights, optimizers and sampling engines stay on the server. '
             'Requests and results go through the gateway.'),
        client='Client (CPU process)',
        gateway='Gateway (/api/v1)',
        compute='Compute applications (Ray Serve: GPU / CPU workers)',
        client_cards=[
            ('swift CLI / Python', '--mode remote: training loop'),
            ('twinkle_client', 'HTTP client, no base weights loaded'),
            ('OpenAI client / Tinker SDK', 'Compatible entry points, same gateway'),
            ('Data / tokenizer', 'Inputs encoded on the client'),
            ('Logs, metrics, checkpoint URIs', 'twinkle:// references, not local paths'),
        ],
        gateway_cards=[
            ('Authentication and rate limits', 'API key middleware; rps / tps quotas'),
            ('Session / Model handles', 'SessionManager, ModelManager routing'),
            ('Future asynchronous results', 'FutureManager: submit, then poll'),
            ('Protocol handlers', 'twinkle / tinker / OpenAI bridge'),
            ('ServerState', 'memory or redis backend'),
        ],
        compute_cards=[
            (780, 196, 210, 150, 'Model app', [
                'transformers / megatron', 'Resident LoRAs (max_loras)', 'forward / optimizer step',
                'TaskQueue: admission control'
            ]),
            (1010, 196, 210, 150, 'Sampler app', [
                'vLLM / SGLang engines', 'enable_lora: sample per adapter', 'Return tokens and logprobs',
                'Sampling sessions and limits'
            ]),
            (780, 376, 210, 96, 'Processor app (CPU)', ['tokenize / encode', 'Multimodal preprocessing']),
            (1010, 376, 210, 96, 'Checkpoint management', ['Run and checkpoint records', 'Returns twinkle:// URIs']),
            (780, 502, 440, 96, 'Task execution and results', [
                'Each request enters the TaskQueue; results go to a future',
                'The client polls the future for tokens, logprobs and training metrics'
            ]),
        ],
        ops_title='Telemetry (OTLP) · Resource allocation · ServerLauncher',
        ops_sub='Configuration: examples/v5/server/server_config.yaml',
        http='HTTP',
        http_sub='control requests',
        future='future',
        future_sub='result polling',
        forward='internal forward',
        sync='weight / adapter sync',
        save_load='save / load',
        legend=('Control requests (HTTP / JSON)', 'Results and data', 'Weight sync / checkpoint references'),
        tenant='Multi-tenant: session = caller · max_loras = adapter capacity',
    ),
}

STYLE = ('text{font-family:%(font)s;fill:#1e2f47}\n'
         '.t{font-size:26px;font-weight:700}.st{font-size:14px;fill:#5b6f88}'
         '.h{font-size:16px;font-weight:700;fill:#fff}.ct{font-size:15px;font-weight:700}'
         '.cs{font-size:12.5px;fill:#5b6f88}.cl{font-size:13px;font-weight:600}.cm{font-size:12.5px}'
         '.sm{font-size:12px;fill:#5b6f88}\n'
         '.zone{fill:#fff;stroke:#d7e0ea;stroke-width:1.5;filter:url(#shadow)}'
         '.card{fill:#f4f7fb;stroke:#dfe7f0;stroke-width:1.2}.cardg{fill:#f2faf7;stroke:#cfe8df;stroke-width:1.2}\n'
         '.c{fill:none;stroke:#3b6fd8;stroke-width:2.2;marker-end:url(#b)}'
         '.r{fill:none;stroke:#1f9d74;stroke-width:2.2;marker-end:url(#g)}'
         '.s{fill:none;stroke:#6b7f99;stroke-width:2;stroke-dasharray:6 5;marker-end:url(#k)}\n')


def text(x, y, value, cls, extra=''):
    return f'<text class="{cls}" x="{x}" y="{y}"{extra}>{escape(value)}</text>'


def zone(x, w, color, title, tx):
    # 标题条：圆角矩形上半部填色，下沿用直角矩形补齐。
    return (f'<rect class="zone" x="{x}" y="120" width="{w}" height="560" rx="18"/>'
            f'<rect x="{x}" y="120" width="{w}" height="44" rx="18" fill="{color}"/>'
            f'<rect x="{x}" y="146" width="{w}" height="18" fill="{color}"/>' + text(tx, 148, title, 'h'))


def svg(lang):
    L = T[lang]
    p = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(L["title"])}</title>', f'<desc id="desc">{escape(L["desc"])}</desc>', '<defs>',
        ('<linearGradient id="bg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fbfdff"/><stop offset="1" '
         'stop-color="#eef3f9"/></linearGradient>'),
        ('<filter id="shadow" x="-10%" y="-10%" width="120%" height="130%"><feDropShadow dx="0" dy="3" '
         'stdDeviation="6" flood-color="#1d3557" flood-opacity="0.10"/></filter>'),
        ('<marker id="b" markerWidth="10" markerHeight="10" refX="8" refY="4" orient="auto"><path d="M0 0L8 4L0 8Z" '
         f'fill="{BLUE}"/></marker>'),
        ('<marker id="g" markerWidth="10" markerHeight="10" refX="8" refY="4" orient="auto"><path d="M0 0L8 4L0 8Z" '
         f'fill="{GREEN}"/></marker>'),
        ('<marker id="k" markerWidth="10" markerHeight="10" refX="8" refY="4" orient="auto"><path d="M0 0L8 4L0 8Z" '
         f'fill="{GRAY}"/></marker>'), f'<style>{STYLE % dict(font=L["font"])}</style>', '</defs>',
        f'<rect width="{W}" height="{H}" rx="18" fill="url(#bg)"/>',
        text(48, 54, L['h1'], 't'),
        text(48, 82, L['sub'], 'st')
    ]
    # 客户端与 Gateway：五张等高卡片，自上而下。
    for x, color, title, cards in ((40, BLUE, L['client'], L['client_cards']), (400, PURPLE, L['gateway'],
                                                                                L['gateway_cards'])):
        p.append(zone(x, 280 if x == 40 else 300, color, title, x + 20))
        for i, (title_, sub) in enumerate(cards):
            y = 196 + i * 100
            w = 240 if x == 40 else 260
            p.append(f'<rect class="card" x="{x + 20}" y="{y}" width="{w}" height="84" rx="10"/>'
                     + text(x + 36, y + 28, title_, 'ct') + text(x + 36, y + 54, sub, 'cs'))
    p.append(zone(760, 480, GREEN, L['compute'], 780))
    for x, y, w, h, title_, lines in L['compute_cards']:
        p.append(f'<rect class="cardg" x="{x}" y="{y}" width="{w}" height="{h}" rx="10"/>'
                 + text(x + 16, y + 26, title_, 'ct'))
        p += [text(x + 16, y + 50 + 24 * i, line, 'cm') for i, line in enumerate(lines)]
    # 运维与配置说明卡片；两行都要控制在 440 宽内。
    p.append('<rect class="card" x="780" y="626" width="440" height="54" rx="10"/>'
             + text(796, 649, L['ops_title'], 'cm') + text(796, 669, L['ops_sub'], 'sm'))
    # 数据流：控制请求、future 轮询、内部转发、权重同步与 checkpoint 读写。
    p += [
        '<path class="c" d="M320 300H400"/>',
        text(326, 292, L['http'], 'cl', f' fill="{BLUE}"'),
        text(326, 318, L['http_sub'], 'sm'), '<path class="r" d="M400 376H320"/>',
        text(326, 368, L['future'], 'cl', f' fill="{GREEN}"'),
        text(326, 394, L['future_sub'], 'sm'), '<path class="c" d="M700 300H760"/>',
        text(706, 292, L['forward'],
             'sm'), '<path class="c" d="M700 424H730V600H760"/>', '<path class="s" d="M885 196V180H1115V196"/>',
        text(920, 176, L['sync'], 'sm', f' fill="{GRAY}"'), '<path class="s" d="M990 320H1010"/>',
        '<path class="s" d="M960 346V366H1010"/>',
        text(826, 360, L['save_load'], 'sm', f' fill="{GRAY}"')
    ]
    # 图例与多租户说明。
    p.append('<rect x="40" y="748" width="1200" height="48" rx="12" fill="#fff" stroke="#e1e8f0"/>')
    for i, (cls, x1) in enumerate((('c', 64), ('r', 344), ('s', 552))):
        p += [f'<path class="{cls}" d="M{x1} 772H{x1 + 48}"/>', text(x1 + 58, 777, L['legend'][i], 'cm')]
    p.append(text(860, 777, L['tenant'], 'sm'))
    p.append('</svg>')
    return '\n'.join(p) + '\n'


def main():
    for lang in ('zh', 'en'):
        out = ASSETS / f'twinkle-server.{lang}.svg'
        out.write_text(svg(lang))
        print(f'SVG_READY {out}', flush=True)


if __name__ == '__main__':
    main()
