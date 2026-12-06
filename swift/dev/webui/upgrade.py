# Copyright (c) ModelScope Contributors. All rights reserved.
"""One-shot service entry for old-graph upgrades: stdin takes a canvas declaration JSON, stdout returns
the full GraphUpgrade.preview result. Upgrades expand on a copy only; while choices remain,
``can_confirm=False`` and the page blocks run/autosave."""
from __future__ import annotations

import json
import sys


def run(payload: dict) -> dict:
    from .graph import GraphUpgrade

    graph = payload.get('graph')
    if not isinstance(graph, dict) or not isinstance(graph.get('nodes'), list):
        return {'error': '升级需要画布声明（graph.nodes 数组）'}
    selections = payload.get('selections')
    if selections is None and isinstance(payload.get('selections_json'), str):
        # The declaration must round-trip serialization: the frontend may pass user selections as a JSON string.
        try:
            selections = json.loads(payload['selections_json'])
        except ValueError:
            return {'error': 'selections_json 不是合法 JSON'}
    try:
        return GraphUpgrade(graph).preview(selections if isinstance(selections, dict) else None)
    except (KeyError, TypeError, ValueError) as exc:
        return {'error': f'旧声明无法确定迁移：{exc}'}


def main() -> None:
    try:
        payload = json.load(sys.stdin)
    except ValueError:
        json.dump({'error': 'stdin 不是合法 JSON'}, sys.stdout, ensure_ascii=False)
        return
    json.dump(run(payload), sys.stdout, ensure_ascii=False)


if __name__ == '__main__':
    main()
