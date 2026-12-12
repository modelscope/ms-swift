# Copyright (c) ModelScope Contributors. All rights reserved.
"""Device-group planning: the graph's GPU components onto the resource cards (no twinkle import).

Every GPU component owns one disjoint card segment in graph order; ``gpu_ids`` wins over
``gpu_count``; conflicts fail loudly. Groups exist only at twinkle.initialize time, so the
whole graph's demand is planned before the first component builds.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Tuple

from .graph import Graph, GraphValidationError

#: The CPU group the numeric components' ``remote_group`` names.
NUMERIC_GROUP = 'webui_numeric'

_GROUP_NAME = re.compile(r'[^0-9a-zA-Z_]')
_TP_TOKEN = re.compile(r'([a-z]+)(\d*)')


@dataclass(frozen=True)
class GroupSpec:
    """One planned device group: name, rank positions, GPUs per rank."""
    name: str
    ranks: Tuple[int, ...]
    gpus_per_worker: int = 1


@dataclass(frozen=True)
class DevicePlan:
    """The graph's whole placement: groups plus the per-node group names."""
    groups: Tuple[GroupSpec, ...]
    remote_groups: Dict[str, str]
    cards: Dict[str, Tuple[int, ...]]
    nproc_per_node: int

    def signature(self) -> str:
        """A stable fingerprint: any change here needs a session rebuild."""
        import json
        return json.dumps(
            {
                'nproc': self.nproc_per_node,
                'groups': [[group.name, list(group.ranks), group.gpus_per_worker] for group in self.groups]
            },
            sort_keys=True)


def group_name(node_id: str) -> str:
    """The DeviceGroup name for a node: its id made group-safe."""
    return _GROUP_NAME.sub('_', node_id)


#: The native DeviceMesh grammar's separators (``device_mesh._SPEC_SEPARATORS``).
_SPEC_SEPARATORS = '_-,. \t'


def engine_layout(spec: str, cards: int) -> Tuple[int, int]:
    """``(gpus_per_worker, replicas)`` of an engine node off its ``parallel_spec``.

    Reads the ``tp`` / ``pp`` / ``dp`` tokens of the native DeviceMesh grammar: one engine worker
    spans tp*pp cards and ``dp`` is the replica count. No spec, or one naming no width, is one
    engine with tp = every card. A layout that does not tile the node's cards is refused: the group
    is planned here and the component builds its mesh from the same pair.
    """
    text = str(spec or '').strip().lower()
    width, replicas = None, None
    while text:
        if text[0] in _SPEC_SEPARATORS:
            text = text[1:]
            continue
        match = _TP_TOKEN.match(text)
        if match is None or not match.group(1):
            raise GraphValidationError(f'parallel_spec: 无法解析 {spec!r}')
        key, digits = match.group(1), match.group(2)
        if key in ('tp', 'pp', 'dp'):
            if not digits or int(digits) < 1:
                raise GraphValidationError(f'parallel_spec: {key} 需要正整数，得到 {spec!r}')
            if key == 'dp':
                replicas = int(digits)
            else:
                width = (width or 1) * int(digits)
        text = text[match.end():]
    width = width or 1
    replicas = replicas or cards // width
    if width * replicas != cards:
        raise GraphValidationError(f'parallel_spec: {spec!r} 为 {replicas} 个 tp*pp={width} 的引擎（共 '
                                   f'{width * replicas} 张卡），但节点只占 {cards} 张；请让规格铺满全部占卡')
    return width, replicas


def plan_device_groups(graph: Graph) -> DevicePlan:
    """Plan every GPU component's disjoint card segment, in graph order."""
    if graph.resource.mode == 'remote':
        # mode='remote': engines are served objects on the twinkle-server; no local card is owned.
        # The plan stays the CPU-only runtime the session boots.
        return DevicePlan((), {}, {}, 1)
    slot_count, slot_of_card = _slots(graph)
    gpu_nodes = [node for node in graph.nodes if _declares_gpu(graph, node.id)]
    remote_groups: Dict[str, str] = {}
    cards: Dict[str, Tuple[int, ...]] = {}
    names: Dict[str, str] = {}
    owner: Dict[int, str] = {}
    free = list(range(slot_count))
    for node in gpu_nodes:
        name = group_name(node.id)
        if name in names:
            raise GraphValidationError(f'节点 {node.id!r} 与 {names[name]!r} 的组名同为 {name!r}；重命名其中一个')
        ids = list(node.params.get('gpu_ids') or [])
        count = int(node.params.get('gpu_count') or 1)
        if ids:
            if count != 1 and count != len(ids):
                raise GraphValidationError(f'{node.id}: gpu_ids 与 gpu_count 同时设置是构造错误；'
                                           '卡列表优先，请只保留其一')
            segment = []
            for card in ids:
                if card not in slot_of_card:
                    raise GraphValidationError(f'{node.id}.gpu_ids: 卡 {card} 不在资源页分配的卡内 '
                                               f'{sorted(slot_of_card)}')
                slot = slot_of_card[card]
                if slot in owner:
                    raise GraphValidationError(f'卡 {card}（槽位 {slot}）同时被 {owner[slot]!r} 与 {node.id!r} 声明')
                owner[slot] = node.id
                segment.append(slot)
                free.remove(slot)
        else:
            if count < 1:
                raise GraphValidationError(f'{node.id}.gpu_count: 需要 >= 1 的占卡数')
            if count > len(free):
                raise GraphValidationError(f'{node.id}: 需要再占 {count} 张卡，但资源页仅剩 {len(free)} 张空闲'
                                           f'（共 {slot_count} 张）；请扩大分配或调低占卡数')
            segment = free[:count]
            free = free[count:]
            owner.update({slot: node.id for slot in segment})
        names[name] = node.id
        remote_groups[node.id] = name
        cards[node.id] = tuple(segment)
    groups = []
    for node in gpu_nodes:
        segment = cards[node.id]
        width = 1
        if graph.descriptor(node.id).type == 'sampler':
            width, _ = engine_layout(str(node.params.get('parallel_spec') or ''), len(segment))
        groups.append(GroupSpec(group_name(node.id), tuple(segment), width))
    # nproc_per_node is the GPU bundle's reserved size: reserve what the GPU groups actually take
    # (not the page's full card count) so a co-located deploy fits; GPU-free graphs keep slot_count.
    gpu_ranks = sum(len(segment) for segment in cards.values())
    return DevicePlan(tuple(groups), remote_groups, cards, gpu_ranks or slot_count)


def _slots(graph: Graph) -> Tuple[int, Dict[int, int]]:
    """The session's card slots: local cards are physical ids mapped to slot
    positions; cluster cards are already positions over the announced count."""
    resource = graph.resource
    if resource.mode == 'cluster':
        if resource.cluster_gpus < 1:
            raise GraphValidationError('resource.cluster_gpus: 集群卡数必须是正整数')
        return resource.cluster_gpus, {slot: slot for slot in range(resource.cluster_gpus)}
    if not resource.cards:
        raise GraphValidationError('resource: 本机模式未选择任何卡 -- 在资源页选择卡；空分配意味着没有 GPU')
    ordered = sorted(resource.cards)
    return len(ordered), {card: slot for slot, card in enumerate(ordered)}


def _declares_gpu(graph: Graph, node_id: str) -> bool:
    return any(param.name == 'gpu_count' for param in graph.descriptor(node_id).params)
