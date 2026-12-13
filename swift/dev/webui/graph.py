# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import copy
import json
import pprint
import uuid
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .descriptor import KIND_CATEGORIES, KIND_CATEGORY_FLOW, ComponentDescriptor, PortSpec
from .registry import REGISTRY, REGISTRY_VERSION
from .schema import CHANNEL_SCHEMAS


class GraphValidationError(ValueError):
    pass


@dataclass(frozen=True)
class NodeSpec:
    id: str
    type: str
    params: Dict[str, Any] = field(default_factory=dict)
    code: str = ''


@dataclass(frozen=True)
class EdgeSpec:
    id: str
    source: str
    source_port: str
    target: str
    target_port: str
    slot: str = ''


@dataclass(frozen=True)
class FrameSpec:
    members: Tuple[str, ...]
    feedback: Tuple[str, ...] = ()
    budget_owner: str = ''
    name: str = ''
    sources: Tuple[str, ...] = ()
    consumers: Tuple[str, ...] = ()
    id: str = ''


@dataclass(frozen=True)
class ResourceSpec:
    """The canvas-level GPU allocation the resource page edits.

    ``local`` picks explicit card ids; ``cluster`` names a ray address plus total GPU count;
    ``remote`` names a twinkle-server endpoint (no local card planned). An empty local spec
    means no GPU allocated -- GPU components fail loudly at DeviceGroup planning.
    """
    mode: str = 'local'
    cards: Tuple[int, ...] = ()
    cluster_address: str = ''
    cluster_gpus: int = 0
    server_url: str = ''
    server_api_key: str = ''


class Graph:

    def __init__(self,
                 nodes: List[NodeSpec],
                 edges: List[EdgeSpec],
                 frames: Optional[List[FrameSpec]] = None,
                 *,
                 workflow_id: str = '',
                 resource: Optional[ResourceSpec] = None):
        self.workflow_id = workflow_id or uuid.uuid4().hex
        self.nodes = copy.deepcopy(list(nodes))
        self.edges = list(edges)
        self.frames = list(frames or [])
        self.resource = resource or ResourceSpec()
        if not self.nodes:
            raise GraphValidationError('nodes: 图不能为空')
        if len(self.nodes) > 4096 or len(self.edges) > 32768:
            raise GraphValidationError('图超过声明规模限制（4096 节点/32768 边）')
        self._nodes = {}
        self._descriptors = {}
        self._edges_by_id = {}
        self._output_cache = {}
        for node in self.nodes:
            self._identity(node.id, 'node.id')
            if node.id in self._nodes:
                raise GraphValidationError(f'重复 node.id {node.id!r}')
            self._nodes[node.id] = node
        for edge in self.edges:
            self._identity(edge.id, 'edge.id')
            if edge.id in self._edges_by_id:
                raise GraphValidationError(f'重复 edge.id {edge.id!r}')
            self._edges_by_id[edge.id] = edge
        self._feedback_edge_ids = {edge_id for frame in self.frames for edge_id in frame.feedback}
        self._frame_of: Dict[str, str] = {}
        for frame in self.frames:
            for member in frame.members:
                self._frame_of[member] = frame.id
        #: (node_id, port_key) -> (source_id, source_port): scope resolution; connected means shared,
        #: passed along non-feedback edges; only Resource output ports are scope variables.
        self._scope_resolution: Dict[Tuple[str, str], Tuple[str, str]] = {}
        self._validate_nodes()
        self._validate_edges()
        # Cross-frame legality runs BEFORE scope resolution so an illegal cross-frame CTRL edge
        # is named as such, not as incidental scope ambiguity.
        self._validate_cross_frame()
        self._validate_inputs()
        self._validate_frames()
        # Group-width consistency (num_generations of upstream and consumer nodes in one frame) runs
        # right after frame checks: mismatch is rejected by name, not left to blow up at estimation.
        self._validate_group_width()
        self._validate_paired_micro_batch()
        self._validate_temperature()
        self._ordered = self._order()
        self._validate_feedback()

    @staticmethod
    def _identity(value: Any, location: str) -> str:
        if type(value) is not str or not value or not value.strip():
            raise GraphValidationError(f'{location}: 需要非空字符串身份')
        return value

    @staticmethod
    def _mapping(value: Any, location: str, allowed: Set[str]) -> dict:
        if type(value) is not dict:
            raise GraphValidationError(f'{location}: 需要 object')
        unknown = set(value) - allowed
        if unknown:
            raise GraphValidationError(f'{location}: 未声明字段 {sorted(unknown)}')
        return value

    @staticmethod
    def _list(value: Any, location: str) -> list:
        if type(value) is not list:
            raise GraphValidationError(f'{location}: 需要 list')
        return value

    @classmethod
    def from_declaration(cls, raw: Dict[str, Any]) -> 'Graph':
        raw = cls._mapping(raw, 'graph', {'version', 'workflow_id', 'nodes', 'edges', 'frames', 'resource'})
        if type(raw.get('version')) is not int or raw['version'] != REGISTRY_VERSION:
            raise GraphValidationError(f'version: 仅运行 v{REGISTRY_VERSION}；旧图必须显式升级并确认，原声明不会修改')
        workflow_id = cls._identity(raw.get('workflow_id'), 'workflow_id')
        nodes = []
        for index, value in enumerate(cls._list(raw.get('nodes'), 'nodes')):
            value = cls._mapping(value, f'nodes[{index}]', {'id', 'type', 'params', 'code'})
            params = value.get('params', {})
            if type(params) is not dict or any(type(key) is not str for key in params):
                raise GraphValidationError(f'nodes[{index}].params: 需要字符串键的 object')
            code = value.get('code', '')
            if type(code) is not str:
                raise GraphValidationError(f'nodes[{index}].code: 需要字符串，代码空白原样保留')
            nodes.append(
                NodeSpec(
                    cls._identity(value.get('id'), f'nodes[{index}].id'),
                    cls._identity(value.get('type'), f'nodes[{index}].type'), params, code))
        edges = []
        for index, value in enumerate(cls._list(raw.get('edges', []), 'edges')):
            value = cls._mapping(value, f'edges[{index}]',
                                 {'id', 'source', 'source_port', 'target', 'target_port', 'slot'})
            fields = [
                cls._identity(value.get(key), f'edges[{index}].{key}')
                for key in ('id', 'source', 'source_port', 'target', 'target_port')
            ]
            slot = value.get('slot', '')
            if type(slot) is not str:
                raise GraphValidationError(f'edges[{index}].slot: 需要字符串')
            edges.append(EdgeSpec(*fields, slot))
        frames = []
        for index, value in enumerate(cls._list(raw.get('frames', []), 'frames')):
            value = cls._mapping(value, f'frames[{index}]',
                                 {'id', 'name', 'members', 'feedback', 'budget_owner', 'sources', 'consumers'})
            collections = {}
            for key in ('members', 'feedback', 'sources', 'consumers'):
                collections[key] = tuple(
                    cls._identity(item, f'frames[{index}].{key}')
                    for item in cls._list(value.get(key, []), f'frames[{index}].{key}'))
            name = value.get('name', '')
            owner = value.get('budget_owner', '')
            if type(name) is not str or type(owner) is not str:
                raise GraphValidationError(f'frames[{index}]: name/budget_owner 需要字符串')
            frames.append(
                FrameSpec(
                    **collections,
                    budget_owner=owner,
                    name=name,
                    id=cls._identity(value.get('id'), f'frames[{index}].id')))
        resource = cls._parse_resource(raw.get('resource'))
        return cls(nodes, edges, frames, workflow_id=workflow_id, resource=resource)

    @staticmethod
    def _parse_resource(value: Any) -> ResourceSpec:
        """The resource page's allocation; absent means no GPU allocated."""
        if value is None:
            return ResourceSpec()
        Graph._mapping(value, 'resource',
                       {'mode', 'cards', 'cluster_address', 'cluster_gpus', 'server_url', 'server_api_key'})
        mode = value.get('mode', 'local')
        if mode not in ('local', 'cluster', 'remote'):
            raise GraphValidationError('resource.mode: 需要 local、cluster 或 remote')
        if mode == 'cluster':
            address = value.get('cluster_address', '')
            gpus = value.get('cluster_gpus', 0)
            if not isinstance(address, str) or not address:
                raise GraphValidationError('resource.cluster_address: 集群模式必须给出地址')
            if type(gpus) is not int or gpus < 1:
                raise GraphValidationError('resource.cluster_gpus: 集群卡数必须是正整数')
            return ResourceSpec(mode='cluster', cluster_address=address, cluster_gpus=gpus)
        if mode == 'remote':
            server_url = value.get('server_url', '')
            api_key = value.get('server_api_key', '')
            if not isinstance(server_url, str) or not server_url.strip():
                raise GraphValidationError('resource.server_url: remote 模式必须给出 twinkle-server 地址')
            if not isinstance(api_key, str):
                raise GraphValidationError('resource.server_api_key: 必须是字符串（可留空 = 无鉴权）')
            return ResourceSpec(mode='remote', server_url=server_url.strip(), server_api_key=api_key)
        cards = value.get('cards', [])
        if type(cards) is not list or any(type(card) is not int or card < 0 for card in cards):
            raise GraphValidationError('resource.cards: 需要非负整数卡编号列表')
        if len(set(cards)) != len(cards):
            raise GraphValidationError('resource.cards: 卡编号不得重复')
        return ResourceSpec(mode='local', cards=tuple(cards))

    def node(self, node_id: str) -> NodeSpec:
        try:
            return self._nodes[node_id]
        except KeyError:
            raise GraphValidationError(f'未知节点 {node_id!r}') from None

    def descriptor(self, node_id: str) -> ComponentDescriptor:
        self.node(node_id)
        return self._descriptors[node_id]

    def incoming(self, node_id: str) -> List[EdgeSpec]:
        return [edge for edge in self.edges if edge.target == node_id]

    def outgoing(self, node_id: str) -> List[EdgeSpec]:
        return [edge for edge in self.edges if edge.source == node_id]

    def inputs_of(self, node_id: str, *, feedback: bool = False) -> Dict[str, Any]:
        """Keep full edge identity; many order equals edge declaration order."""
        result = {}
        for edge in self.incoming(node_id):
            if self._is_feedback(edge) and not feedback:
                continue
            port = self.descriptor(node_id).port(edge.target_port, 'in')
            if port.many:
                result.setdefault(port.key, []).append(edge)
            else:
                if port.key in result:
                    raise GraphValidationError(f'{node_id}.{port.key}: 单输入不能连接多条边')
                result[port.key] = edge
        return result

    def output_ports(self, node_id: str, trail: Tuple[str, ...] = ()) -> Tuple[PortSpec, ...]:
        if node_id in self._output_cache:
            return self._output_cache[node_id]
        if node_id in trail or len(trail) > 128:
            raise GraphValidationError(f'{node_id}: 动态输出推导存在环或超过深度限制')
        node = self.node(node_id)
        descriptor = self.descriptor(node_id)
        result = []
        for port in descriptor.output_ports(node.params):
            if port.profile_param:
                result.append(replace(port, profiles=(node.params[port.profile_param], )))
            elif port.mirror_input:
                incoming = [edge for edge in self.incoming(node_id) if edge.target_port == port.mirror_input]
                if not incoming:
                    continue
                sources = [(edge, self.output_port(edge.source, edge.source_port, (*trail, node_id)))
                           for edge in incoming]
                # Numeric combine has a single output; select keeps one output per named input.
                if port.key == 'out':
                    kinds = {(source.kind, source.profiles) for _edge, source in sources}
                    if len(kinds) != 1:
                        raise GraphValidationError(f'{node_id}.{port.key}: 组合输入 kind/profile 必须一致')
                    source = sources[0][1]
                    result.append(replace(port, kind=source.kind, profiles=source.profiles))
                else:
                    many = descriptor.port(port.mirror_input, 'in').many
                    for edge, source in sources:
                        key = f'{port.key}:{edge.slot}' if many else port.key
                        result.append(replace(port, key=key, kind=source.kind, profiles=source.profiles))
            else:
                result.append(port)
        self._output_cache[node_id] = tuple(result)
        return tuple(result)

    def output_port(self, node_id: str, key: str, trail: Tuple[str, ...] = ()) -> PortSpec:
        for port in self.output_ports(node_id, trail):
            if port.key == key:
                return port
        raise GraphValidationError(f'{node_id}.{key}: 输出不存在或未在 outputs 中启用')

    def _validate_nodes(self) -> None:
        updated = []
        for node in self.nodes:
            descriptor = REGISTRY.get(node.type)
            if descriptor is None:
                raise GraphValidationError(f'{node.id}: 未注册组件 {node.type!r}')
            try:
                params = descriptor.validate_params(node.params)
            except (ValueError, TypeError) as exc:
                raise GraphValidationError(f'{node.id}.{exc}') from None
            if node.code and node.type != 'code_component':
                raise GraphValidationError(f'{node.id}: 代码只能放在显式自定义组件')
            if node.type == 'code_component':
                if not node.code:
                    raise GraphValidationError(f'{node.id}.code: 自定义组件必须提供代码')
                try:
                    inputs = tuple(PortSpec(**port) for port in self._custom_ports(params['ports_in']))
                    outputs = tuple(PortSpec(**port) for port in self._custom_ports(params['ports_out']))
                    descriptor = replace(
                        descriptor,
                        lifecycle=params['lifecycle'],
                        ports_in=inputs,
                        ports_out=outputs,
                        effects=tuple(dict.fromkeys(('code', *params['effects']))))
                except (TypeError, ValueError) as exc:
                    raise GraphValidationError(f'{node.id}: 自定义端口声明错误：{exc}') from None
            for port in descriptor.ports_in + descriptor.ports_out:
                if port.kind not in CHANNEL_SCHEMAS:
                    raise GraphValidationError(f'{node.id}.{port.key}: 未声明通道 {port.kind}')
                for profile in port.profiles:
                    try:
                        CHANNEL_SCHEMAS[port.kind].profile(profile)
                    except KeyError as exc:
                        raise GraphValidationError(f'{node.id}.{port.key}: {exc}') from None
            node = replace(node, params=params)
            self._nodes[node.id] = node
            self._descriptors[node.id] = descriptor
            updated.append(node)
        self.nodes = updated

    @staticmethod
    def _custom_ports(ports: list) -> list:
        result = []
        for value in ports:
            value = dict(value)
            # role is a display-only wiring hint, not validated; custom ports default it to empty
            # so user code need not declare a field with no semantics.
            value.setdefault('role', '')
            for key in ('profiles', 'accepted_kinds'):
                items = value.get(key, [])
                if type(items) is not list or any(type(item) is not str for item in items):
                    raise ValueError(f'{key}: 需要字符串 list')
                value[key] = tuple(items)
            result.append(value)
        return result

    def _validate_edges(self) -> None:
        slots = set()
        singles = set()
        for edge in self.edges:
            self.node(edge.source)
            self.node(edge.target)
            try:
                target = self.descriptor(edge.target).port(edge.target_port, 'in')
            except KeyError:
                raise GraphValidationError(f'edge {edge.id}: {edge.target}.{edge.target_port} 不是输入口') from None
            source = self.output_port(edge.source, edge.source_port)
            if not target.accepts(source.profiles, source.kind):
                raise GraphValidationError(f'edge {edge.id}: {source.kind}{source.profiles} 不满足 '
                                           f'{edge.target}.{target.key} {target.kind}{target.profiles}')
            if target.many:
                self._identity(edge.slot, f'edge {edge.id}.slot')
                key = (edge.target, edge.target_port, edge.slot)
                if key in slots:
                    raise GraphValidationError(f'edge {edge.id}: 重复 slot {edge.slot!r}')
                slots.add(key)
            else:
                key = (edge.target, edge.target_port)
                if key in singles:
                    raise GraphValidationError(f'{edge.target}.{edge.target_port}: 单输入连接了多条边')
                if edge.slot:
                    raise GraphValidationError(f'edge {edge.id}: 单输入不能声明 slot')
                singles.add(key)
            if source.control != target.control and (source.kind == 'SOURCE' or target.kind == 'SOURCE'):
                raise GraphValidationError(f'edge {edge.id}: source 控制句柄不能作为数据批次消费')

    def _validate_inputs(self) -> None:
        wired = {(edge.target, edge.target_port) for edge in self.edges}
        for node in self.nodes:
            descriptor = self.descriptor(node.id)
            keys = {key for target, key in wired if target == node.id}
            for port in descriptor.ports_in:
                if port.key in keys:
                    continue
                if port.scope:
                    # Connected means shared: an unwired scope port resolves the unique same-kind
                    # upstream Resource variable; sources already bound by this node are not candidates.
                    bound = {edge.source for edge in self.incoming(node.id)}
                    candidates = sorted(
                        item for item in self._scope_sources(node.id).get(port.kind, ()) if item[0] not in bound)
                    if len(candidates) == 1:
                        self._scope_resolution[(node.id, port.key)] = candidates[0]
                        continue
                    if len(candidates) > 1:
                        raise GraphValidationError(f'{node.id}.{port.key}: 作用域内多个 {port.kind} 候选 '
                                                   f'{[item[0] for item in candidates]}，需显式连线消歧')
                    if not port.optional:
                        raise GraphValidationError(f'{node.id}.{port.key}: 必需输入未接线且作用域内无 {port.kind} 资源')
                    continue
                if not port.optional and port.key not in keys:
                    raise GraphValidationError(f'{node.id}.{port.key}: 必需输入未接线')
            for group in descriptor.exclusive_inputs:
                if sum(key in keys for key in group) != 1:
                    raise GraphValidationError(f'{node.id}: {group} 必须恰接入一种来源')
            for param, value, ports in descriptor.required_when:
                if node.params[param] == value and not set(ports) <= keys:
                    raise GraphValidationError(f'{node.id}: {param}={value!r} 时必需输入 {ports}')
            if node.type == 'model' and 'artifact' not in keys and not node.params['model'].strip():
                raise GraphValidationError(f'{node.id}.model: 模型来源或 artifact 必须明确')
            if node.type == 'sampler' and not node.params['model'].strip():
                raise GraphValidationError(f'{node.id}.model: 采样器模型来源必须明确')
            if node.type == 'streaming_driver' and (('engine' in keys) == ('episode' in keys)):
                raise GraphValidationError(f'{node.id}: engine 与 episode 必须恰接入一种来源')

    def _scope_sources(self, node_id: str) -> Dict[str, List[Tuple[str, str]]]:
        """Resource nodes reachable via identity edges export variables (kind -> [(node, output port)]).

        Data edges and forward CTRL share variables; feedback injects nothing at round start, SOURCE
        handle edges pass handles only, cross-frame edges share identity. Stage outputs are not scope
        variables; their product identity requires explicit wiring."""
        result: Dict[str, List[Tuple[str, str]]] = {}
        for member in self._reachable(node_id, self._identity_edges()):
            if member == node_id:
                continue
            descriptor = self.descriptor(member)
            if descriptor.lifecycle != 'Resource':
                continue
            for port in descriptor.ports_out:
                if not port.control:
                    result.setdefault(port.kind, []).append((member, port.key))
        return result

    def scope_of(self, node_id: str) -> Dict[str, Tuple[str, str]]:
        """Input ports of this node resolved via scope: port_key -> (source node, source output port)."""
        self.node(node_id)
        return {port_key: source for (nid, port_key), source in self._scope_resolution.items() if nid == node_id}

    def _validate_frames(self) -> None:
        frame_ids = set()
        members_seen = set()
        feedback_seen = set()
        for frame in self.frames:
            self._identity(frame.id, 'frame.id')
            if frame.id in frame_ids:
                raise GraphValidationError(f'重复 frame.id {frame.id}')
            frame_ids.add(frame.id)
            members = set(frame.members)
            if not members or len(members) != len(frame.members) or members & members_seen:
                raise GraphValidationError(f'frame {frame.id}: members 不能为空、重复或跨 frame 共享')
            members_seen.update(members)
            for node_id in members:
                if self.descriptor(node_id).lifecycle == 'Resource':
                    raise GraphValidationError(f'frame {frame.id}: Resource {node_id} 不能进入循环')
                if 'external' in self.descriptor(node_id).effects:
                    raise GraphValidationError(f'frame {frame.id}: 外部部署/发布必须单独授权运行')
            sources = {node_id for node_id in members if self.descriptor(node_id).lifecycle == 'Iterator'}
            if not sources or set(frame.sources) != sources or len(set(frame.sources)) != len(frame.sources):
                raise GraphValidationError(f'frame {frame.id}: sources 必须明确列出全部 Iterator 成员')
            if len(sources) != 1:
                raise GraphValidationError(f'frame {frame.id}: 一个环恰有一个批源 Iterator；辅助流（dataloader 等）留在环外，'
                                           '环间喂料用跨环数据边表达')
            if not frame.consumers or len(set(frame.consumers)) != len(
                    frame.consumers) or not set(frame.consumers) <= members - sources:
                raise GraphValidationError(f'frame {frame.id}: consumers 必须明确列出唯一非 source 消费终点')
            if frame.budget_owner not in frame.consumers or 'train' not in self.descriptor(frame.budget_owner).effects:
                raise GraphValidationError(f'frame {frame.id}: budget_owner 必须是消费者中的真实训练节点 ID')
            for edge_id in frame.feedback:
                edge = self._edges_by_id.get(edge_id)
                if edge is None or edge_id in feedback_seen:
                    raise GraphValidationError(f'frame {frame.id}: feedback 不存在或重复 {edge_id}')
                feedback_seen.add(edge_id)
                if edge.source not in members or edge.target not in sources:
                    raise GraphValidationError(f'frame {frame.id}: feedback 必须从本框成员回到本框 source')
                if self.output_port(edge.source, edge.source_port).kind != 'CTRL':
                    raise GraphValidationError(f'frame {frame.id}: feedback 只能是 CTRL，不能是数据环')
            # Declared consumers must cover all side effects of the frame, else completion is unprovable.
            effects = {node_id for node_id in members if self.descriptor(node_id).effects}
            if not effects <= set(frame.consumers):
                raise GraphValidationError(
                    f'frame {frame.id}: consumers 遗漏副作用节点 {sorted(effects - set(frame.consumers))}')

    def _validate_group_width(self) -> None:
        """Members declaring a group width (registry ``group_width``) in one frame must agree; mismatch
        is rejected by name at submit time, not left to blow up in reward/estimation. Unset values
        compare by registry defaults; invalid values are left to param validation."""

        def width(node_id: str) -> Optional[int]:
            descriptor = self.descriptor(node_id)
            declared = next((p for p in descriptor.params if p.name == descriptor.group_width), None)
            if declared is None:
                return None
            raw = self._nodes[node_id].params.get(declared.name, declared.default)
            try:
                return int(raw)
            except (TypeError, ValueError):
                return None

        for frame in self.frames:
            seen: Optional[Tuple[str, int]] = None
            for member in frame.members:
                value = width(member)
                if value is None:
                    continue
                if seen is not None and value != seen[1]:
                    raise GraphValidationError(f'frame {frame.id}: 组宽不一致（{seen[0]} 的 {seen[1]} vs {member} 的 {value}）；'
                                               '组宽参数必须同值（改上游时同步改消费侧）')
                if seen is None:
                    seen = (member, value)

    def _validate_paired_micro_batch(self) -> None:
        """train_step downstream of encode(format=preference_pairs) must use an even micro_batch_size.

        The paired format encodes each record as chosen/rejected sequences; the preference loss splits
        even/odd and needs each micro batch paired. Follow batch edges to the consuming train step
        (pass-through stages such as select may sit in between).
        """
        for node in self.nodes:
            descriptor = self.descriptor(node.id)
            if descriptor.type != 'encode':
                continue
            fmt = node.params.get('format', 'conversation')
            if fmt != 'preference_pairs':
                continue
            pending, seen = [node.id], {node.id}
            while pending:
                current = pending.pop()
                for edge in self.outgoing(current):
                    target = self.descriptor(edge.target)
                    if edge.target in seen or target.type == 'model_forward':
                        continue
                    if target.type == 'train_step':
                        spec = next(p for p in target.params if p.name == 'micro_batch_size')
                        micro = int(self._nodes[edge.target].params.get('micro_batch_size', spec.default))
                        if micro % 2:
                            raise GraphValidationError(
                                f'{edge.target}.micro_batch_size={micro}: 偏好对训练的微批按序列计，必须为偶数'
                                f'（{node.id} 的 format=preference_pairs 每条记录编成 chosen/rejected 两条）')
                        continue
                    seen.add(edge.target)
                    pending.append(edge.target)

    def _validate_temperature(self) -> None:
        """Sampling temperature and logps-reading train/forward temperatures in one frame must agree;
        mismatch is rejected by name at submit time. Graphs without an explicit sampling temperature
        (engine default) are not compared.
        """

        def sampling_temperature(node_id: str) -> Optional[float]:
            descriptor = self.descriptor(node_id)
            if descriptor.type not in ('streaming_driver', 'generate'):
                return None
            cfg = self._nodes[node_id].params.get('generation_config')
            value = cfg.get('temperature') if isinstance(cfg, dict) else None
            return float(value) if value is not None else None

        for frame in self.frames:
            sampled = [(m, sampling_temperature(m)) for m in frame.members]
            sampled = [(m, t) for m, t in sampled if t is not None]
            if not sampled:
                continue
            source, expected = sampled[0]
            # Only the logps-reading forwards are scaled by the temperature (the recipes pass it to
            # ``output_fields=("logps",)`` alone); a values / logits forward has nothing to compare.
            compared = sampled[1:] + [(m, self._param_float(m, 'temperature'))
                                      for m in frame.members if self.descriptor(m).type == 'train_step' or
                                      (self.descriptor(m).type == 'model_forward' and 'logps' in
                                       (self._nodes[m].params.get('outputs') or ('logps', )))]
            drifted = [
                f'{node_id} {value}' for node_id, value in compared
                if value is not None and abs(value - expected) > 1e-9
            ]
            if drifted:
                raise GraphValidationError(f'frame {frame.id}: 温度不一致（{source} 采样 {expected} vs ' + '、'.join(drifted)
                                           + '）；'
                                           '前向 logps 与损失按采样温度读取，train_step / model_forward 的 temperature 必须同值')

    def _param_float(self, node_id: str, name: str) -> Optional[float]:
        descriptor = self.descriptor(node_id)
        spec = next((p for p in descriptor.params if p.name == name), None)
        if spec is None:
            return None
        raw = self._nodes[node_id].params.get(name, spec.default)
        try:
            return float(raw)
        except (TypeError, ValueError):
            return None

    def _validate_feedback(self) -> None:
        for edge_id in self._feedback_edge_ids:
            edge = self._edges_by_id[edge_id]
            if edge.target not in self.upstream_closure(edge.source):
                raise GraphValidationError(f'edge {edge.id}: feedback 不是实际同轮路径的回边')

    def _is_feedback(self, edge: EdgeSpec) -> bool:
        return edge.id in self._feedback_edge_ids

    def is_feedback(self, edge_id: str) -> bool:
        """Whether the edge is a declared frame feedback (same-round loop-back)."""
        return edge_id in self._feedback_edge_ids

    def frame_of(self, node_id: str) -> Optional[str]:
        """The frame a node belongs to ('' when the node is loop-free)."""
        self.node(node_id)
        return self._frame_of.get(node_id)

    def _is_cross_frame(self, edge: EdgeSpec) -> bool:
        """A data edge between two DIFFERENT frames: the producing loop must
        finish a round before the consuming loop may read it -- it is a round
        boundary, never a same-round dependency."""
        source_frame = self._frame_of.get(edge.source)
        return (source_frame is not None and source_frame != self._frame_of.get(edge.target))

    def cross_frame_edges(self) -> List[EdgeSpec]:
        return [edge for edge in self.edges if self._is_cross_frame(edge)]

    def _validate_cross_frame(self) -> None:
        for edge in self.cross_frame_edges():
            if self._is_feedback(edge):
                raise GraphValidationError(f'edge {edge.id}: feedback 不能跨环')
            # Only data edges may cross frames: a CTRL/SOURCE edge would smuggle an inter-loop
            # ordering the producing loop's finished round already expresses.
            port = self.descriptor(edge.target).port(edge.target_port, 'in')
            if port.control or KIND_CATEGORIES.get(port.kind) == KIND_CATEGORY_FLOW:
                raise GraphValidationError(f'edge {edge.id}: 跨环只能是数据边；环间顺序由供数环完成一圈表达')

    def _data_edges(self) -> List[EdgeSpec]:
        """Same-round dependencies include forward CTRL; feedback, cross-frame edges and control
        handles trigger no data extraction. Cross-frame edges stay out of the same-round closure:
        the producer is an independent unit fed round by round by the controller."""
        return [
            edge for edge in self.edges if not self._is_feedback(edge) and not self._is_cross_frame(edge)
            and not self.descriptor(edge.target).port(edge.target_port, 'in').control
        ]

    def _identity_edges(self) -> List[EdgeSpec]:
        """Identity-sharing edges: data edges and forward CTRL (incl. cross-frame and loop-to-outside).
        A cross-frame edge is a round boundary for feeding timing, not for identity; scope resolution
        and same-round scheduling use different edge sets."""
        return [
            edge for edge in self.edges
            if not self._is_feedback(edge) and not self.descriptor(edge.target).port(edge.target_port, 'in').control
        ]

    def _order(self) -> List[str]:
        dependencies = {node_id: set() for node_id in self._nodes}
        followers = {node_id: [] for node_id in self._nodes}
        # Control handles still depend on the source's construction but not on its batch fetch;
        # cross-frame edges are round boundaries, not same-round deps (else two loops would deadlock).
        for edge in self.edges:
            if not self._is_feedback(edge) and not self._is_cross_frame(edge) \
                    and edge.source not in dependencies[edge.target]:
                dependencies[edge.target].add(edge.source)
                followers[edge.source].append(edge.target)
        ready = [node_id for node_id in self._nodes if not dependencies[node_id]]
        result = []
        while ready:
            node_id = ready.pop(0)
            result.append(node_id)
            for target in followers[node_id]:
                dependencies[target].discard(node_id)
                if not dependencies[target]:
                    ready.append(target)
        if len(result) != len(self._nodes):
            raise GraphValidationError(f'非法同轮环：{sorted(set(self._nodes) - set(result))}')
        return result

    @property
    def order(self) -> List[str]:
        return list(self._ordered)

    def _reachable(self, target: str, edges: List[EdgeSpec]) -> Set[str]:
        """All nodes reachable from ``target`` walking ``edges`` backwards."""
        self.node(target)
        reverse: Dict[str, List[str]] = {}
        for edge in edges:
            reverse.setdefault(edge.target, []).append(edge.source)
        result = {target}
        pending = [target]
        while pending:
            for source in reverse.get(pending.pop(), ()):
                if source not in result:
                    result.add(source)
                    pending.append(source)
        return result

    def upstream_closure(self, target: str) -> Set[str]:
        return self._reachable(target, self._data_edges())

    def upstream_presence(self, target: str) -> Set[str]:
        """Everything that must EXIST before ``target`` runs: the data closure plus the producers
        behind wired control ports (a control edge extracts no batch but its resident must be started)."""
        edges = [edge for edge in self.edges if not self._is_feedback(edge) and not self._is_cross_frame(edge)]
        return self._reachable(target, edges)

    def training_frame(self, target: str) -> Optional[FrameSpec]:
        return next((frame for frame in self.frames if target in frame.members), None)

    def resource_owners(self, node_id: str) -> Set[str]:
        result = set()
        descriptor = self.descriptor(node_id)
        if descriptor.owner_kind:
            result.add(f'{descriptor.owner_kind}:{node_id}')
        for edge in self.incoming(node_id):
            if self._is_feedback(edge):
                continue
            source = self.descriptor(edge.source)
            if source.owner_kind:
                result.add(f'{source.owner_kind}:{edge.source}')
        return result

    def resource_owner(self, node_id: str) -> Optional[str]:
        owners = sorted(self.resource_owners(node_id))
        return owners[0] if owners else None

    def access_plan(self, node_ids: Iterable[str]) -> List[List[str]]:
        selected = set(node_ids)
        lanes = []
        for node_id in self.order:
            if node_id not in selected:
                continue
            owners = self.resource_owners(node_id)
            touching = [index for index, (_lane, resources) in enumerate(lanes) if owners & resources]
            if not touching:
                lanes.append(([node_id], owners))
            else:
                first = touching[0]
                lanes[first][0].append(node_id)
                lanes[first][1].update(owners)
                for index in reversed(touching[1:]):
                    lane, resources = lanes.pop(index)
                    lanes[first][0].extend(lane)
                    lanes[first][1].update(resources)
        return [[node_id for node_id in self.order if node_id in lane] for lane, _owners in lanes]

    @classmethod
    def from_yaml(cls, text: str) -> 'Graph':
        import yaml
        return cls.from_declaration(yaml.safe_load(text))

    def to_yaml(self) -> str:
        import yaml
        return yaml.safe_dump(self.to_dict(), allow_unicode=True, sort_keys=False)

    def to_python(self) -> str:
        declaration = pprint.pformat(self.to_dict(), sort_dicts=False, width=100)
        return ('from swift.dev.webui.graph import Graph\n'
                'from swift.dev.webui.session import GraphSession\n\n'
                f'declaration = {declaration}\n'
                'graph = Graph.from_declaration(declaration)\n'
                'session = GraphSession(graph.to_dict())\n')

    def to_dict(self, *, redact: bool = True) -> Dict[str, Any]:
        resource = {
            'mode': self.resource.mode,
            'cards': list(self.resource.cards),
            'cluster_address': self.resource.cluster_address,
            'cluster_gpus': self.resource.cluster_gpus,
        }
        if self.resource.mode == 'remote':
            resource['server_url'] = self.resource.server_url
            if not redact:
                resource['server_api_key'] = self.resource.server_api_key
        nodes = []
        for node in self.nodes:
            params = copy.deepcopy(node.params)
            if redact:
                for param in self.descriptor(node.id).params:
                    if param.secret:
                        params.pop(param.name, None)
            nodes.append({
                'id': node.id,
                'type': node.type,
                'params': params,
                **({
                    'code': node.code
                } if node.code else {})
            })
        return {
            'version':
            REGISTRY_VERSION,
            'workflow_id':
            self.workflow_id,
            'nodes':
            nodes,
            'edges': [{
                'id': edge.id,
                'source': edge.source,
                'source_port': edge.source_port,
                'target': edge.target,
                'target_port': edge.target_port,
                **({
                    'slot': edge.slot
                } if edge.slot else {})
            } for edge in self.edges],
            'frames': [{
                'id': frame.id,
                'name': frame.name,
                'members': list(frame.members),
                'feedback': list(frame.feedback),
                'budget_owner': frame.budget_owner,
                'sources': list(frame.sources),
                'consumers': list(frame.consumers)
            } for frame in self.frames],
            'resource':
            resource
        }


class GraphUpgrade:
    """Old graphs expand on a copy only; confirm is blocked while choices or validation errors remain."""

    RENAMES = {'forward_signal': 'model_forward', 'reference_update': 'weight_average'}
    USE_ARGUMENTS = {
        'training_old': 'old_logps',
        'ref': 'ref_logps',
        'teacher': 'teacher_logps',
        'rollout': 'rollout_logps'
    }
    # Params owned by the v3->v4 upgrader: the v2->v3 migration must not report them as dead-end
    # leftovers (the upgrade later moves each to its new home).
    V4_LIFTED_PARAMS = {
        'model': ('mode', ),
        'sampler': ('mode', ),
        'train_step': ('loss', 'loss_kwargs'),
        'score': ('scorer', 'scorer_kwargs'),
        'streaming_driver': ('batch_size', )
    }

    def __init__(self, declaration: dict):
        self.original = copy.deepcopy(declaration)
        self.candidate = copy.deepcopy(declaration)
        self.changes = []
        self.choices = []
        self._uses = {}

    def _issue(self, location: str, reason: str, options: Tuple[str, ...] = ()) -> None:
        self.choices.append({'location': location, 'reason': reason, 'options': list(options)})

    def _nodes(self) -> dict:
        return {node['id']: node for node in self.candidate['nodes']}

    def _incoming(self, node_id: str, port: str = '') -> list:
        return [
            edge for edge in self.candidate['edges']
            if edge['target'] == node_id and (not port or edge['target_port'] == port)
        ]

    def _add_edge(self, source: str, source_port: str, target: str, target_port: str, slot: str = '') -> None:
        edge_id = f'upgrade:{source}:{source_port}:{target}:{target_port}:{slot}'
        existing = {edge['id'] for edge in self.candidate['edges']}
        while edge_id in existing:
            edge_id += ':1'
        self.candidate['edges'].append({
            'id': edge_id,
            'source': source,
            'source_port': source_port,
            'target': target,
            'target_port': target_port,
            **({
                'slot': slot
            } if slot else {})
        })

    def _new_node(self, node_id: str, type_key: str, params: dict) -> str:
        while node_id in self._nodes():
            node_id += ':1'
        self.candidate['nodes'].append({'id': node_id, 'type': type_key, 'params': params})
        self.changes.append({'node': node_id, 'action': 'add', 'type': type_key})
        return node_id

    def _remove_node(self, node_id: str) -> None:
        self.candidate['nodes'] = [node for node in self.candidate['nodes'] if node['id'] != node_id]
        self.candidate['edges'] = [
            edge for edge in self.candidate['edges'] if edge['source'] != node_id and edge['target'] != node_id
        ]
        self.changes.append({'node': node_id, 'action': 'remove'})

    def preview(self, selections: Optional[dict] = None) -> dict:
        # Repeated previews never keep editing the last copy, nor migrate run state.
        self.candidate = copy.deepcopy(self.original)
        self.changes = []
        self.choices = []
        self._uses = {}
        version = self.original.get('version', 2)
        if type(version) is not int or version not in (2, 3, 4, 5, 6):
            self._issue('version', '未知版本，保留原声明并禁止运行')
            return self._result()
        if version == 6:
            return self._result()
        if version == 5:
            try:
                self._upgrade_v5_to_v6()
            except (KeyError, TypeError, ValueError) as exc:
                self._issue('graph', f'旧声明无法确定迁移：{exc}')
            return self._result()
        if version == 4:
            try:
                self._upgrade_v4_to_v5()
                self._upgrade_v5_to_v6()
            except (KeyError, TypeError, ValueError) as exc:
                self._issue('graph', f'旧声明无法确定迁移：{exc}')
            return self._result()
        if version == 3:
            try:
                self._upgrade_v3_to_v4()
                self._upgrade_v4_to_v5()
                self._upgrade_v5_to_v6()
            except (KeyError, TypeError, ValueError) as exc:
                self._issue('graph', f'旧声明无法确定迁移：{exc}')
            return self._result()
        if type(self.original.get('nodes')) is not list or type(self.original.get('edges', [])) is not list:
            self._issue('graph', '旧图节点或边结构畸形，不能静默过滤')
            return self._result()
        self.candidate['version'] = 3
        self.candidate.setdefault('workflow_id', uuid.uuid4().hex)
        self.candidate.setdefault('edges', [])
        self.candidate.setdefault('frames', [])
        selections = selections or {}
        try:
            self._expand_views(selections)
            self._expand_trainers()
            self._expand_bindings()
            self._migrate_nodes(selections)
            self._migrate_edges()
            self._migrate_frames(selections)
            self._upgrade_v3_to_v4()
            self._upgrade_v4_to_v5()
            self._upgrade_v5_to_v6()
        except (KeyError, TypeError, ValueError) as exc:
            self._issue('graph', f'旧声明无法确定迁移：{exc}')
        return self._result()

    def _upgrade_v3_to_v4(self) -> None:
        """v3 -> v4: loss/scorer come back as canvas nodes, the driver's prompt
        stream flows through a dataloader node, and the per-component mode param
        disappears (the session itself is always ray)."""
        for node in list(self.candidate['nodes']):
            if node['type'] in ('model', 'sampler'):
                if node.setdefault('params', {}).pop('mode', None) is not None:
                    self.changes.append({'node': node['id'], 'param': 'mode', 'action': 'remove'})
        for driver in [n for n in self.candidate['nodes'] if n['type'] == 'streaming_driver']:
            for edge in [
                    e for e in self.candidate['edges'] if e['target'] == driver['id'] and e['target_port'] == 'prompts'
            ]:
                if self._nodes().get(edge['source'], {}).get('type') == 'dataloader':
                    continue
                origin_source, origin_port = edge['source'], edge['source_port']
                # v3 carried prompt-face batching on the driver; v4 owns it on the dataloader
                # node, so the knob MOVES there (a stale undeclared param would block confirm).
                batch_size = driver.setdefault('params', {}).pop('batch_size', 8)
                loader_id = self._new_node(f'{driver["id"]}:loader', 'dataloader', {
                    'batch_size': batch_size,
                    'source': 'prompts'
                })
                edge.update(source=loader_id, source_port='source')
                self._add_edge(origin_source, origin_port, loader_id, 'data')
                self.changes.append({
                    'node': loader_id,
                    'action': 'insert',
                    'reason': 'dataset feeds the driver through a dataloader'
                })
        for step in [n for n in self.candidate['nodes'] if n['type'] == 'train_step']:
            params = step.setdefault('params', {})
            kind = params.pop('loss', 'cross_entropy')
            kwargs = params.pop('loss_kwargs', {}) or {}
            loss_id = self._new_node(f'{step["id"]}:loss', 'loss', {'kind': kind, 'loss_kwargs': kwargs})
            self._add_edge(loss_id, 'loss', step['id'], 'loss')
        for scored in [n for n in self.candidate['nodes'] if n['type'] == 'score']:
            params = scored.setdefault('params', {})
            kind = params.pop('scorer', 'math')
            kwargs = params.pop('scorer_kwargs', {}) or {}
            scorer_id = self._new_node(f'{scored["id"]}:scorer', 'scorer', {'kind': kind, 'scorer_kwargs': kwargs})
            self._add_edge(scorer_id, 'scorer', scored['id'], 'scorers', slot=scorer_id)
        self.candidate['version'] = 4

    def _strip_frames(self, node_id: str) -> None:
        for frame in self.candidate.get('frames') or []:
            for key in ('members', 'sources', 'consumers'):
                frame[key] = [item for item in frame.get(key, []) if item != node_id]

    def _fold_reward_shapes(self) -> None:
        """Deterministic folding of v4 reward_shape: beta/kl move into downstream estimator kwargs,
        the reference forward rewires to ref_out; compared logps and baselines live in the trajectory
        and estimator in v5. Uncertain destinations (multiple consumers or non-estimator) stay pending."""
        for node in list(self.candidate['nodes']):
            if node['type'] != 'reward_shape':
                continue
            params = node.setdefault('params', {})
            outgoing = [edge for edge in self.candidate['edges'] if edge['source'] == node['id']]
            consumers = {edge['target'] for edge in outgoing}
            sole = next(iter(consumers), '')
            if len(consumers) != 1 or self._nodes().get(sole, {}).get('type') != 'advantage':
                self._issue(node['id'], 'reward shaping 数学已并入优势估计器；此处去处不确定，需手动迁移 beta/kl 后删除')
                continue
            advantage = self._nodes()[sole]
            kwargs = dict(advantage.setdefault('params', {}).get('kwargs') or {})
            if params.get('beta') not in (None, 0.0):
                kwargs['beta'] = params['beta']
            if params.get('kl') not in (None, 'none'):
                kwargs['kl'] = params['kl']
            advantage['params']['kwargs'] = kwargs
            self.changes.append({
                'node': advantage['id'],
                'action': 'fold',
                'from': node['id'],
                'params': ['beta', 'kl']
            })
            incoming = self._incoming(node['id'])
            reward_in = [edge for edge in incoming if edge['target_port'] == 'reward']
            for edge in outgoing:
                # Score output edges rewire the upstream score source straight to the estimator's
                # trajectory port (source ports later unify into trajectory).
                if edge['target_port'] == 'reward' and len(reward_in) == 1:
                    origin = reward_in[0]
                    edge.update(
                        source=origin['source'],
                        source_port=origin['source_port'],
                        target=advantage['id'],
                        target_port='trajectory')
                else:
                    self.candidate['edges'].remove(edge)
                    self.changes.append({'edge': edge['id'], 'action': 'remove', 'reason': 'reward shaping 输出随估计器内部化'})
            for edge in list(incoming):
                if edge['target_port'] == 'reference':
                    # The comparison reference forward feeds estimator ref_out (source ports later unify into out).
                    edge.update(target=advantage['id'], target_port='ref_out')
                elif edge['target_port'] != 'reward':  # reward source already consumed via direct wiring
                    self.candidate['edges'].remove(edge)
                    self.changes.append({
                        'edge': edge['id'],
                        'action': 'remove',
                        'reason': '被比较 logps/基线在 v5 由轨迹与估计器内部承载'
                    })
            self._remove_node(node['id'])
            self._strip_frames(node['id'])

    _V5_FORWARD_FIELDS = ('logps', 'values', 'logits', 'embeddings')

    def _replay_v4_ports(self) -> None:
        """One-shot replay of v4 ports onto the v5 contract: samples→trajectory, scores/training targets
        write back into the trajectory, forward fields merge into one MODEL_OUTPUT, arguments split into
        lanes/reference/teacher. Edges without a deterministic equivalent are dropped into changes/choices."""
        batch_rewires: Dict[str, str] = {}
        for edge in list(self.candidate['edges']):
            source = self._nodes().get(edge['source'], {})
            target = self._nodes().get(edge['target'], {})
            st, tt = source.get('type'), target.get('type')
            drop_reason = ''
            # Source-port replay
            if st in ('streaming_driver', 'generate') and edge['source_port'] == 'samples':
                edge['source_port'] = 'trajectory'
                self.changes.append({'edge': edge['id'], 'action': 'rename', 'port': 'samples', 'to': 'trajectory'})
            elif st == 'score' and edge['source_port'] in ('reward', 'process'):
                if tt == 'advantage':
                    edge['source_port'] = 'trajectory'  # named columns write back to trajectory; estimator consumes it
                else:
                    drop_reason = '评分列随轨迹交付，REWARD 出口已除名'
            elif st == 'model_forward' and edge['source_port'] in self._V5_FORWARD_FIELDS + ('topk', ):
                if edge['source_port'] == 'topk':
                    self._issue(edge['id'], 'topk 输出从未实现，v5 拒绝该请求')
                    drop_reason = 'topk 前向输出从未实现'
                else:
                    edge['source_port'] = 'out'
            elif st == 'advantage' and edge['source_port'] in ('adv', 'returns', 'old_logps'):
                if tt == 'train_step' and edge['target_port'] == 'arguments':
                    batch_rewires[edge['target']] = edge['source']
                    drop_reason = '训练目标随轨迹交付：估计器输出直接接管训练批'
                else:
                    self._issue(edge['id'], '优势结果随轨迹交付：消费方改接 advantage.trajectory 或改用 metric 摘要')
                    drop_reason = '优势/returns/old_logps 列随轨迹交付'
            elif st == 'select' and edge['source_port'] == 'reward':
                if tt == 'advantage':
                    edge['source_port'] = 'batch'
                else:
                    drop_reason = '筛选后的评分随轨迹交付'
            if drop_reason:
                self.candidate['edges'].remove(edge)
                self.changes.append({'edge': edge['id'], 'action': 'remove', 'reason': drop_reason})
                continue
            # Target-port replay (source-side rules leave target ports alone; still the original v4 ports here)
            if tt == 'score' and edge['target_port'] == 'samples':
                edge['target_port'] = 'trajectory'
            elif tt == 'advantage':
                if edge['target_port'] == 'values':
                    edge['target_port'] = 'value_out'
                elif edge['target_port'] == 'baseline':
                    self._issue(edge['id'], '显式基线口已除名：remax 基线在估计器内部，需重新接线')
                    self.candidate['edges'].remove(edge)
                    self.changes.append({'edge': edge['id'], 'action': 'remove', 'reason': 'baseline 口在 v5 契约中不存在'})
                    continue
                elif edge['target_port'] == 'reward' and st in ('score', 'select'):
                    edge['target_port'] = 'trajectory'
                elif edge['target_port'] in ('traj', 'trajectory') and st in ('streaming_driver', 'generate', 'select',
                                                                              'dataloader'):
                    # v4's extra identity port (spelled traj): _fold_reward_shapes ran first and rewired
                    # to the new name; the score/select chain's trajectory edge already feeds the estimator.
                    self.candidate['edges'].remove(edge)
                    self.changes.append({'edge': edge['id'], 'action': 'remove', 'reason': '估计器的轨迹口由评分/筛选链提供'})
                    continue
            elif tt == 'select' and edge['target_port'] == 'reward':
                self.candidate['edges'].remove(edge)
                self.changes.append({'edge': edge['id'], 'action': 'remove', 'reason': '筛选判据改读轨迹具名评分列'})
                continue
            elif tt == 'train_step' and edge['target_port'] == 'arguments':
                slot = edge.get('slot', '')
                if st == 'model_forward' and slot == 'ref_logps':
                    edge.update(target_port='reference')
                    edge.pop('slot', None)
                elif st == 'model_forward' and slot == 'teacher_logps':
                    edge.update(target_port='teacher')
                    edge.pop('slot', None)
                elif st == 'model_forward':
                    edge['target_port'] = 'lanes'
                elif st == 'reduce':
                    pass  # reduce itself stays a pending choice; its edges wait with the node
                else:
                    self._issue(edge['id'], f'arguments 来源 {st!r} 无确定的 lane 等价，需重新接线')
        # The advantage chain takes over the training batch: a trajectory with training targets is the train input.
        for step_id, advantage_id in batch_rewires.items():
            for edge in list(self.candidate['edges']):
                if edge['target'] == step_id and edge['target_port'] == 'batch':
                    self.candidate['edges'].remove(edge)
                    self.changes.append({'edge': edge['id'], 'action': 'remove', 'reason': '训练批改由优势估计链提供'})
            self._add_edge(advantage_id, 'trajectory', step_id, 'batch')

    _V6_PORT_RENAMES = {'traj': 'trajectory', 'scores': 'score'}

    def _upgrade_v5_to_v6(self) -> None:
        """v5 -> v6: port names match the data structures, traj→trajectory, scores→score; renames edge
        ports and retires leftover encoder params on model_forward / train_step."""
        for edge in self.candidate['edges']:
            for side in ('source_port', 'target_port'):
                old_name = edge.get(side)
                if old_name not in self._V6_PORT_RENAMES:
                    continue
                edge[side] = self._V6_PORT_RENAMES[old_name]
                self.changes.append({'edge': edge['id'], 'action': 'rename', 'port': old_name, 'to': edge[side]})
        for node in self.candidate['nodes']:
            self._retire_encoder_params(node, check_wires=True)
        self.candidate['version'] = 6

    def _upgrade_v4_to_v5(self) -> None:
        """v4 -> v5: the trajectory becomes the only sample payload; samples renames to trajectory,
        scores and training targets write back into it, forwards merge into one MODEL_OUTPUT port.
        Folding runs only when the equivalence is certain; reduce has none and stays a pending choice."""
        self._fold_reward_shapes()
        self._replay_v4_ports()
        for node in self.candidate['nodes']:
            params = node.setdefault('params', {})
            if node['type'] == 'model_forward':
                outputs = list(params.get('outputs') or [])
                if 'topk' in outputs:
                    self._issue(f'{node["id"]}.outputs', 'topk 输出从未实现，已从声明移除')
                    params['outputs'] = [key for key in outputs if key != 'topk'] or ['logps']
                if params.pop('top_k', None) is not None:
                    self.changes.append({'node': node['id'], 'param': 'top_k', 'action': 'remove'})
            if node['type'] == 'advantage':
                raw_kwargs = params.get('kwargs')
                if isinstance(raw_kwargs, str):
                    # v4 presets stored dict-shaped kwargs as JSON text; parse it (a plain
                    # dict(...) on the string would die); anything unparseable stays loud.
                    raw_kwargs = json.loads(raw_kwargs)
                kwargs = dict(raw_kwargs or {})
                if 'gamma' in params:
                    kwargs.setdefault('gamma', params.pop('gamma'))
                    self.changes.append({'node': node['id'], 'param': 'gamma', 'action': 'fold'})
                if 'lam' in params:
                    kwargs.setdefault('gae_lambda', params.pop('lam'))
                    self.changes.append({
                        'node': node['id'],
                        'param': 'lam',
                        'action': 'fold',
                        'to': 'kwargs.gae_lambda'
                    })
                profile = params.pop('profile', None)
                if profile not in (None, 'token'):
                    self.changes.append({
                        'node': node['id'],
                        'param': 'profile',
                        'action': 'remove',
                        'reason': 'v5 优势统一 token 帧；row 标量由估计器广播'
                    })
                params['kwargs'] = kwargs
            if node['type'] == 'reduce':
                self._issue(node['id'], 'reduce 无默认画布等价：观测归约并入 metric 摘要；自定义归约改写为 code_component 后重连')
                continue
            self._retire_encoder_params(node, check_wires=True)
            descriptor = REGISTRY.get(node['type'])
            if descriptor is None:
                self._issue(node['id'], f'未知类型 {node["type"]!r}，需要 v5 契约下的真实节点')
                continue
            declared = {param.name for param in descriptor.params}
            for key in list(params):
                if key not in declared:
                    self._issue(f'{node["id"]}.{key}', '旧参数没有确定的新构造字段，不静默删除')
        self.candidate['version'] = 5

    def _retire_encoder_params(self, node: dict, check_wires: bool) -> None:
        """model_forward / train_step no longer encode: the ``encode`` node does.

        Their old ``tokenizer`` / ``template_config`` knobs are retired as soon as a pass meets
        them; whether a raw-row wire needs an encode node is judged only once the edges carry
        current port names (``check_wires``).
        """
        if node['type'] not in ('model_forward', 'train_step'):
            return
        params = node.setdefault('params', {})
        dropped = [key for key in ('tokenizer', 'template_config') if params.pop(key, None) is not None]
        dropped = dropped or node.pop('_retired_encoder', None)
        if not dropped:
            return
        if not check_wires:
            node['_retired_encoder'] = dropped
            return
        data_port = 'batch' if node['type'] == 'train_step' else 'trajectory'
        if any(edge['target'] == node['id'] and edge['target_port'] == data_port
               and self._nodes().get(edge['source'], {}).get('type') == 'dataloader'
               for edge in self.candidate['edges']):
            self._issue(f'{node["id"]}.{data_port}',
                        f'{node["type"]} 不再编码原始行：请在 dataloader 与该节点之间接入 encode 节点（format 按数据选择）')

    def _expand_views(self, selections: dict) -> None:
        for node in list(self.candidate['nodes']):
            if node['type'] != 'model_view':
                continue
            inputs = self._incoming(node['id'], 'model')
            if len(inputs) != 1:
                self._issue(node['id'], '模型视图没有唯一来源')
                continue
            source = inputs[0]['source']
            view = node.get('params', {}).get('view', 'adapter')
            if view == 'frozen':
                selection = selections.get(f'{node["id"]}.view')
                if selection not in ('independent_frozen', 'shared_base'):
                    self._issue(f'{node["id"]}.view', '冻结视图不能猜测为独立权重或共享 base', ('independent_frozen', 'shared_base'))
                    continue
                if selection == 'independent_frozen':
                    original = self._nodes()[source]
                    if original['type'] != 'model':
                        self._issue(node['id'], '独立冻结模型缺少完整模型构造来源')
                        continue
                    params = copy.deepcopy(original.get('params', {}))
                    params['freeze'] = True
                    source = self._new_node(f'{node["id"]}:frozen', 'model', params)
                    view = 'adapter'
                else:
                    view = 'base'
            for edge in self.candidate['edges']:
                if edge['source'] == node['id']:
                    edge['source'] = source
                    edge['source_port'] = 'base' if view == 'base' else 'model'
            self._remove_node(node['id'])

    def _expand_trainers(self) -> None:
        for trainer in list(self.candidate['nodes']):
            if trainer['type'] != 'trainer':
                continue
            incoming = {edge['target_port']: edge for edge in self._incoming(trainer['id'])}
            if 'model' not in incoming:
                self._issue(trainer['id'], '训练器缺少模型来源')
                continue
            model_id = incoming['model']['source']
            model_params = self._nodes()[model_id].get('params', {})
            # loss and optimizer are now train_step params: values carried by wiring or model params
            # fold into the target train step instead of materializing as standalone nodes.
            loss_name = model_params.get('loss')
            loss_edge = incoming.get('loss')
            if loss_edge is not None:
                loss_name = self._nodes()[loss_edge['source']].get('params', {}).get('loss', loss_name)
            optim_name = model_params.get('optim')
            spec_edge = incoming.get('spec')
            if spec_edge is not None:
                optim_name = self._nodes()[spec_edge['source']].get('params', {}).get('optim', optim_name)
            for edge in list(self.candidate['edges']):
                if edge['source'] != trainer['id']:
                    continue
                target = self._nodes()[edge['target']]
                if edge['source_port'] == 'model':
                    edge['source'] = model_id
                    edge['source_port'] = 'model'
                elif target['type'] == 'train_step' and edge['target_port'] == 'trainer':
                    edge.update(source=model_id, source_port='model', target_port='model')
                    params = target.setdefault('params', {})
                    if loss_name:
                        params['loss'] = loss_name
                    if optim_name:
                        params['optim'] = optim_name
                    for port_key, node_type in (('loss', 'loss'), ('spec', 'optimizer')):
                        wired = incoming.get(port_key)
                        if wired is None:
                            continue
                        source_params = self._nodes()[wired['source']].get('params', {})
                        for param_key in ('lr', 'lr_scheduler_type', 'warmup_ratio', 'weight_decay',
                                          'num_training_steps'):
                            if param_key in source_params:
                                params[param_key] = source_params[param_key]
                        if node_type == 'loss' and source_params.get('kwargs'):
                            params['loss_kwargs'] = source_params['kwargs']
                        if node_type == 'optimizer' and source_params.get('optimizer_config'):
                            params['optimizer_config'] = source_params['optimizer_config']
                else:
                    self._issue(edge['id'], '训练器输出用途不明确，请改为模型或训练步骤来源')
            self._remove_node(trainer['id'])

    def _expand_bindings(self) -> None:
        for binding in list(self.candidate['nodes']):
            if binding['type'] != 'bind_signals':
                continue
            incoming = self._incoming(binding['id'])
            consumers = [edge for edge in self.candidate['edges'] if edge['source'] == binding['id']]
            features = [edge for edge in incoming if edge['target_port'] == 'features']
            if len(features) != 1:
                self._issue(binding['id'], '轨迹到训练输入需要明确编码模板与 profile，不能隐式适配')
                continue
            for consumer in consumers:
                target = consumer['target']
                if self._nodes()[target]['type'] != 'train_step':
                    self._issue(consumer['id'], '信号绑定输出不是训练输入')
                    continue
                consumer.update(
                    source=features[0]['source'], source_port=features[0]['source_port'], target_port='batch')
                for edge in incoming:
                    if edge['target_port'] in ('signals', 'adv'):
                        slot = edge.get('slot') or ('advantages' if edge['target_port'] == 'adv' else '')
                        if not slot:
                            source = self._nodes()[edge['source']]
                            use = source.get('params', {}).get('use')
                            slot = self.USE_ARGUMENTS.get(use, '')
                        if not slot:
                            self._issue(edge['id'], 'loss argument 缺少确定用途/slot')
                            continue
                        self._add_edge(edge['source'], edge['source_port'], target, 'arguments', slot)
            self._remove_node(binding['id'])

    def _migrate_nodes(self, selections: dict) -> None:
        for node in self.candidate['nodes']:
            old_type = node['type']
            node['type'] = self.RENAMES.get(old_type, old_type)
            node.pop('status', None)
            node.pop('result', None)
            params = node.setdefault('params', {})
            if old_type != node['type']:
                self.changes.append({'node': node['id'], 'action': 'rename', 'from': old_type, 'to': node['type']})
            if old_type == 'model':
                params.pop('loss', None)
                params.pop('optim', None)
                for key in ('max_length', 'truncation_strategy', 'loss_scale', 'system'):
                    if key in params:
                        self._issue(f'{node["id"]}.{key}', '模型中的编码配置必须迁入消费组件的 tokenizer 参数，不能丢弃')
            if old_type == 'template':
                self._issue(node['id'], 'template 已除名：tokenizer 来源迁入消费组件（train_step/model_forward/sampler 等）的参数')
            if old_type == 'forward_signal':
                self._uses[node['id']] = params.pop('use', None)
                params.pop('compute_loss', None)
                fields = [edge['source_port'] for edge in self.candidate['edges'] if edge['source'] == node['id']]
                if 'topk' in fields:
                    # topk was never implemented (the claimed truncated-logits fallback): v5 rejects
                    # the request; the upgrade flags it instead of faking an output channel.
                    self._issue(node['id'], 'topk 输出从未实现，请从 outputs 中移除该请求')
                    fields = [key for key in fields if key != 'topk']
                if any(key not in ('logps', 'values', 'logits', 'embeddings') for key in fields):
                    self._issue(node['id'], '旧前向输出缺少明确数值 profile')
                params['outputs'] = list(dict.fromkeys(fields or ['logps']))
            if old_type == 'train_step':
                combined = params.pop('mini_micro_batch', None)
                if combined is not None:
                    parts = combined.split('/') if type(combined) is str else []
                    if len(parts) == 2 and all(part.strip().isdigit() for part in parts):
                        params['micro_batch_size'] = int(parts[0].strip())
                        params['gradient_accumulation_steps'] = int(parts[1].strip())
                    else:
                        self._issue(f'{node["id"]}.mini_micro_batch', '批划分歧义，需要分别设置整数参数')
                for key in ('save_steps', 'publish_cadence', 'max_steps'):
                    if key in params:
                        self._issue(f'{node["id"]}.{key}', '节奏/预算需迁到 checkpoint、weight_sync 或运行命令')
            self._retire_encoder_params(node, check_wires=False)
            descriptor = REGISTRY.get(node['type'])
            if descriptor is None:
                self._issue(node['id'], f'未知插件/旧类型 {node["type"]}，需要真实契约')
                continue
            declared = {param.name: param for param in descriptor.params}
            lifted = self.V4_LIFTED_PARAMS.get(node['type'], ())
            for key, value in list(params.items()):
                if key in lifted:
                    continue  # owned by the v3->v4 lift; it moves the knob itself
                if key not in declared:
                    self._issue(f'{node["id"]}.{key}', '旧参数没有确定的新构造字段，不静默删除')
                    continue
                param = declared[key]
                if type(value) is str and param.type in ('bool', 'int', 'float'):
                    try:
                        parsed = json.loads(value)
                        params[key] = param.validate(parsed)
                        self.changes.append({'node': node['id'], 'param': key, 'action': 'explicit_type_upgrade'})
                    except (ValueError, TypeError):
                        self._issue(f'{node["id"]}.{key}', f'不能明确转换为 {param.type}')

    def _migrate_edges(self) -> None:
        for edge in self.candidate['edges']:
            source = self._nodes()[edge['source']]
            target = self._nodes()[edge['target']]
            if source['type'] == 'model' and edge['source_port'] == 'base':
                if target['type'] == 'model_forward' and edge['target_port'] == 'model':
                    target['params']['disable_lora'] = True
                    edge['source_port'] = 'model'
                else:
                    self._issue(edge['id'], 'base 必须是显式前向调用，不是另一个模型对象')
            descriptor = REGISTRY.get(target['type'])
            if descriptor:
                try:
                    port = descriptor.port(edge['target_port'], 'in')
                    if port.many and not edge.get('slot'):
                        edge['slot'] = edge['source']
                        self.changes.append({'edge': edge['id'], 'action': 'name_slot', 'slot': edge['slot']})
                except KeyError:
                    self._issue(edge['id'], '端口已移除或 profile 不明确，需要重新接线')

    def _migrate_frames(self, selections: dict) -> None:
        known = set(self._nodes())
        for index, frame in enumerate(self.candidate['frames']):
            frame.pop('status', None)
            frame['members'] = [node_id for node_id in frame.get('members', []) if node_id in known]
            frame.setdefault('id', f'upgrade:frame:{index}')
            for key in ('sources', 'consumers', 'budget_owner', 'feedback'):
                selection = selections.get(f'{frame["id"]}.{key}')
                if selection is not None:
                    frame[key] = selection
                elif key not in frame or not frame[key]:
                    self._issue(f'{frame["id"]}.{key}', '必须明确选择真实 source、消费终点、预算 owner 和反馈边')

    def _result(self) -> dict:
        validation_error = ''
        if not self.choices:
            try:
                Graph.from_declaration(self.candidate)
            except GraphValidationError as exc:
                validation_error = str(exc)
        return {
            'original': copy.deepcopy(self.original),
            'candidate': copy.deepcopy(self.candidate),
            'changes': copy.deepcopy(self.changes),
            'choices': copy.deepcopy(self.choices),
            'validation_error': validation_error,
            'can_confirm': not self.choices and not validation_error
        }

    @staticmethod
    def confirm(preview: dict) -> Graph:
        if not preview.get('can_confirm') or preview.get('choices') or preview.get('validation_error'):
            raise GraphValidationError('升级仍有待选择项或校验错误，不能确认运行')
        return Graph.from_declaration(preview['candidate'])


def parse_declaration(raw: Dict[str, Any]) -> Tuple[List[NodeSpec], List[EdgeSpec], List[FrameSpec]]:
    graph = Graph.from_declaration(raw)
    return graph.nodes, graph.edges, graph.frames
