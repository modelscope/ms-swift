# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

LIFECYCLES = ('Resource', 'Iterator', 'Stage', 'Task')

#: Wiring posture per channel kind: 'scope' = resource variables (resolved implicitly when
#: unique), 'data' = always-wired data-flow values, 'flow' = control/order tokens.
KIND_CATEGORY_SCOPE = 'scope'
KIND_CATEGORY_DATA = 'data'
KIND_CATEGORY_FLOW = 'flow'

#: Display surface: algorithm/resource/runtime/artifact; the frontend classifies and projects
#: from this metadata only, without duplicating a second graph.
SURFACE_ALGORITHM = 'algorithm'
SURFACE_RESOURCE = 'resource'
SURFACE_RUNTIME = 'runtime'
SURFACE_ARTIFACT = 'artifact'
SURFACES = (SURFACE_ALGORITHM, SURFACE_RESOURCE, SURFACE_RUNTIME, SURFACE_ARTIFACT)

KIND_CATEGORIES: dict[str, str] = {
    'MODEL': KIND_CATEGORY_SCOPE,
    'SAMPLER': KIND_CATEGORY_SCOPE,
    'ROLLOUT': KIND_CATEGORY_SCOPE,
    'GROUP_RULE': KIND_CATEGORY_SCOPE,
    'ENV': KIND_CATEGORY_SCOPE,
    'TOOL': KIND_CATEGORY_SCOPE,
    'ENDPOINT': KIND_CATEGORY_SCOPE,
    'CTRL': KIND_CATEGORY_FLOW,
    'SOURCE': KIND_CATEGORY_FLOW,
    'DATASET': KIND_CATEGORY_DATA,
    'DATA': KIND_CATEGORY_DATA,
    'BATCH': KIND_CATEGORY_DATA,
    'TRAJ': KIND_CATEGORY_DATA,
    'MODEL_OUTPUT': KIND_CATEGORY_DATA,
    'LOSS': KIND_CATEGORY_DATA,
    'SCORER': KIND_CATEGORY_DATA,
    'STEP': KIND_CATEGORY_DATA,
    'SYNC': KIND_CATEGORY_DATA,
    'ARTIFACT': KIND_CATEGORY_DATA,
    'METRIC': KIND_CATEGORY_DATA,
}

#: Cross-kind adaptation matrix: ``KIND_ALLOWS[producer]`` lists the OTHER port kinds a value
#: may legally feed (own kind always allowed); every accepted_kinds entry must be backed here.
KIND_ALLOWS: dict[str, tuple[str, ...]] = {
    'DATA': ('TRAJ', 'MODEL_OUTPUT'),
    'BATCH': ('TRAJ', ),
}


@dataclass(frozen=True)
class PortSpec:
    key: str
    kind: str
    role: str
    profiles: tuple[str, ...] = ()
    many: bool = False
    optional: bool = False
    #: Lists only the native channels the consumer truly accepts, not business operation relations.
    accepted_kinds: tuple[str, ...] = ()
    access: str = 'read'
    #: A control handle does not pull the Iterator's next batch of data.
    control: bool = False
    #: Scope-satisfiable: when unwired, resolves the unique same-kind variable from upstream Resource
    #: nodes along non-feedback edges (connected means shared); multiple candidates need explicit wiring.
    scope: bool = False
    enabled_by: str = ''
    #: Inherits the actual kind/profile from an input port; many inputs produce one output per slot.
    mirror_input: str = ''
    profile_param: str = ''

    def accepts(self, producer_profiles: tuple[str, ...], producer_kind: str = '') -> bool:
        if producer_kind and producer_kind not in (self.kind, *self.accepted_kinds):
            return False
        return not self.profiles or bool(producer_profiles) and all(profile in self.profiles
                                                                    for profile in producer_profiles)

    def to_dict(self) -> dict:
        value = asdict(self)
        for key in ('profiles', 'accepted_kinds'):
            value[key] = list(value[key])
        return value


@dataclass(frozen=True)
class ParamSpec:
    name: str
    label: str
    default: Any
    doc: str = ''
    options: tuple[Any, ...] = ()
    group: str = ''
    type: str = 'str'
    required: bool = False
    nullable: bool = False
    minimum: float | None = None
    maximum: float | None = None
    phase: str = 'construct'
    secret: bool = False
    item_type: str = ''
    item_options: tuple[Any, ...] = ()
    unique_items: bool = False

    def validate(self, value: Any) -> Any:
        if value is None:
            if self.nullable:
                return None
            raise ValueError(f'{self.name}: 不允许 null')
        types = {
            'str': str,
            'code': str,
            'bool': bool,
            'int': int,
            'float': (int, float),
            'list': list,
            'dict': dict,
            'json': (dict, list)
        }
        expected = types.get(self.type)
        if expected is None:
            raise ValueError(f'{self.name}: 未声明的参数类型 {self.type!r}')
        if not isinstance(value, expected) or self.type in ('int', 'float') and isinstance(value, bool):
            raise ValueError(f'{self.name}: 需要 {self.type}，实际为 {type(value).__name__}')
        if self.required and isinstance(value, (str, list, dict)) and not value:
            raise ValueError(f'{self.name}: 必填参数不能为空')
        if self.options and value not in self.options:
            raise ValueError(f'{self.name}: 需要 {self.options!r}')
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f'{self.name}: 需要有限数值')
            if self.minimum is not None and value < self.minimum:
                raise ValueError(f'{self.name}: 不得小于 {self.minimum}')
            if self.maximum is not None and value > self.maximum:
                raise ValueError(f'{self.name}: 不得大于 {self.maximum}')
        if isinstance(value, list):
            for index, item in enumerate(value):
                if self.item_type:
                    ParamSpec(
                        f'{self.name}[{index}]', self.label, None, type=self.item_type,
                        options=self.item_options).validate(item)
                elif self.item_options and item not in self.item_options:
                    raise ValueError(f'{self.name}[{index}]: 未声明选项 {item!r}')
            if self.unique_items and any(item in value[:index] for index, item in enumerate(value)):
                raise ValueError(f'{self.name}: 元素不得重复')
        self._validate_json(value)
        return copy.deepcopy(value)

    def _validate_json(self, value: Any, depth: int = 0) -> None:
        if depth > 32:
            raise ValueError(f'{self.name}: 嵌套深度超过 32')
        if value is None or type(value) in (str, bool, int):
            return
        if type(value) is float and math.isfinite(value):
            return
        if type(value) is list:
            for item in value:
                self._validate_json(item, depth + 1)
            return
        if type(value) is dict and all(type(key) is str for key in value):
            for item in value.values():
                self._validate_json(item, depth + 1)
            return
        raise ValueError(f'{self.name}: 需要有限数值与字符串键组成的 JSON 原生值')

    def to_dict(self) -> dict:
        result = asdict(self)
        result['options'] = list(self.options)
        if self.secret:
            result['default'] = None
        return result


@dataclass(frozen=True)
class ComponentDescriptor:
    type: str
    label: str
    lifecycle: str
    math_doc: str
    ports_in: tuple[PortSpec, ...] = field(default=())
    ports_out: tuple[PortSpec, ...] = field(default=())
    params: tuple[ParamSpec, ...] = field(default=())
    factory: str = ''
    client_factory: str = ''
    effects: tuple[str, ...] = field(default=())
    #: Exactly one port of each group must be wired.
    exclusive_inputs: tuple[tuple[str, ...], ...] = ()
    #: These inputs are required when the param equals the given value.
    required_when: tuple[tuple[str, Any, tuple[str, ...]], ...] = ()
    owner_kind: str = ''
    #: Compute placement: driver (session process) or remote (numeric worker; heavy payloads pass
    #: by reference, the session holds only handles and small control scalars).
    execution: str = 'driver'
    #: Display surface (algorithm/resource/runtime/artifact): the single source for frontend grouping.
    surface: str = SURFACE_ALGORITHM
    #: Group-width param name: the component's grouping fact (generations expanded per prompt). Members
    #: declaring it in one frame must agree; Graph validates via this metadata only, not component types.
    group_width: str = ''

    def __post_init__(self) -> None:
        if self.lifecycle not in LIFECYCLES:
            raise ValueError(f'{self.type}: 非法生命周期 {self.lifecycle!r}')
        if self.group_width and self.group_width not in {param.name for param in self.params}:
            raise ValueError(f'{self.type}: group_width 指向未声明参数 {self.group_width!r}')
        if self.execution not in ('driver', 'remote'):
            raise ValueError(f'{self.type}: 非法执行位 {self.execution!r}')
        if self.surface not in SURFACES:
            raise ValueError(f'{self.type}: 非法展示归属面 {self.surface!r}')
        for key in ('ports_in', 'ports_out', 'params', 'effects', 'exclusive_inputs', 'required_when'):
            if not isinstance(getattr(self, key), tuple):
                raise TypeError(f'{self.type}.{key}: 需要 tuple')
        for ports in (self.ports_in, self.ports_out):
            if len({port.key for port in ports}) != len(ports):
                raise ValueError(f'{self.type}: 同一方向端口名重复')
        if len({param.name for param in self.params}) != len(self.params):
            raise ValueError(f'{self.type}: 参数名重复')

    def port(self, key: str, direction: str = '') -> PortSpec:
        if direction not in ('', 'in', 'out'):
            raise ValueError(f'未知端口方向 {direction!r}')
        ports = self.ports_in if direction == 'in' else self.ports_out if direction == 'out' else (self.ports_in
                                                                                                   + self.ports_out)
        candidates = [port for port in ports if port.key == key]
        if len(candidates) != 1:
            raise KeyError(f'{self.type}.{key}: 请指定存在且唯一的 {direction or "有方向"} 端口')
        return candidates[0]

    def required_params(self) -> tuple[ParamSpec, ...]:
        return tuple(param for param in self.params if param.required)

    def validate_params(self, values: Mapping[str, Any]) -> dict[str, Any]:
        declared = {param.name: param for param in self.params}
        unknown = set(values) - set(declared)
        if unknown:
            raise ValueError(f'{self.type}: 未声明参数 {sorted(unknown)}')
        return {
            name: param.validate(values[name] if name in values else param.default)
            for name, param in declared.items()
        }

    def output_ports(self, values: Mapping[str, Any]) -> tuple[PortSpec, ...]:
        return tuple(
            port for port in self.ports_out if not port.enabled_by or port.key in values.get(port.enabled_by, ()))

    def to_dict(self) -> dict:
        return {
            'type': self.type,
            'label': self.label,
            'lifecycle': self.lifecycle,
            'math_doc': self.math_doc,
            'ports_in': [port.to_dict() for port in self.ports_in],
            'ports_out': [port.to_dict() for port in self.ports_out],
            'params': [param.to_dict() for param in self.params],
            'factory': self.factory,
            'client_factory': self.client_factory,
            'effects': list(self.effects),
            'exclusive_inputs': [list(group) for group in self.exclusive_inputs],
            'required_when': [[key, value, list(ports)] for key, value, ports in self.required_when],
            'owner_kind': self.owner_kind,
            'execution': self.execution,
            'surface': self.surface,
            'group_width': self.group_width
        }
