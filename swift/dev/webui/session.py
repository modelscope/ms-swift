# Copyright (c) ModelScope Contributors. All rights reserved.
"""The resident graph session: one workflow key, one long-lived ray process.

Command protocol (the vite dev server drives this over stdin/stdout):

- stdin: one JSON object per line -- ``run`` / ``pause`` / ``resume`` /
  ``stop`` / ``release`` / ``preview`` / ``update`` / ``reset``, each
  carrying a ``request_id`` (duplicate ids are acknowledged as duplicates,
  not re-executed).
- stdout: every line is ``[workflow] {json}`` -- session lifecycle, node
  running/completed/failed/cached, edge usage, paused/resumed markers and
  run results. Logs go to stderr; the stdout channel stays parseable.

The session ALWAYS boots ray (there is no local mode): ``_bootstrap`` plans
the graph's DeviceGroups from the declaration's resource section and
declares them once at ``twinkle.initialize``.

Execution runs on ONE background thread (the DAGController drives parallel
ready sets there); every command replies immediately -- ``run`` returns
``accepted`` and the result rides the ``run_end`` event, while ``pause`` /
``resume`` / ``stop`` / ``preview`` never wait for execution.

State machine: ``idle / running / pausing / paused / stopping / stopped /
failed / reset_required / releasing / released``. ``stopped`` only means
THIS call stopped issuing new node invocations -- resident components may
still be finishing submitted work and the source may hold a bounded
prefetch; ``release`` is the only path that terminates sources and closes
resources. A browser disconnect never releases; the frontend closes its
session explicitly.
"""
from __future__ import annotations

import json
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from .component import COMPONENT_CLASSES, ComponentError, RemoteTarget
from .dag import DAGController, DAGError
from .graph import Graph, GraphValidationError, NodeSpec
from .placement import NUMERIC_GROUP, plan_device_groups

#: Fixed stdout prefix; the frontend splits on it and never parses logs.
PREFIX = '[workflow] '

#: The curve channel budget: components record their metric / reward history
#: as a ``history`` list of small point dicts and the UI plots the whole
#: series, so it keeps the LAST this-many points instead of the generic
#: opaque-payload list cap (16) -- which would freeze the curve after 16
#: rounds. Other nested lists (sample token masks, reward matrices) keep the
#: generic cap; only the ``history`` key is this channel.
HISTORY_PREVIEW_LIMIT = 512

STATES = ('idle', 'running', 'pausing', 'paused', 'stopping', 'stopped', 'failed',
          'reset_required', 'releasing', 'released')

#: Preview page bounds: one lane page, bounded for the stdout channel.
PREVIEW_LIMIT_MAX = 1000


class GraphSession:
    """The resident execution surface for one workflow declaration."""

    def __init__(self, declaration: Dict[str, Any], *, output_dir: str = 'output'):
        self._graph = Graph.from_declaration(declaration)
        self._declaration = self._graph.to_dict()
        self._output_dir = output_dir
        self._device_plan = plan_device_groups(self._graph)
        self._residents: Dict[str, Any] = {}
        self._outputs: Dict[str, Dict[str, Any]] = {}
        self._fingerprints: Dict[str, str] = {}
        self._has_training_state = False
        self.state = 'idle'
        self.epoch = 0
        self.revision = 0
        self._run_lock = threading.Lock()
        self._active = False
        #: One execution thread: the controller drives waves there while the
        #: command loop keeps answering (pause/preview arrive mid-run).
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='webui-run')
        self._controller: Optional[DAGController] = None
        #: Iterator consumption progress, resident across runs (the
        #: click-to-click cursor). SourceHandle state is per-source.
        self._sources: Dict[str, Any] = {}
        #: Outputs carried across a revision rebuild (snapshot taken at
        #: update time; consumed once by the next controller creation).
        self._retained_outputs: Optional[Dict[str, Dict[str, Any]]] = None
        self._seq = 0
        self._event_lock = threading.Lock()
        self._request_id = ''
        self._seen_requests: set = set()

    # -- events -----------------------------------------------------------

    def emit(self, kind: str, **payload: Any) -> None:
        """One stdout event line; seq is monotonic per session."""
        # 并行构建的事件必须整行写出，序号与写入顺序保持一致。
        with self._event_lock:
            self._seq += 1
            row = {'event': kind, 'epoch': self.epoch, 'revision': self.revision,
                   'seq': self._seq, 'request_id': self._request_id,
                   'state': self.state, **payload}
            try:
                sys.stdout.write(PREFIX + json.dumps(row, ensure_ascii=False, default=str) + '\n')
                sys.stdout.flush()
            except Exception:
                pass  # a closed pipe must not take the session down mid-run

    def event(self, kind: str, **payload: Any) -> None:
        """The controller's event channel; pause markers move the state."""
        if kind == 'paused':
            self.state = 'paused'
        elif kind == 'resumed':
            self.state = 'running'
        self.emit(kind, **payload)

    # -- component surface --------------------------------------------------

    def resolve(self, node_id: str) -> Any:
        """The resident binding for a node: built once, keyed by node id.

        Fingerprints guard the once-ness: a changed construction param set
        invalidates the resident (and, when training state exists, demands an
        explicit reset instead of silently rebuilding under it). GPU
        components receive their planned DeviceGroup name here -- the one
        place residents are born.
        """
        node = self._graph.node(node_id)
        if node_id in self._residents:
            fingerprint = self._fingerprint(node)
            if self._fingerprints.get(node_id) != fingerprint:
                if self._has_training_state and self._affects_training(node):
                    self.state = 'reset_required'
                    raise ComponentError(
                        f'{node_id}: construction changed with training state present -- '
                        'reset_required; confirm the reset to rebuild')
                self._invalidate(node_id)
            else:
                return self._residents[node_id]
        component = self._build_binding(node)
        self._residents[node_id] = component
        self._fingerprints[node_id] = self._fingerprint(node)
        return component

    def _build_binding(self, node: NodeSpec) -> Any:
        # 懒导入 components 包：其 import 副作用把全部内置绑定注册进
        # COMPONENT_CLASSES（链条触及 twinkle，不能在模块顶层拉起）。
        from . import components  # noqa: F401 -- registration side effect
        cls = COMPONENT_CLASSES.get(node.type)
        if cls is None:
            raise ComponentError(f'{node.id}: no component binding for type {node.type!r}')
        component = cls(node.id, {k: v for k, v in node.params.items()})
        if node.code:
            # The code blob rides the NODE, not params (the canvas writes it
            # as an instance field); the code component reads it back here.
            component.code = node.code
        component.remote_group = self._device_plan.remote_groups.get(node.id, '')
        component.remote_target = _remote_target(self._graph.resource)
        return component

    def _fingerprint(self, node: NodeSpec) -> str:
        """Construction fingerprint: the node's own params (and code blob) +
        its upstream resources' fingerprints (a changed upstream IS a changed
        resident).

        Upstream means wired inputs AND scope-resolved sources: a variable
        the node consumes through connectivity (never through a wire) still
        invalidates the resident when its defining node changes. The code
        blob participates the same way params do -- an edited function body
        must invalidate the resident, or the session keeps running the OLD
        code silently."""
        upstream_ids = []
        for source in self._graph.inputs_of(node.id).values():
            for edge in (source if isinstance(source, list) else [source]):
                upstream_ids.append(edge.source)
        upstream_ids.extend(source_id for source_id, _port in self._graph.scope_of(node.id).values())
        return json.dumps({'params': node.params,
                           'code': node.code,
                           'upstream': [self._fingerprints.get(src, '') for src in upstream_ids]},
                          sort_keys=True, default=str)

    def _affects_training(self, node: NodeSpec) -> bool:
        return node.type in ('model', 'train_step')

    def _invalidate(self, node_id: str) -> None:
        """Drop a resident and everyone downstream of it."""
        drop = {node_id}
        changed = True
        while changed:
            changed = False
            for e in self._graph.edges:
                if e.source in drop and e.target not in drop:
                    drop.add(e.target)
                    changed = True
        for nid in drop:
            resident = self._residents.pop(nid, None)
            if resident is not None:
                release = getattr(resident, 'release', None)
                if callable(release):
                    try:
                        release()
                    except Exception:
                        pass
            handle = self._sources.pop(nid, None)
            if handle is not None:
                try:
                    handle.release()
                except Exception:
                    pass
            self._fingerprints.pop(nid, None)
            self._outputs.pop(nid, None)
        if self._controller is not None:
            self._controller.drop_outputs(sorted(drop))

    def record_output(self, node_id: str, node_type: str, output: Any) -> None:
        """Keep one invocation's output for the preview surface, as-is.

        Remote-execution stages hand back references: they are recorded
        UNOPENED (a reference costs the session nothing), and only the
        preview command -- the user explicitly asking to see the value --
        materialises and bounds them."""
        self._outputs[node_id] = {'node': node_id, 'type': node_type, 'output': output}

    # -- controller ----------------------------------------------------------

    def controller(self) -> DAGController:
        """The graph's controller (rebuilt per revision; cursors persist in
        ``self._sources`` across rebuilds, and recorded outputs follow the
        retained residents through the update-time snapshot)."""
        if self._controller is None:
            self._controller = DAGController(
                self._graph, resolve=self.resolve, event=self.event,
                record_output=self.record_output, sources=self._sources,
                outputs=self._retained_outputs)
            self._retained_outputs = None
        return self._controller

    # -- commands -----------------------------------------------------------

    def command(self, cmd: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatch one stdin command; the caller writes the reply."""
        request_id = str(cmd.get('request_id', ''))
        if request_id and request_id in self._seen_requests:
            return {'ok': True, 'duplicate': True, 'request_id': request_id}
        op = str(cmd.get('op', cmd.get('command', '')))
        if op == 'run':
            return self._run(cmd, request_id)
        if op == 'pause':
            return self._pause()
        if op == 'resume':
            return self._resume()
        if op == 'stop':
            return self._stop()
        if op == 'release':
            return self._release()
        if op == 'preview':
            return self._preview(cmd)
        if op == 'update':
            return self._update(cmd)
        if op == 'reset':
            return self.reset()
        return {'ok': False, 'error': f'unknown command {op!r}'}

    def _run(self, cmd: Dict[str, Any], request_id: str) -> Dict[str, Any]:
        """Submit one run to the execution thread; the reply is immediate and
        the result rides the ``run_end`` event."""
        with self._run_lock:
            if self._active:
                return {'ok': False, 'error': 'busy: a run is already active',
                        'state': self.state}
            if self.state in ('releasing', 'released'):
                return {'ok': False, 'error': f'session is {self.state}', 'state': self.state}
            self._active = True
            self._request_id = request_id
        if request_id:
            self._seen_requests.add(request_id)
        mode = str(cmd.get('mode', 'component'))
        if mode not in ('component', 'full'):
            with self._run_lock:
                self._active = False
                self._request_id = ''
            return {'ok': False, 'error': f"mode must be 'component' or 'full', got {mode!r}"}
        target = cmd.get('target') or None
        steps = cmd.get('steps')
        observe = bool(cmd.get('observe'))
        # Reset the controller's control plane HERE, synchronously with the
        # acceptance: a pause/stop issued after this point targets THIS run and
        # must survive the execution thread's start (the controller's entries
        # never reset -- see DAGController.run_component's docstring).
        self.controller().reset_control()
        self.state = 'running'
        self.emit('run_begin', request_id=request_id, target=target or '', mode=mode,
                  observe=observe)
        self._executor.submit(self._drive, target, mode, steps, observe, request_id)
        return {'ok': True, 'accepted': True, 'state': self.state, 'request_id': request_id}

    def _drive(self, target: Optional[str], mode: str, steps: Optional[Any],
               observe: bool, request_id: str) -> None:
        """The execution thread body: drive one controller call to its end."""
        try:
            controller = self.controller()
            if mode == 'full':
                result = controller.run(target, steps=_optional_int(steps, 'steps'))
            else:
                result = controller.run_component(target, steps=_optional_int(steps, 'steps'),
                                                  observe=observe)
            self._has_training_state = True
            self.state = 'stopped' if result.get('state') == 'stopped' else 'idle'
            self.emit('run_end', request_id=request_id, state=self.state, result=_bound(result))
        except (DAGError, ComponentError, GraphValidationError) as exc:
            self.state = 'failed'
            self.emit('run_end', request_id=request_id, state='failed', error=str(exc))
        except Exception as exc:  # unexpected failures surface with the trace
            self.state = 'failed'
            trace = traceback.format_exc()
            print(trace, file=sys.stderr)
            self.emit('run_end', request_id=request_id, state='failed', error=str(exc))
        finally:
            with self._run_lock:
                self._active = False
                self._request_id = ''

    def _pause(self) -> Dict[str, Any]:
        """Pause at the next node boundary: running nodes complete, no
        further node starts. The ``paused`` event lands once the running set
        drains."""
        if not self._active or self._controller is None:
            return {'ok': False, 'error': 'no active run to pause', 'state': self.state}
        reply = self._controller.pause()
        if reply['ok']:
            self.state = 'pausing'
            self.emit('pause', state=self.state)
        return reply

    def _resume(self) -> Dict[str, Any]:
        if self._controller is None:
            return {'ok': False, 'error': 'no controller', 'state': self.state}
        reply = self._controller.resume()
        if reply['ok']:
            self.state = 'running'
            self.emit('resume', state=self.state)
        return reply

    def _stop(self) -> Dict[str, Any]:
        """Stop this call: no new node invocations start; submitted atomic
        training/sync work may finish and report its real result."""
        if self._controller is not None:
            self._controller.stop()
        with self._run_lock:
            self.state = 'stopping' if self._active else 'stopped'
        self.emit('stop', state=self.state)
        return {'ok': True, 'state': self.state}

    def _release(self) -> Dict[str, Any]:
        """Terminate sources and close resources. Idempotent; the only path
        that ends resident components."""
        self.state = 'releasing'
        self.emit('release_begin')
        for handle in list(self._sources.values()):
            try:
                handle.release()
            except Exception:
                pass
        self._sources.clear()
        for node_id in list(self._residents):
            resident = self._residents.pop(node_id)
            release = getattr(resident, 'release', None)
            if callable(release):
                try:
                    release()
                except Exception:
                    pass
        self._residents.clear()
        self._fingerprints.clear()
        self._outputs.clear()
        self._controller = None
        self._retained_outputs = None
        self.state = 'released'
        self.emit('release_end')
        return {'ok': True, 'state': 'released'}

    def _preview(self, cmd: Dict[str, Any]) -> Dict[str, Any]:
        """Bounded, PAGINATED output preview -- the one place references are
        materialised (the user explicitly asked to see the value).

        Without a node: the recorded nodes and their lanes. With a node but
        no lane: every lane's bounded summary. With a lane: that lane's page
        (``offset``/``limit`` over its rows; a non-list lane returns whole).
        """
        node_id = str(cmd.get('node_id', ''))
        if not node_id:
            return {'ok': True, 'nodes': {
                nid: {'type': row['type'], 'lanes': sorted(row['output'])}
                for nid, row in self._outputs.items()}}
        if node_id not in self._outputs:
            return {'ok': False, 'error': f'{node_id}: no recorded output; run the node first',
                    'reason': 'no_output'}
        row = self._outputs[node_id]
        lane = str(cmd.get('lane', ''))
        if not lane:
            return {'ok': True, 'node': node_id, 'type': row['type'],
                    'lanes': {key: _lane_summary(_lane_payload(value))
                              for key, value in row['output'].items()}}
        if lane not in row['output']:
            return {'ok': False,
                    'error': f'{node_id}.{lane}: 未声明输出通道；可用 {sorted(row["output"])}'}
        offset = _bounded_int(cmd.get('offset'), 'offset', 0, minimum=0)
        limit = _bounded_int(cmd.get('limit'), 'limit', 20, minimum=1, maximum=PREVIEW_LIMIT_MAX)
        # The lane's top-level payload only (a reference chain resolves to a list of
        # references); the page's rows are dereferenced below, so one click materialises
        # one page, never the whole lane.
        value = _lane_payload(row['output'][lane])
        if isinstance(value, (list, tuple)):
            rows = [_bound(_deref(item)) for item in value[offset:offset + limit]]
            return {'ok': True, 'node': node_id, 'type': row['type'], 'lane': lane,
                    'offset': offset, 'limit': limit, 'total': len(value), 'rows': rows}
        return {'ok': True, 'node': node_id, 'type': row['type'], 'lane': lane,
                'value': _bound(value)}

    def _update(self, cmd: Dict[str, Any]) -> Dict[str, Any]:
        """A new declaration revision (edit-then-continue): revalidate; only
        the changed residents invalidate, training state demands a reset.

        The device plan is immutable -- groups were declared at
        ``twinkle.initialize`` -- so any placement change is rejected with a
        rebuild instruction instead of silently running on the old groups.
        """
        declaration = cmd.get('declaration') or cmd.get('graph')
        if not declaration:
            return {'ok': False, 'error': 'update needs a declaration'}
        try:
            graph = Graph.from_declaration(declaration)
            plan = plan_device_groups(graph)
        except GraphValidationError as exc:
            return {'ok': False, 'error': str(exc)}
        if plan.signature() != self._device_plan.signature():
            return {'ok': False, 'state': 'rebuild_required',
                    'error': '资源分配（资源页选择或组件占卡）已变更：DeviceGroup 在 '
                             'twinkle.initialize 时一次性声明，不可运行期改组 -- 请重建会话'}
        self._graph = graph
        self._declaration = graph.to_dict()
        self._device_plan = plan
        self.revision += 1
        for node_id in list(self._residents):
            node = self._graph.node(node_id) if node_id in {n.id for n in graph.nodes} else None
            if node is None:
                self._invalidate(node_id)
                continue
            if self._fingerprints.get(node_id) != self._fingerprint(node):
                if self._has_training_state and self._affects_training(node):
                    self.state = 'reset_required'
                    self.emit('update', state='reset_required', node=node_id)
                    continue
                self._invalidate(node_id)
        for node_id in list(self._sources):
            if node_id not in {n.id for n in graph.nodes}:
                handle = self._sources.pop(node_id)
                try:
                    handle.release()
                except Exception:
                    pass
        # A revision rebuilds the controller: the new graph's first click
        # recomputes what still counts as un-run; residents and cursors stay.
        # Outputs stay too: the snapshot follows the invalidation sweep above,
        # so it carries only retained residents' results. Without this, a
        # consumer wired over a CONTROL edge (its producer is outside the
        # upstream closure) loses the producer's ports on every click.
        self._retained_outputs = (self._controller.snapshot_outputs()
                                  if self._controller is not None else None)
        self._controller = None
        self.emit('update', revision=self.revision)
        return {'ok': True, 'revision': self.revision, 'state': self.state}

    def reset(self) -> Dict[str, Any]:
        """Explicit reset: drop training state and rebuild everything."""
        self._has_training_state = False
        for handle in list(self._sources.values()):
            try:
                handle.release()
            except Exception:
                pass
        self._sources.clear()
        for node_id in list(self._residents):
            self._invalidate(node_id)
        self._controller = None
        self._retained_outputs = None
        self.state = 'idle'
        self.emit('reset')
        return {'ok': True, 'state': 'idle'}


def _lane_payload(value: Any) -> Any:
    """A lane's top-level payload: its reference chain resolved, members untouched.

    The preview pages over this value, so only the page's rows are materialised
    (``_deref``), never the whole lane."""
    from .numeric import LaneRef, resolve
    if isinstance(value, LaneRef):
        value = value.handle
    return resolve(value)


#: How deep ``_deref`` descends into a resolved payload: a page row's references sit at most
#: a container or two below it (row -> field -> stashed element).
DEREF_DEPTH = 4


def _deref(value: Any, depth: int = 0) -> Any:
    """Resolve the references in a preview value, inside its containers too.

    Two reference kinds reach the session: a twinkle lazy-collect handle (``.result()``
    protocol) and a bare ray ``ObjectRef`` (``ray.put``, a stash channel), which has no
    ``result`` -- so a container holding ObjectRefs used to preview as pagefuls of hex
    reprs (a stash channel delivers element-wise: the resolved lane IS a list of
    references). Dicts / lists / tuples are rebuilt with their members resolved, bounded
    by ``DEREF_DEPTH``; callers page first, so materialisation stays bounded. A worker-side
    exception raises here, with the same semantics as ``collect``.
    """
    value = _lane_payload(value)
    if depth >= DEREF_DEPTH:
        return value
    if isinstance(value, dict):
        return {key: _deref(item, depth + 1) for key, item in value.items()}
    if isinstance(value, list):
        return [_deref(item, depth + 1) for item in value]
    if isinstance(value, tuple):
        return tuple(_deref(item, depth + 1) for item in value)
    return value


def _lane_summary(value: Any) -> Any:
    """One lane's overview: a list's head plus its total, else the value. The head's
    members are dereferenced like a page's rows (bounded: two items)."""
    if isinstance(value, (list, tuple)):
        return {'total': len(value), 'head': [_bound(_deref(item)) for item in value[:2]]}
    return _bound(_deref(value))


def _bound(value: Any, depth: int = 0) -> Any:
    """Bound a value for stdout: dicts/lists keep structure (bounded depth);
    everything else becomes its string form. Heavy payloads never reach here
    -- components record bounded summaries only. Depth 6: a lane page wraps
    rows in a structural layer over node/port lanes, so a scalar riding a
    preview page sits several layers deep."""
    if depth > 6:
        return '...'
    if isinstance(value, dict):
        bounded: Dict[str, Any] = {}
        for key, item in list(value.items())[:32]:
            if str(key) == 'history' and isinstance(item, (list, tuple)):
                # The curve channel (see HISTORY_PREVIEW_LIMIT): keep the
                # TAIL so a long run's curve shows the recent window, not a
                # frozen head.
                bounded[str(key)] = [_bound(point, depth + 1)
                                     for point in list(item)[-HISTORY_PREVIEW_LIMIT:]]
            else:
                bounded[str(key)] = _bound(item, depth + 1)
        return bounded
    if isinstance(value, (list, tuple)):
        return [_bound(v, depth + 1) for v in list(value)[:16]]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    # 控制句柄（dataloader/driver/challenger 的 source 口投影出组件实例本体）：
    # repr 是内存地址，对读者零信息；给出「是什么+属于谁」的摘要。
    if hasattr(value, 'node_id') and hasattr(value, 'port_value'):
        return f'<控制句柄：{type(value).__name__} {value.node_id}（source 口的组件引用，非数据）>'
    return str(value)[:256]


def _bounded_int(value: Any, name: str, default: int, *, minimum: int = 0,
                 maximum: Optional[int] = None) -> int:
    try:
        result = int(value if value is not None else default)
    except (TypeError, ValueError):
        raise GraphValidationError(f'{name}: 需要整数，得到 {value!r}') from None
    if result < minimum or maximum is not None and result > maximum:
        top = f'..{maximum}' if maximum is not None else ''
        raise GraphValidationError(f'{name}: 需要在 {minimum}{top} 范围内，得到 {result}')
    return result


def _optional_int(value: Any, name: str) -> Optional[int]:
    if value is None:
        return None
    try:
        result = int(value)
    except (TypeError, ValueError):
        raise GraphValidationError(f'{name}: 需要整数，得到 {value!r}') from None
    if result < 0:
        # A negative steps used to fall through as None = run unbounded: a typo the user cannot
        # see, since the run just never stops. Reject it the same way a non-integer is rejected.
        raise GraphValidationError(f'{name}: 需要非负整数，得到 {value!r}')
    return result


def _remote_target(resource: Any) -> Optional[RemoteTarget]:
    """The session's server endpoint, or None when the resource page is not in remote mode."""
    if resource.mode != 'remote':
        return None
    return RemoteTarget(server_url=resource.server_url, server_api_key=resource.server_api_key)


def _bootstrap(declaration: Dict[str, Any]) -> None:
    """Bring up the ALWAYS-ray runtime and declare the graph's device groups.

    Local: the resource page's cards become the process's visible GPUs (ray
    maps its slots onto them). Cluster: attach to the given address; groups
    are numbered over the announced GPU count. The numeric components' CPU
    group rides along -- every group must exist here because twinkle only
    declares groups at init time.
    """
    import os

    graph = Graph.from_declaration(declaration)
    plan = plan_device_groups(graph)
    import twinkle
    from twinkle import DeviceGroup, Platform

    # One namespace PER SESSION PROCESS, in every mode: actor names are deterministic (remote
    # class + call site), and sessions that share one ray runtime would collide on the first named
    # actor. They share one whenever this process attaches instead of starting its own: a cluster
    # address, or the local runtime already running on the machine (a remote session beside its
    # twinkle-server, whose cluster ray.init finds). The pid keeps the namespace unique yet
    # traceable in logs; twinkle reads it when it names and looks up actors (TWINKLE_RAY_NAMESPACE).
    os.environ['TWINKLE_RAY_NAMESPACE'] = f'webui_session_{os.getpid()}'

    if graph.resource.mode == 'remote':
        # mode='remote': the model / sampler engines are served objects, so no local GPU group
        # is declared and no card is made visible. The local ray runtime still boots for the
        # resident CPU-side components (the numeric group); the client transport is bound HERE,
        # so a dead server fails the session loudly at bootstrap instead of at the first node
        # build. The env vars double as the documented fallback every later client object
        # (the sampler over the same context) reads.
        from twinkle_client import init_twinkle_client

        target = _remote_target(graph.resource)
        os.environ['TWINKLE_SERVER_URL'] = target.server_url
        if target.server_api_key:
            os.environ['TWINKLE_SERVER_TOKEN'] = target.server_api_key
        init_twinkle_client(base_url=target.server_url,
                            api_key=target.server_api_key or None)
        device_groups = [DeviceGroup(name=NUMERIC_GROUP, ranks=1, device_type='CPU')]
        twinkle.initialize(mode='ray', nproc_per_node=1, groups=device_groups,
                           name='webui_session')
        print(f'[workflow-bootstrap] remote target: {target.server_url!r} '
              f'(served engines; CPU-only local runtime)', file=sys.stderr)
        return
    if graph.resource.mode == 'cluster':
        # RAY_ADDRESS makes twinkle.initialize attach to the cluster instead of starting one; the
        # workers inherit this process's env (PYTHONPATH included), so a dev checkout that is not
        # pip-installed on the nodes still imports there.
        os.environ['RAY_ADDRESS'] = graph.resource.cluster_address
    else:
        # Ray's local slots map onto exactly the selected physical cards.
        os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(str(card) for card in graph.resource.cards)
    device_groups = [
        DeviceGroup(name=group.name, ranks=list(group.ranks),
                    device_type=Platform.get_platform().__name__,
                    gpus_per_worker=group.gpus_per_worker, shared=False)
        for group in plan.groups]
    device_groups.append(DeviceGroup(name=NUMERIC_GROUP, ranks=1, device_type='CPU'))
    twinkle.initialize(
        mode='ray',
        nproc_per_node=plan.nproc_per_node,
        groups=device_groups,
        name='webui_session',
    )
    # The CPU group's ranks stay the integer process count (twinkle's
    # DeviceGroup contract); the GPU groups carry explicit rank lists.
    print(f'[workflow-bootstrap] device groups: '
          f'{[(group.name, group.ranks, group.gpus_per_worker) for group in device_groups]}',
          file=sys.stderr)


def main(argv: Optional[List[str]] = None) -> int:
    """The resident session process entry.

    Reads JSON commands from stdin (one per line), writes ``[workflow]``-prefixed
    JSON events and command replies to stdout, logs to stderr. The process ends
    at EOF (the frontend closed the session) with a final released state.

    Usage: ``python -m swift.dev.webui.session graph.json``.
    """
    declaration: Optional[Dict[str, Any]] = None
    output_dir = 'output'
    argv = list(sys.argv[1:] if argv is None else argv)
    args = [arg for arg in argv if not arg.startswith('--')]
    if args:
        with open(args[0], encoding='utf-8') as f:
            declaration = json.load(f)
    if not declaration:
        print('usage: python -m swift.dev.webui.session graph.json',
              file=sys.stderr)
        return 2
    try:
        _bootstrap(declaration)
        session = GraphSession(declaration, output_dir=output_dir)
    except Exception as exc:  # noqa: BLE001
        # A bootstrap failure -- an invalid declaration the graph gate rejects
        # (e.g. a v4 graph, which this webui does not run) or a runtime that
        # cannot start -- must ride the stdout protocol as a loud diagnostic,
        # not a silent EOF. The frontend only parses [workflow] lines; a crash
        # to stderr would leave it watching a dead pipe with no error. Emit one
        # error event on the protocol channel, then exit cleanly non-zero.
        import traceback
        traceback.print_exc()
        sys.stdout.write(PREFIX + json.dumps(
            {'event': 'error', 'stage': 'bootstrap', 'error': str(exc)},
            ensure_ascii=False, default=str) + '\n')
        sys.stdout.flush()
        return 1
    session.emit('session', state='idle', nodes=len(session._graph.nodes))
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            cmd = json.loads(line)
        except ValueError:
            reply = {'event': 'reply', 'ok': False, 'error': 'malformed command line'}
        else:
            if not isinstance(cmd, dict):
                # A legal JSON non-object ([] / null / 123 / "str") has no .get; reject it
                # cleanly instead of an uncaught AttributeError killing the resident session
                # mid-protocol (the frontend would see stdout EOF, not a diagnostic).
                reply = {'event': 'reply', 'ok': False,
                         'error': 'command must be a JSON object'}
            else:
                op = str(cmd.get('op', cmd.get('command', '')))
                try:
                    result = session.command(cmd)
                except (GraphValidationError, ComponentError, DAGError) as exc:
                    # A validation / control error is a clean reply, not a dead session: an
                    # illegal preview window (GraphValidationError) or a component misuse must
                    # leave the process driving the next command, so the error rides the reply.
                    result = {'ok': False, 'error': str(exc)}
                reply = {'event': 'reply', 'op': op,
                         'request_id': str(cmd.get('request_id', '')), **result}
        try:
            sys.stdout.write(PREFIX + json.dumps(reply, ensure_ascii=False, default=str) + '\n')
            sys.stdout.flush()
        except Exception:
            break
        if session.state == 'released':
            break
    if session.state != 'released':
        session._release()
    session._executor.shutdown(wait=True)
    # The session always boots ray (_bootstrap). Tear the runtime down explicitly instead of
    # leaving it to interpreter shutdown, where the CUDA/NCCL C-extension cleanup races the
    # ray actor teardown and segfaults the driver on exit. _release already released the
    # resident actors; this stops the local ray runtime so the process exits cleanly.
    try:
        import twinkle
        twinkle.shutdown()
    except Exception:  # noqa: BLE001
        pass
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
