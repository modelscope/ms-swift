# Copyright (c) ModelScope Contributors. All rights reserved.
"""Invariants of the extension mechanism, asserted against the source instead of promised in prose.

Three ways a plugin system rots, so three tests:

1. A kind is declared and nothing ever reads it -- the extension point exists on paper only.
2. A Config offers a knob that names an implementation, and nothing consumes it. That is the failure
   mode dev inherited: eight legacy plugin fields survived the port as declarations with no reader, so
   ``--agent_template my_template`` parsed, ran, and did nothing. Such a field is allowed to exist, but
   only as a recorded decision with a reason.
3. A name string is handed to twinkle. twinkle's ``construct_class`` resolves a str through
   ``Plugin.load_plugin``, which only understands ``hf://`` / ``ms://`` ids and forces
   trust_remote_code -- so a swift plugin name would either miss or fetch something from a hub. swift
   resolves names itself and hands twinkle constructed objects (or classes).
"""
import dataclasses
import re
from pathlib import Path

import swift.dev
import swift.dev.callback  # noqa: F401 -- registers the `callback` kind, whose config_field is TrainConfig.callbacks
import swift.dev.config as configs
import swift.dev.builder.optimizer_plugins  # noqa: F401 -- registers the `param_groups` kind (TrainConfig.param_groups_plugins)
import swift.dev.reward  # noqa: F401 -- importing the declaring module is what registers its kind
from swift.dev.utils.plugin import PluginRegistry

DEV = Path(swift.dev.__file__).parent

#: Field names shaped like "pick an implementation by name", hence candidates for an extension point.
#: A heuristic on purpose: a new ``*_plugin`` / ``*_funcs`` / ``callbacks`` field must be classified
#: below, and this is what forces that instead of letting it slip in unread.
_LOOKS_LIKE_A_PLUGIN = re.compile(r'(^|_)(plugins?|funcs?|callbacks|metric)$')

#: Candidates whose names do not follow that shape but which do name an implementation.
_ALSO_CANDIDATES = set()

#: Consumed, but not through PluginRegistry -- with the consumer named, so the claim is checkable.
WIRED_ELSEWHERE = {
    ('PluginConfig', 'external_plugins'): 'PluginRegistry.load_configured imports every source it names',
    ('CheckpointConfig', 'trust_remote_plugins'): 'cli/parser.py::_restore_checkpoint_args gates the '
    'checkpoint-declared external_plugins import on it, instead of restoring them silently',
    ('TemplateConfig', 'loss_scale'): "builders/template.py passes it to legacy get_template, whose own "
    'loss_scale registry resolves the name',
    ('InferConfig', 'metric'): "run_infer reads infer_config.metric and hands it to compute_metric (a closed "
    "'acc' / 'rouge' choice, not a registry lookup)",
}

#: Declared and reaching NOTHING. Allowed, but each row states why -- an ignored knob must be a
#: decision, not a surprise. Deleting the field is what removes the row.
UNWIRED = {}


def config_classes():
    """dev's atomic Configs, by name."""
    return {
        name: obj
        for name, obj in vars(configs).items() if dataclasses.is_dataclass(obj) and isinstance(obj, type)
    }


def dev_sources(exclude=('tests', )):
    """dev's own modules -- the places a Config field can be consumed."""
    return [path for path in DEV.rglob('*.py') if not set(path.relative_to(DEV).parts) & set(exclude)]


def readers_of(field, *, owner=None, skip=('config', )):
    """Files that read this Config field, excluding the Config declarations themselves.

    ``owner`` qualifies the search with the Config's conventional variable name
    (``RuntimeConfig`` -> ``runtime_config.seed``), which is what tells two same-named fields on
    different Configs apart -- ``seed`` exists on both RuntimeConfig and TrainConfig, and an
    unqualified search credits one with the other's consumer.
    """
    prefix = rf'\b{re.escape(_config_variable(owner))}\.' if owner else r'\.'
    pattern = re.compile(prefix + re.escape(field) + r'\b')
    hits = []
    for path in dev_sources():
        if set(path.relative_to(DEV).parts) & set(skip):
            continue
        if pattern.search(path.read_text(encoding='utf-8')):
            hits.append(str(path.relative_to(DEV)))
    return hits


def _config_variable(config_name):
    """``RLConfig`` -> ``rl_config``: the name every recipe gives that Config."""
    return re.sub(r'(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])', '_', config_name).lower()


def candidate_fields():
    """(Config name, field) pairs that look like an extension point selector."""
    found = set(_ALSO_CANDIDATES)
    for name, config in config_classes().items():
        for field in dataclasses.fields(config):
            if _LOOKS_LIKE_A_PLUGIN.search(field.name):
                found.add((name, field.name))
    return found


def test_every_extension_point_is_selectable_and_consumed():
    """A declared kind must have a Config field that selects it, and a consumer that reads it.

    Otherwise the point exists only in the registry: nothing lets a user pick an implementation, and
    nothing would notice if they did.
    """
    assert PluginRegistry.KINDS, 'no plugin kinds are registered -- did the declaring module move?'
    by_name = config_classes()
    for kind in PluginRegistry.KINDS.values():
        assert kind.config_field, f'kind {kind.name!r} declares no config_field: nothing can select it.'
        owners = [
            name for name, config in by_name.items()
            if kind.config_field in {f.name
                                     for f in dataclasses.fields(config)}
        ]
        assert owners, (f'kind {kind.name!r} selects on {kind.config_field!r}, which no Config declares.')
        assert readers_of(kind.config_field), (f'kind {kind.name!r}: no dev module reads '
                                               f'{kind.config_field!r} -- the point is unreachable.')


def test_no_plugin_field_is_silently_ignored():
    """Every plugin-shaped Config field is either wired, or listed as unwired WITH a reason."""
    kind_fields = {kind.config_field for kind in PluginRegistry.KINDS.values()}
    unclassified = sorted(
        pair for pair in candidate_fields()
        if pair[1] not in kind_fields and pair not in WIRED_ELSEWHERE and pair not in UNWIRED)
    assert not unclassified, (f'these Config fields name an implementation but are classified nowhere: '
                             f'{unclassified}. Wire them to a plugin kind, or add them to UNWIRED with the '
                             f'reason they do nothing.')
    for pair, reason in {**WIRED_ELSEWHERE, **UNWIRED}.items():
        assert reason.strip(), f'{pair} needs a reason, not an empty string.'


def test_the_tables_still_describe_the_code():
    """Both tables rot the moment the code moves, so both are checked against it.

    A field that was wired since the row was written is the interesting direction: the row would keep
    claiming the knob does nothing long after it started working.
    """
    declared = {(name, field.name) for name, config in config_classes().items() for field in dataclasses.fields(config)}
    stale = sorted(pair for pair in {**WIRED_ELSEWHERE, **UNWIRED} if pair not in declared)
    assert not stale, f'these rows name Config fields that no longer exist: {stale}. Delete the rows.'

    for pair in WIRED_ELSEWHERE:
        assert readers_of(pair[1], owner=pair[0]), f'{pair} is listed as wired, but no dev module reads it.'
    now_wired = {pair: readers for pair in UNWIRED if (readers := readers_of(pair[1], owner=pair[0]))}
    assert not now_wired, (f'these fields are listed as doing nothing, but something reads them now: '
                           f'{now_wired}. Move them out of UNWIRED.')


#: twinkle setters that run their argument through ``construct_class`` (str -> hub download).
_TWINKLE_SETTERS = re.compile(r'\.(set_loss|set_template|set_processor|set_optimizer|set_lr_scheduler|add_metric)'
                              r'\(\s*[\'"]')


#: Call sites that hand a NAME to a twinkle_client HTTP handle, whose setters are name-typed by
#: design: a class cannot cross HTTP, so the server resolves the name in its own registry (e.g.
#: 'EmbeddingMetric' -> twinkle.metric.EmbeddingMetric). Nothing here reaches twinkle's local
#: construct_class/load_plugin, which is the misroute this test guards. Keyed by the call itself
#: rather than by the file, so a new misroute anywhere -- including in these same two files -- is
#: still caught; the local counterparts pass CLASS objects and are scanned normally.
_CLIENT_NAME_SETTERS = {
    "builder/remote.py:model.add_metric('EmbeddingMetric', is_training=True)":
        'model is the _RemoteModelAdapter over a twinkle_client MultiLoraTransformersModel handle '
        '(6e0b5cbbf renamed builders/ -> builder/).',
    "webui/components/training.py:model.add_metric('LossMetric', is_training=True, loss_key=loss_key)":
        'the isinstance(model, RemoteModel) branch: RemoteModel delegates add_metric to the '
        'twinkle_client handle, whose setter is name-typed (the keyed LossMetric crosses HTTP '
        'as its name beside the scalar loss_key).',
    'recipe/utils.py:sampler.set_template("SwiftTemplate", template_spec=spec)':
        'Under --mode remote, sampler is twinkle_client.sampler.vLLMSampler; its set_template is '
        'declared (template_cls: str) and posts the name to the server, which rebuilds the dev '
        "Template from the serialized TemplateSpec beside it. 6d82dd8ac switched the posted name "
        "to the server-registered 'SwiftTemplate' (builders/server_plugin.py::register sets "
        'twinkle.template.SwiftTemplate = Template at worker startup).',
}


def test_no_name_string_is_handed_to_twinkles_loader():
    """dev resolves plugin names itself; twinkle receives objects or classes, never a name.

    A str reaching ``construct_class`` is routed to ``Plugin.load_plugin``, which understands only
    ``hf://`` / ``ms://`` ids and forces trust_remote_code -- so a swift plugin name would fail to
    resolve, or worse, resolve to something fetched from a hub.
    """
    offenders, covered = [], set()
    for path in dev_sources():
        rel = path.relative_to(DEV).as_posix()
        for lineno, line in enumerate(path.read_text(encoding='utf-8').splitlines(), start=1):
            if not _TWINKLE_SETTERS.search(line):
                continue
            key = f'{rel}:{line.strip()}'
            if key in _CLIENT_NAME_SETTERS:
                covered.add(key)
                continue
            offenders.append(f'{rel}:{lineno}: {line.strip()}')
    message = ('these call sites hand twinkle a name string; resolve it to a class or instance '
               'first (PluginRegistry.get / .resolve), or -- if the receiver is a twinkle_client '
               'HTTP handle whose setter is name-typed by design -- add the call to '
               '_CLIENT_NAME_SETTERS with a reason:')
    assert not offenders, message + chr(10) + chr(10).join(offenders)
    # The allowlist rots the moment a call site is rewritten, and a stale entry would silently stop
    # covering anything while looking like a review decision.
    stale = sorted(set(_CLIENT_NAME_SETTERS) - covered)
    assert not stale, f'these _CLIENT_NAME_SETTERS entries match no line any more: {stale}. Delete them.'
    for key, reason in _CLIENT_NAME_SETTERS.items():
        assert reason.strip(), f'{key} needs a reason, not an empty string.'
