# Copyright (c) ModelScope Contributors. All rights reserved.
"""S18-1: a parameter the webui node declares must reach the object it configures (or be refused)."""
import json
import os
from types import SimpleNamespace

import pytest

from swift.dev.webui.component import ComponentError
from swift.dev.webui.components.data import DataloaderComponent, StreamingDriverComponent
from swift.dev.webui.components.training import CheckpointStage, WeightSyncStage
from swift.dev.webui.components.resources import ApiEndpointComponent


def test_api_endpoint_reads_its_key_from_the_named_env_var(monkeypatch):
    """S18-1 (a): ``api_key_env`` and ``timeout`` were declared and never read (the key was the literal "EMPTY").

    Kills: the env lookup dropped (``api_key`` is "EMPTY" although the variable is set), or an unset variable
    building the endpoint anyway. Reverse: restore ``api_key = "EMPTY"`` -> the first assertion fails.
    """
    params = {'base_url': 'http://127.0.0.1:8100/v1', 'model': 'm', 'api_key_env': 'SWIFT_UT_TEST_KEY'}

    monkeypatch.delenv('SWIFT_UT_TEST_KEY', raising=False)
    with pytest.raises(ComponentError, match='SWIFT_UT_TEST_KEY'):
        ApiEndpointComponent('api', params).build({})

    monkeypatch.setenv('SWIFT_UT_TEST_KEY', 'sk-test')
    client = ApiEndpointComponent('api', params).build({})
    # The binding constructs twinkle_agentic's OpenAI wrapper; the key rides its
    # inner SDK client (``_client``), not a wrapper-level attribute.
    assert client._client.api_key == 'sk-test'


class _Engine:
    """Stands in for ``CheckpointEngineManager``: records the constructor fields it was given."""

    def __init__(self, model, sampler, rpc_timeout=30):
        self.kwargs = {'model': model, 'sampler': sampler, 'rpc_timeout': rpc_timeout}


def test_weight_sync_passes_sync_config_to_the_engine_or_refuses_it(monkeypatch):
    """S18-1 (b): ``sync_config`` was declared on the weight_sync node and never read.

    Kills: ``sync_config`` dropped (the engine is built with its default ``rpc_timeout``); an unknown name
    accepted and silently ignored by the engine. Reverse: drop ``**sync_config`` from the constructor call ->
    the first assertion fails; drop ``_reject_unknown_kwargs`` -> the ``interval`` row stops raising.
    """
    monkeypatch.setattr('twinkle.checkpoint_engine.CheckpointEngineManager', _Engine)
    model, sampler = object(), object()

    stage = WeightSyncStage('sy', {'sync_config': {'rpc_timeout': 99}})
    manager = stage._manager_for(model, sampler)
    assert manager.kwargs['rpc_timeout'] == 99 and manager.kwargs['model'] is model
    assert stage._manager_for(model, sampler) is manager  # one resident engine per (model, sampler) pair

    with pytest.raises(ComponentError, match='interval'):
        WeightSyncStage('sy', {'sync_config': {'interval': 3}})._manager_for(model, sampler)


def test_dataloader_forwards_shuffle_and_scopes_drop_last_to_rows(monkeypatch):
    """S18-1 (d): ``shuffle`` and ``drop_last`` were declared on the dataloader node and never read.

    Kills: either knob dropped. Reverse: remove ``shuffle=shuffle`` from either builder call -> red.
    """
    import swift.dev.builder as builder

    built = {}
    monkeypatch.setattr(
        builder, 'build_prompt_dataloader',
        lambda prompts, extras, **kwargs: built.setdefault('prompts', kwargs))
    monkeypatch.setattr('twinkle.dataloader.DataLoader', lambda dataset, **kwargs: built.setdefault('rows', kwargs))
    monkeypatch.setattr('twinkle.dataset.Dataset', lambda *args, **kwargs: None)
    monkeypatch.setattr('twinkle.dataset.DatasetMeta', lambda **kwargs: None)

    prompts = {'data': {'prompts': [[{'role': 'user', 'content': 'q'}]]}}
    DataloaderComponent('dl', {'shuffle': False}).start(prompts)
    assert built['prompts']['shuffle'] is False

    rows = {'data': {'prompts': [[{'role': 'user', 'content': 'q'}]], 'rows': [{'messages': []}]}}
    DataloaderComponent('dl', {'source': 'rows', 'shuffle': True, 'drop_last': True}).start(rows)
    assert built['rows']['shuffle'] is True and built['rows']['drop_last'] is True

    # the prompts face must not drop a (partial) batch of prompts
    with pytest.raises(ComponentError, match='drop_last applies to source=rows'):
        DataloaderComponent('dl', {'drop_last': True}).start(prompts)


def test_streaming_driver_refuses_training_side_rl_fields():
    """S18-1 (c): ``rl_config`` on the streaming driver read only ``num_generations``; the rest of the panel's dict
    was dropped. The driver now refuses every RLConfig field it does not read (the completion budget itself is
    mapped by ``test_rollout_sampling_params_shares_the_infer_mapping``).

    Kills: a training-side field (loss, beta) accepted and ignored. Reverse: delete the ``dead`` check ->
    ``ComponentError`` is not raised.
    """
    driver = StreamingDriverComponent(
        'sd', {'rl_config': {'num_generations': 4, 'max_completion_length': 3072, 'beta': 0.1}})
    # Many-port inputs arrive as (slot, value) pairs -- the loop's slot_values contract.
    inputs = {'engine': [('s', object())], 'prompts': SimpleNamespace(type='dataloader', obj=object())}
    with pytest.raises(ComponentError, match="'beta'"):
        driver._build_driver(inputs)


def test_checkpoint_default_location_is_one_spelling_shared_with_the_presets(tmp_path, monkeypatch):
    """S18-2: the webui presets hard-coded the merge nodes' adapter path as ``output/checkpoint-final``,
    but the checkpoint stage writes ``output/checkpoints/checkpoint`` -- every preset's merge read a path no
    node produced.

    Kills: the stage's default drifting from the declared constants; the presets spelling the path by
    hand again. Reverse: change ``CHECKPOINT_DEFAULT_NAME`` -> the first assertion fails; copy
    ``output/checkpoints/...`` back into ``presets.ts`` -> the second one fails.
    """
    from pathlib import Path

    from swift.dev.webui.registry import CHECKPOINT_DEFAULT_NAME, CHECKPOINT_DEFAULT_OUTPUT_DIR

    class _Model:

        model_id = 'org/base'

        def save(self, name, output_dir=None, save_optimizer=False):
            path = Path(output_dir) / name
            path.mkdir(parents=True, exist_ok=True)
            return str(path)

    monkeypatch.chdir(tmp_path)
    artifact = CheckpointStage('ck', {}).invoke({'model': _Model()}, [])['artifact']
    assert (tmp_path / CHECKPOINT_DEFAULT_OUTPUT_DIR / CHECKPOINT_DEFAULT_NAME).is_dir()
    assert CHECKPOINT_DEFAULT_OUTPUT_DIR == 'output/checkpoints' and CHECKPOINT_DEFAULT_NAME == 'checkpoint'
    # the artifact names the model it was saved from (the base a merge folds the adapter into)
    assert artifact['model_id'] == 'org/base'
    # a handle that exposes no origin records none: the consumer refuses instead of guessing
    bare = SimpleNamespace(save=lambda name, output_dir=None, save_optimizer=False: str(tmp_path))
    assert 'model_id' not in CheckpointStage('ck', {}).invoke({'model': bare}, [])['artifact']

    # the frontend presets spell no path for the merge: it reads the wired checkpoint artifact
    presets = Path(__file__).resolve().parents[4] / 'ms-webui' / 'webui' / 'src' / 'pages' / 'workflow' / 'presets.ts'
    if presets.is_file():  # not a skip: a sibling checkout is not something this test may stay silent about
        text = presets.read_text()
        assert 'output/checkpoints' not in text, 'presets.ts spells the checkpoint path by hand again'
        assert "'merge_config'" not in text, 'presets.ts spells the merge inputs by hand again'
        assert text.count("', 'merge', X[") == 7, 'a preset lost or gained its merge node'


def test_merge_folds_the_wired_checkpoint_into_the_base_it_records(monkeypatch, tmp_path):
    """P14: the merge node read its wired ARTIFACT as the BASE model, while every preset wires the
    checkpoint stage's adapter directory there -- the merge loaded an adapter directory as a base.
    The rule is the CLI's (`swift export --model <base> --adapters <checkpoint>`): the wired artifact
    is ``--adapters``, and ``--model`` is the base the checkpoint records.

    PLAN (case | input | expected | failure it kills):
    wired        | artifact {path, model_id}                 | model = model_id, adapters = [path] | the adapter directory read as the base
    listed       | merge_config.adapters = 'a, b', model = m | those; the artifact ignored        | a hand-listed merge overruled by the wiring
    no base      | artifact without model_id                 | ComponentError naming merge_config.model | merging into a guessed base
    no adapters  | no artifact, no merge_config.adapters     | ComponentError                      | a merge with nothing to fold
    Reverse: base_path = artifact['path'] -> the first case's model assertion fails.
    """
    from swift.dev.recipe.export import merge_lora
    from swift.dev.webui.components.tasks import MergeTask

    calls = []

    class _Merger:

        def __init__(self, model_config, tuner_config, output_dir=None, **kwargs):
            calls.append((model_config.model, list(tuner_config.adapters), kwargs))

        def run(self, output_dir):
            # The real Merger is idempotent (its skip() leaves an existing directory untouched);
            # the test reuses out_dir across the wired/listed cases, so the fake must tolerate it.
            os.makedirs(output_dir, exist_ok=True)
            return output_dir

    monkeypatch.setattr(merge_lora, 'Merger', _Merger)
    out_dir = tmp_path / 'merged'
    artifact = {'path': 'ckpt/dir', 'format': 'native', 'model_id': 'org/base'}

    out = MergeTask('m', {'output_dir': str(out_dir)}).run({'artifact': artifact})
    assert calls == [('org/base', ['ckpt/dir'], {})]
    assert out == {'model': {'path': str(out_dir), 'format': 'model'}}

    listed = {'output_dir': str(out_dir), 'merge_config': {'adapters': 'a, b', 'model': 'other/base'}}
    MergeTask('m', listed).run({'artifact': artifact})
    assert calls[-1] == ('other/base', ['a', 'b'], {})

    with pytest.raises(ComponentError, match='merge_config.model'):
        MergeTask('m', {'output_dir': str(out_dir)}).run({'artifact': {'path': 'ckpt/dir'}})
    with pytest.raises(ComponentError, match='adapters'):
        MergeTask('m', {'output_dir': str(out_dir)}).run({})


def test_checkpoint_artifact_names_its_base_for_an_ordinary_training_handle(tmp_path):
    """The ckpt->merge chain must not need a hand-spelled base for an ordinary model node.

    ``model_id`` used to come only from ``getattr(model, 'model_id')``. The training models set it in
    ``__init__``, but under ray the driver-side handle never runs ``__init__``, so the attribute read
    as None. Every ordinary policy node therefore produced an artifact without a base, and the wired
    merge refused with "the wired ARTIFACT records none" -- while the checkpoint on disk named its
    own base all along (PEFT's ``base_model_name_or_path``).

    PLAN (case | input | expected | failure it kills):
    adapter dir  | handle without model_id, adapter_config.json | model_id = base_model_name_or_path | ckpt->merge refusing on a self-describing checkpoint
    explicit     | handle WITH model_id                         | the handle's value wins            | the fallback overruling an explicit origin
    remote/absent| twinkle:// URI, missing dir, ''              | no model_id, no raise              | reading a server-side path locally
    Reverse: drop the _saved_base_model fallback -> the adapter case fails.
    """
    from swift.dev.webui.components.training import _checkpoint_artifact

    class _Handle:
        pass

    adapter_dir = tmp_path / 'adapter'
    adapter_dir.mkdir()
    (adapter_dir / 'adapter_config.json').write_text(json.dumps({'base_model_name_or_path': 'org/base'}))
    assert _checkpoint_artifact(str(adapter_dir), _Handle())['model_id'] == 'org/base'

    class _Explicit:
        model_id = 'org/handle-base'

    assert _checkpoint_artifact(str(adapter_dir), _Explicit())['model_id'] == 'org/handle-base'

    for path in ('twinkle://store/ckpt', str(tmp_path / 'missing'), ''):
        assert 'model_id' not in _checkpoint_artifact(path, _Handle())
