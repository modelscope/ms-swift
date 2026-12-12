# Copyright (c) ModelScope Contributors. All rights reserved.
"""A parameter the webui node declares must reach the object it configures, or be refused."""
import json
import os
import pytest
from types import SimpleNamespace

from swift.dev.webui.component import ComponentError
from swift.dev.webui.components.data import DataloaderComponent, StreamingDriverComponent
from swift.dev.webui.components.resources import ApiEndpointComponent
from swift.dev.webui.components.training import CheckpointStage, WeightSyncStage


def test_api_endpoint_reads_its_key_from_the_named_env_var(monkeypatch):
    """The API key comes from the named env var; an unset variable refuses the build."""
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
    """``sync_config`` reaches the engine constructor; an unknown name is refused, not ignored."""
    monkeypatch.setattr('twinkle.checkpoint_engine.CheckpointEngineManager', _Engine)
    model, sampler = object(), object()

    stage = WeightSyncStage('sy', {'sync_config': {'rpc_timeout': 99}})
    manager = stage._manager_for(model, sampler)
    assert manager.kwargs['rpc_timeout'] == 99 and manager.kwargs['model'] is model
    assert stage._manager_for(model, sampler) is manager  # one resident engine per (model, sampler) pair

    with pytest.raises(ComponentError, match='interval'):
        WeightSyncStage('sy', {'sync_config': {'interval': 3}})._manager_for(model, sampler)


def test_dataloader_forwards_shuffle_and_scopes_drop_last_to_rows(monkeypatch):
    """``shuffle`` reaches both builder faces; ``drop_last`` applies to source=rows only."""
    import swift.dev.builder as builder

    built = {}
    monkeypatch.setattr(builder, 'build_prompt_dataloader',
                        lambda rows, **kwargs: built.setdefault('prompts', dict(kwargs, rows=rows)))
    monkeypatch.setattr('twinkle.dataloader.DataLoader', lambda dataset, **kwargs: built.setdefault('rows', kwargs))
    monkeypatch.setattr('twinkle.dataset.Dataset', lambda *args, **kwargs: None)
    monkeypatch.setattr('twinkle.dataset.DatasetMeta', lambda **kwargs: None)

    # the prompts face feeds the builder the RAW rows (prompt_row strips the assistant tail and
    # keeps the reward columns at draw time); 'prompts' is only the pre-stripped message view
    prompts = {
        'data': {
            'prompts': [[{
                'role': 'user',
                'content': 'q'
            }]],
            'rows': [{
                'messages': [{
                    'role': 'user',
                    'content': 'q'
                }]
            }]
        }
    }
    DataloaderComponent('dl', {'shuffle': False}).start(prompts)
    assert built['prompts']['shuffle'] is False
    assert built['prompts']['rows'] is prompts['data']['rows']

    rows = {'data': {'prompts': [[{'role': 'user', 'content': 'q'}]], 'rows': [{'messages': []}]}}
    DataloaderComponent('dl', {'source': 'rows', 'shuffle': True, 'drop_last': True}).start(rows)
    assert built['rows']['shuffle'] is True and built['rows']['drop_last'] is True

    # the prompts face must not drop a (partial) batch of prompts
    with pytest.raises(ComponentError, match='drop_last applies to source=rows'):
        DataloaderComponent('dl', {'drop_last': True}).start(prompts)


def test_streaming_driver_refuses_training_side_rl_fields():
    """The streaming driver refuses every RLConfig field it does not read; a training-side field
    (loss, beta) must not be accepted and silently ignored."""
    driver = StreamingDriverComponent('sd',
                                      {'rl_config': {
                                          'num_generations': 4,
                                          'max_completion_length': 3072,
                                          'beta': 0.1
                                      }})
    # Many-port inputs arrive as (slot, value) pairs -- the loop's slot_values contract.
    inputs = {'engine': [('s', object())], 'prompts': SimpleNamespace(type='dataloader', obj=object())}
    with pytest.raises(ComponentError, match="'beta'"):
        driver._build_driver(inputs)


def test_checkpoint_default_location_is_one_spelling_shared_with_the_presets(tmp_path, monkeypatch):
    """The checkpoint stage's default location is the declared constants, shared with the frontend
    presets -- which must read the wired artifact, not spell the path by hand."""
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
        import re

        text = presets.read_text()
        assert 'output/checkpoints' not in text, 'presets.ts spells the checkpoint path by hand again'
        assert "'merge_config'" not in text, 'presets.ts spells the merge inputs by hand again'
        # ms-webui 3c00b4e folded the inline merge nodes into one shared helper
        # (`const merge = (id) => ({ id, type: 'merge' })`, no params); check the merge nodes
        # semantically: one helper spells them all, and every preset reaches it exactly once.
        helper = re.search(r'const merge\s*=\s*\([^)]*\)\s*(?::\s*Spec\s*)?=>\s*\(\{(.*?)\}\)', text, re.S)
        assert helper, 'presets.ts lost the shared merge helper'
        assert re.search(r"type:\s*'merge'", helper.group(1)), 'the merge helper no longer builds merge nodes'
        assert 'params' not in helper.group(1), 'the merge helper spells node params by hand again'
        assert len(re.findall(r"type:\s*'merge'", text)) == 1, 'a preset spells its own merge node again'

        # top-level declaration chunks (indented inner declarations do not start a chunk)
        starts = [(m.start(), m.group(1))
                  for m in re.finditer(r'^(?:export\s+)?(?:const|function)\s+(\w+)', text, re.M)]
        chunks = {
            name: text[pos:(starts[i + 1][0] if i + 1 < len(starts) else len(text))]
            for i, (pos, name) in enumerate(starts)
        }
        merge_calls = lambda chunk: len(re.findall(r'(?<![\w.])merge\(', chunk))  # noqa: E731
        tail = chunks['offlineTail']
        assert merge_calls(tail) == 1 and re.search(r"'lora'\s*\?[^\n]*merge\(", tail), \
            'offlineTail lost its lora-branch merge node'
        defs = re.search(r'PRESET_DEFS:\s*PresetDef\[\]\s*=\s*\[([^\]]*)\]', text)
        assert defs, 'presets.ts lost PRESET_DEFS'
        names = [n.strip() for n in defs.group(1).split(',') if n.strip()]
        assert names, 'PRESET_DEFS is empty'
        for name in names:
            assert name in chunks, f'preset {name} has no declaration'
            chunk = chunks[name]
            if re.search(r'=\s*supervised\(', chunk):  # factory-built presets share supervised's tail
                chunk = chunks['supervised']
            reached = merge_calls(chunk) + len(re.findall(r'(?<![\w.])offlineTail\(', chunk))
            assert reached == 1, f'preset {name} lost or gained its merge node'
        # every merge node reads the WIRED checkpoint artifact (ckpt.artifact -> merge.artifact)
        for arg in re.findall(r"(?<![\w.])merge\((`[^`]+`|'[^']+')\)", text):
            edge = f"E({arg.replace('_merge', '_ckpt')}, 'artifact', {arg}, 'artifact')"
            assert edge in text, f'merge node {arg} no longer reads the wired checkpoint artifact'


def test_merge_folds_the_wired_checkpoint_into_the_base_it_records(monkeypatch, tmp_path):
    """The wired checkpoint ARTIFACT is ``--adapters``; ``--model`` is the base the checkpoint
    records (the CLI's rule). A hand-listed merge_config overrules the wiring; a missing base or
    missing adapters is refused."""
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
    """``model_id`` falls back to the adapter's ``base_model_name_or_path`` when the handle has none
    (a ray driver-side handle never runs ``__init__``); an explicit handle value wins, and
    remote/absent paths record none without raising."""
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
