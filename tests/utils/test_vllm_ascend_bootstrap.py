# Copyright (c) ModelScope Contributors. All rights reserved.
import subprocess
import sys
import textwrap


def test_megatron_registers_vllm_ops_before_importing_adaptor(tmp_path):
    package = tmp_path / 'vllm_ascend'
    package.mkdir()
    origin = package / '__init__.py'
    origin.touch()
    vendor = package / '_cann_ops_custom' / 'vendors' / 'custom_transformer'
    vendor.mkdir(parents=True)
    # Exercise the actual entrypoint in a fresh interpreter. Stop at the
    # Adaptor import, before it can initialize CANN or require an NPU.
    code = textwrap.dedent('''
        import builtins
        import importlib.util
        import os
        import sys
        from types import SimpleNamespace

        import swift
        import transformers.utils

        transformers.utils.is_torch_npu_available = lambda: True
        original_spec = importlib.util.find_spec
        def find_spec(name, *args, **kwargs):
            if name == 'vllm_ascend':
                return SimpleNamespace(origin=sys.argv[1])
            return original_spec(name, *args, **kwargs)
        importlib.util.find_spec = find_spec
        original_import = builtins.__import__
        class ReachedAdaptor(BaseException):
            pass
        def importing(name, *args, **kwargs):
            if name == 'megatron_adaptor':
                paths = os.environ.get('ASCEND_CUSTOM_OPP_PATH', '').split(':')
                assert sys.argv[2] in paths, 'vLLM custom OPP was not registered before Adaptor'
                assert 'swift.model' not in sys.modules, 'bootstrap imported the model package too early'
                raise ReachedAdaptor()
            return original_import(name, *args, **kwargs)
        builtins.__import__ = importing
        try:
            import swift.megatron
        except ReachedAdaptor:
            print('EARLY_OPP_BOOTSTRAP_PASS')
        else:
            raise AssertionError('Adaptor import was not reached')
    ''')
    result = subprocess.run(
        [sys.executable, '-c', code, str(origin), str(vendor)], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'EARLY_OPP_BOOTSTRAP_PASS' in result.stdout


def test_custom_op_bootstrap_preserves_existing_vendors(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from swift.utils import import_utils

    package = tmp_path / 'vllm_ascend'
    vendor = package / '_cann_ops_custom' / 'vendors' / 'custom_transformer'
    vendor.mkdir(parents=True)
    original_spec = import_utils.importlib.util.find_spec

    def find_spec(name, *args, **kwargs):
        if name == 'vllm_ascend':
            return SimpleNamespace(origin=str(package / '__init__.py'))
        return original_spec(name, *args, **kwargs)

    monkeypatch.setattr(import_utils.importlib.util, 'find_spec', find_spec)
    monkeypatch.setenv('ASCEND_CUSTOM_OPP_PATH', '/existing/fla:/existing/user')
    import_utils._bootstrap_vllm_ascend_custom_opp_env()
    expected = f'{vendor}:/existing/fla:/existing/user'
    assert import_utils.os.environ['ASCEND_CUSTOM_OPP_PATH'] == expected
    import_utils._bootstrap_vllm_ascend_custom_opp_env()
    assert import_utils.os.environ['ASCEND_CUSTOM_OPP_PATH'] == expected
