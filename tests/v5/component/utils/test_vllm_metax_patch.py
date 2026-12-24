# Copyright (c) ModelScope Contributors. All rights reserved.
import importlib
import sys
from importlib.machinery import ModuleSpec
from types import ModuleType

from swift.utils import import_utils


def _fake_vllm_metax(monkeypatch):
    fake_pkg = ModuleType('vllm_metax')
    fake_pkg.__spec__ = ModuleSpec('vllm_metax', None)
    monkeypatch.setitem(sys.modules, 'vllm_metax', fake_pkg)
    monkeypatch.setattr(import_utils, '_vllm_metax_patch_applied', False)
    return fake_pkg


def test_ensure_vllm_metax_patch_prefers_register_out_of_tree(monkeypatch):
    fake_pkg = _fake_vllm_metax(monkeypatch)
    calls = []
    fake_pkg.register_out_of_tree = lambda: calls.append('register')
    monkeypatch.setattr(importlib, 'import_module', lambda name: fake_pkg)

    import_utils.ensure_vllm_metax_patch()
    import_utils.ensure_vllm_metax_patch()
    assert calls == ['register']
    assert 'vllm_metax.patch' not in sys.modules


def test_ensure_vllm_metax_patch_falls_back_to_patch_import(monkeypatch):
    fake_pkg = _fake_vllm_metax(monkeypatch)
    calls = []

    def fake_import_module(name):
        if name == 'vllm_metax':
            return fake_pkg
        calls.append(name)
        module = ModuleType(name)
        sys.modules[name] = module
        return module

    monkeypatch.setattr(importlib, 'import_module', fake_import_module)

    import_utils.ensure_vllm_metax_patch()
    import_utils.ensure_vllm_metax_patch()
    assert calls == ['vllm_metax.patch']


def test_ensure_vllm_metax_patch_noop_without_package(monkeypatch):
    monkeypatch.setattr(import_utils, '_vllm_metax_patch_applied', False)
    monkeypatch.setattr(import_utils, 'is_vllm_metax_available', lambda: False)
    import_utils.ensure_vllm_metax_patch()
    assert import_utils._vllm_metax_patch_applied is False
