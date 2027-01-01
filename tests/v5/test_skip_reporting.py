# Copyright (c) ModelScope Contributors. All rights reserved.
import os
import pytest
import subprocess
import sys
from pathlib import Path


def test_module_skip_reporting(tmp_path):
    """Strict mode must catch a skipped module and distinguish it from a missing engine."""
    (tmp_path / 'test_missing.py').write_text("import pytest\npytest.skip('missing data', allow_module_level=True)\n")
    (tmp_path / 'test_optional.py').write_text("""\
import sys
import pytest

sys.modules['sglang'] = None
pytestmark = pytest.mark.requires_sglang

def test_engine():
    pytest.fail('the missing engine should have been skipped')
""")
    env = dict(
        os.environ,
        PYTHONPATH=str(Path(__file__).resolve().parents[2]),
        PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',
        PYTEST_PLUGINS='',
        PYTEST_ADDOPTS='',
        SWIFT_UT_STRICT_SKIP='1',
        CUDA_VISIBLE_DEVICES='')
    cmd = [sys.executable, '-m', 'pytest', '-p', 'tests.v5.conftest', '-p', 'no:cacheprovider', '-q', '.']
    result = subprocess.run(
        cmd, cwd=tmp_path, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
    assert result.returncode == pytest.ExitCode.TESTS_FAILED, result.stdout
    assert 'skips [whole_file]: 1' in result.stdout, result.stdout
    assert 'skips [capability]: 1' in result.stdout, result.stdout
