import unittest
from pathlib import Path

from swift.rollout import multi_turns as package_multi_turns
from swift.rollout.multi_turn import MultiTurnScheduler
from swift.utils import import_external_file

PLUGIN_PATH = Path(__file__).resolve().parents[2] / 'examples/v4/train/grpo/plugin/treepo/tree_rollout_plugin.py'


class TestTreePOPlugin(unittest.TestCase):
    """Load the TreePO example plugin the same way swift rollout does."""

    def test_plugin_registers_scheduler(self):
        module = import_external_file(str(PLUGIN_PATH))
        scheduler_cls = module.TreeRolloutScheduler
        self.assertTrue(issubclass(scheduler_cls, MultiTurnScheduler))
        self.assertIs(package_multi_turns['tree_rollout_scheduler'], scheduler_cls)

    def test_registry_is_shared_with_package_export(self):
        module = import_external_file(str(PLUGIN_PATH))
        self.assertIs(module.multi_turns, package_multi_turns)


if __name__ == '__main__':
    unittest.main()
