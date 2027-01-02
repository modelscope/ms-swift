import os
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

from swift.utils.tb_utils import plot_images


class TestTBUtils(unittest.TestCase):

    def test_plot_images_with_relative_tensorboard_dir(self):
        event_file = 'events.out.tfevents.test'
        tb_dir = 'runs'
        event_path = os.path.join(tb_dir, event_file)
        matplotlib = types.ModuleType('matplotlib')
        pyplot = types.ModuleType('matplotlib.pyplot')
        matplotlib.pyplot = pyplot

        with patch.dict(sys.modules, {'matplotlib': matplotlib, 'matplotlib.pyplot': pyplot}), \
                patch('swift.utils.tb_utils.os.path.exists', return_value=True), \
                patch('swift.utils.tb_utils.os.makedirs'), \
                patch('swift.utils.tb_utils.os.walk', return_value=[(tb_dir, [], [event_file])]), \
                patch('swift.utils.tb_utils.read_tensorboard_file', return_value={}) as mock_read:
            plot_images('images', tb_dir)

        mock_read.assert_called_once_with(event_path)

    def test_plot_images_merges_all_event_files(self):
        matplotlib = types.ModuleType('matplotlib')
        pyplot = types.ModuleType('matplotlib.pyplot')
        matplotlib.pyplot = pyplot
        ax = MagicMock()
        pyplot.subplots = MagicMock(return_value=(None, ax))
        pyplot.savefig = MagicMock()
        pyplot.close = MagicMock()

        walk = [
            ('runs/run1', [], ['events.out.tfevents.1']),
            ('runs/run2', [], ['events.out.tfevents.2']),
        ]
        with patch.dict(sys.modules, {'matplotlib': matplotlib, 'matplotlib.pyplot': pyplot}), \
                patch('swift.utils.tb_utils.os.path.exists', return_value=True), \
                patch('swift.utils.tb_utils.os.makedirs'), \
                patch('swift.utils.tb_utils.os.walk', return_value=walk), \
                patch('swift.utils.tb_utils.read_tensorboard_file', side_effect=[
                    {'loss': [{'step': 1, 'value': 1.0}, {'step': 3, 'value': 0.5}]},
                    {'loss': [{'step': 2, 'value': 0.8}], 'acc': [{'step': 1, 'value': 0.6}]},
                ]) as mock_read:
            plot_images('images', 'runs')

        self.assertEqual(mock_read.call_count, 2)
        self.assertEqual({call.args[0] for call in mock_read.call_args_list}, {
            os.path.join('runs/run1', 'events.out.tfevents.1'),
            os.path.join('runs/run2', 'events.out.tfevents.2'),
        })
        self.assertEqual(pyplot.savefig.call_count, 2)
        plotted = [call.args[1] for call in ax.plot.call_args_list]
        self.assertEqual(plotted, [[1.0, 0.8, 0.5]])


if __name__ == '__main__':
    unittest.main()
