# Copyright (c) ModelScope Contributors. All rights reserved.
# Custom callback plugin: load with --external_plugins, select with --callbacks.
from typing import Any, Dict, Optional

from swift.dev.callback import CallbackControl, CallbackState, TrainCallback
from swift.dev.utils.plugin import PluginRegistry
from swift.dev.utils import get_logger

logger = get_logger()


@PluginRegistry.register('callback', 'progress_printer')
class ProgressPrinterCallback(TrainCallback):
    """Log a heartbeat every 10 optimizer steps, plus the eval and end-of-run summaries."""

    def on_train_begin(self, state: CallbackState, control: CallbackControl) -> None:
        logger.info('[progress_printer] training started')

    def on_step_end(self, state: CallbackState, control: CallbackControl) -> None:
        if state.global_step % 10 == 0:
            logger.info(f'[progress_printer] step={state.global_step} epoch={state.epoch} loss={state.loss}')

    def on_evaluate(self,
                    state: CallbackState,
                    control: CallbackControl,
                    metrics: Optional[Dict[str, Any]] = None) -> None:
        logger.info(f'[progress_printer] eval at step {state.global_step}: {metrics}')

    def on_train_end(self, state: CallbackState, control: CallbackControl) -> None:
        logger.info(f'[progress_printer] training ended at step {state.global_step}; best={state.best_metric}')
