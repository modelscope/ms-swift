# Copyright (c) ModelScope Contributors. All rights reserved
"""The terminal face of a training run: a live rich panel on an interactive TTY, plain step lines
everywhere else. The run's log file always receives the plain text.

- Terminal (interactive stderr on the main process): a live panel -- progress bar, s/it and ETA,
  the current metrics table and the last eval -- refreshed on every optimizer step; every other
  ``swift.dev`` record scrolls above it in color instead of garbling it.
- Piped / redirected / rank > 0 / ``SWIFT_PLAIN_CONSOLE=1``: the one-line-per-logging-step format
  as before.
- ``<output_dir>/training.log``: plain text in both modes, step lines included.
"""
from __future__ import annotations

import logging
import os
import sys
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from swift.dev.utils.logger import get_logger

if TYPE_CHECKING:
    from swift.dev.config.train_config import TrainConfig

logger = get_logger()

#: Record extra marking a step line: the log file receives it, the panel's console handler drops
#: it (the panel already shows the same numbers).
STEP_LINE = 'swift_dev_step_line'

#: The panel's first metrics, in this order; every other numeric record key follows by name.
_CORE_METRICS = ('loss', 'grad_norm', 'learning rate')
#: Metric name/value pairs per panel row; rows beyond this are summarized (metrics.jsonl has all).
_METRIC_PAIRS_PER_ROW = 3
_MAX_METRIC_ROWS = 8
_TRAINING_LOG = 'training.log'


def console_panel_enabled() -> bool:
    """Whether the live panel may draw: an interactive stderr and no opt-out.

    ``SWIFT_PLAIN_CONSOLE=1`` forces the plain lines on a terminal that renders the panel badly.
    """
    if os.environ.get('SWIFT_PLAIN_CONSOLE', '').strip().lower() in ('1', 'true', 'yes', 'on'):
        return False
    return sys.stderr.isatty()


def _fmt_metric(value: Any) -> str:
    """A compact console cell: 4 significant digits for floats, thousands separators for ints."""
    if isinstance(value, bool) or value is None:
        return str(value)
    if isinstance(value, int):
        return f'{value:,}'
    if isinstance(value, float):
        if value != value or value in (float('inf'), float('-inf')):
            return str(value)
        return f'{value:.4g}'
    text = str(value)
    return text if len(text) <= 24 else text[:21] + '...'


def _metric_items(record: Dict[str, Any]) -> List[Tuple[str, str]]:
    """The record's scalar metrics as (name, value) pairs: the core metrics first, the rest by name."""
    items: List[Tuple[str, str]] = []
    for key in _CORE_METRICS:
        if key in record:
            items.append((key, _fmt_metric(record[key])))
    for key in sorted(record):
        if key in _CORE_METRICS or key in ('step', 'metric_granularity'):
            continue
        value = record[key]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            items.append((key, _fmt_metric(value)))
    return items


def _metrics_grid(items: List[Tuple[str, str]]):
    """A borderless grid of metric name/value pairs laid out ``_METRIC_PAIRS_PER_ROW`` per row."""
    from rich.table import Table

    grid = Table.grid(padding=(0, 2))
    for _ in range(_METRIC_PAIRS_PER_ROW):
        grid.add_column(justify='right', style='cyan')
        grid.add_column(justify='left', style='bold')
    shown = items[:_MAX_METRIC_ROWS * _METRIC_PAIRS_PER_ROW]
    for start in range(0, len(shown), _METRIC_PAIRS_PER_ROW):
        pairs = shown[start:start + _METRIC_PAIRS_PER_ROW]
        cells: List[Any] = []
        for name, value in pairs:
            cells.extend([name, value])
        cells.extend([None] * (2 * _METRIC_PAIRS_PER_ROW - len(cells)))
        grid.add_row(*cells)
    hidden = len(items) - len(shown)
    if hidden > 0:
        grid.add_row(f'[dim]+{hidden} more[/dim]', *[None] * (2 * _METRIC_PAIRS_PER_ROW - 1))
    return grid


def _format_duration(seconds: float) -> str:
    seconds = int(max(0, seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f'{hours:d}:{minutes:02d}:{secs:02d}' if hours else f'{minutes:d}:{secs:02d}'


class SilentDisplay:
    """The display of a state without a terminal: bare :class:`StepState` instances keep the plain
    step lines and skip the panel hooks."""
    enabled = False

    def update(self, step: int, record: Dict[str, Any]) -> None:
        pass

    def evaluate(self, metrics: Dict[str, Any], step: int) -> None:
        pass

    def step_line(self, text: str) -> None:
        logger.info(text)

    def finish(self, status: str) -> None:
        pass


class ConsoleDisplay:
    """One run's terminal display and its ``training.log`` mirror.

    Built by :class:`swift.dev.recipe.utils.StepState`; inactive (plain lines only) off the main
    process or without an interactive terminal.
    """

    def __init__(self, output_dir: str, *, train_config: 'TrainConfig', max_steps: int) -> None:
        self.max_steps = int(max_steps)
        self.enabled = console_panel_enabled()
        self._start = time.monotonic()
        self._step = 0
        self._live = None
        self._progress = None
        self._task = None
        self._metrics: List[Tuple[str, str]] = []
        self._eval_metrics: List[Tuple[str, str]] = []
        self._eval_step: Optional[int] = None
        # The plain-text mirror: the whole swift.dev log, step lines included, colors never.
        if not any(isinstance(handler, logging.FileHandler) for handler in logger.handlers):
            os.makedirs(output_dir, exist_ok=True)
            get_logger(os.path.join(output_dir, _TRAINING_LOG), file_mode='a')
        if not self.enabled:
            return
        try:
            self._build(train_config)
        except Exception:  # noqa: BLE001 -- a terminal that cannot host the panel falls back to lines
            logger.warning(
                'The live console panel is unavailable on this terminal; using plain step lines.', exc_info=True)
            self.enabled = False

    # ----------------------------------------------------------------- construction

    def _build(self, train_config: 'TrainConfig') -> None:
        from rich.console import Console, Group
        from rich.live import Live
        from rich.logging import RichHandler
        from rich.progress import (BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn,
                                   TimeRemainingColumn)
        from rich.table import Table

        console = Console(file=sys.stderr, soft_wrap=False)
        self._console = console
        # Replace the plain stderr handler so records scroll above the panel instead of cutting
        # through it; step lines only reach the file.
        for handler in list(logger.handlers):
            if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
                logger.removeHandler(handler)
        console_handler = RichHandler(console=console, show_time=True, show_path=False, markup=False)
        console_handler.setFormatter(logging.Formatter('%(message)s'))
        console_handler.addFilter(lambda record: not getattr(record, STEP_LINE, False))
        logger.addHandler(console_handler)

        header = Table.grid(padding=(0, 2))
        header.add_column(justify='right', style='cyan')
        header.add_column(justify='left', style='bold')
        for name, value in (
            ('steps', f'{self.max_steps}'),
            ('epochs', f'{train_config.num_train_epochs:g}'),
            ('batch', f'{train_config.per_device_train_batch_size} x GA {train_config.gradient_accumulation_steps}'),
            ('lr', f'{train_config.learning_rate:g}'),
            ('scheduler', str(train_config.lr_scheduler)),
        ):
            header.add_row(name, value)
        console.print(header)

        self._progress = Progress(
            TextColumn('[bold blue]training'),
            BarColumn(bar_width=None, style='grey35', complete_style='green', finished_style='green'),
            MofNCompleteColumn(),
            TextColumn('[progress.percentage]{task.percentage:>3.0f}%'),
            TimeElapsedColumn(),
            TextColumn('[cyan]{task.fields[rate]}[/cyan]'),
            TimeRemainingColumn(),
            console=console,
        )
        self._task = self._progress.add_task('training', total=max(1, self.max_steps), rate='-')
        self._live = Live(Group(self._progress, _metrics_grid([])), console=console, refresh_per_second=4)
        self._live.start()

    # ------------------------------------------------------------------- rendering

    def _render(self):
        from rich.console import Group
        from rich.text import Text

        panels = [self._progress, _metrics_grid(self._metrics)]
        if self._eval_metrics:
            panels.append(Text.from_markup(f'[bold]eval  step {self._eval_step}[/bold]'))
            panels.append(_metrics_grid(self._eval_metrics))
        return Group(*panels)

    # ------------------------------------------------------------------- callbacks

    def update(self, step: int, record: Dict[str, Any]) -> None:
        """Refresh the panel with the step just recorded; the plain lines need nothing here."""
        if self._live is None:
            return
        self._step = step
        self._metrics = _metric_items(record)
        elapsed = time.monotonic() - self._start
        rate = f'{elapsed / step:.2f} s/it' if step else '-'
        self._progress.update(self._task, completed=min(step, self.max_steps), rate=rate)
        self._live.update(self._render())

    def evaluate(self, metrics: Dict[str, Any], step: int) -> None:
        """Show the latest evaluation pass under the training metrics."""
        if self._live is None:
            return
        self._eval_metrics = _metric_items(metrics)
        self._eval_step = step
        self._live.update(self._render())

    def step_line(self, text: str) -> None:
        """Emit one plain step line: to the terminal when the panel is off, to the file when it is on."""
        if self.enabled:
            logger.info(text, extra={STEP_LINE: True})
        else:
            logger.info(text)

    def finish(self, status: str) -> None:
        """Stop the live panel (its last frame stays) and print the run's closing line."""
        if self._live is not None:
            self._live.stop()
            self._live = None
        if self.enabled:
            self._console.print(f'[bold green]run {status}[/bold green]  '
                                f'{self._step} steps in {_format_duration(time.monotonic() - self._start)}')
