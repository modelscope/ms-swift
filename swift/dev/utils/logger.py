# Copyright (c) ModelScope Contributors. All rights reserved.
"""Dev logger, named ``swift.dev`` with propagate=False so records are not also emitted by legacy's ``swift`` logger."""
import importlib.util
import logging
import os
import sys
from contextlib import contextmanager
from types import MethodType
from typing import Optional


class _LateBoundStreamHandler(logging.StreamHandler):
    """Resolve ``sys.stderr`` at emit time instead of pinning it at construction.

    A plain StreamHandler pins the import-time stderr object and misses later fd-level redirection
    (pytest capfd/capsys, ray worker forwarding); binding live keeps those consumers seeing the log.
    """

    @property
    def stream(self):
        return sys.stderr

    @stream.setter
    def stream(self, value):
        # Always resolve live; ignore StreamHandler.__init__'s construction-time assignment.
        pass


# Avoid circular reference
def _get_local_rank() -> int:
    # A blank or non-numeric LOCAL_RANK must fall back to the unset default instead of raising,
    # otherwise importing this module during logging setup fails.
    try:
        return int(os.getenv('LOCAL_RANK', -1))
    except ValueError:
        return -1


def _is_local_master():
    return _get_local_rank() in {-1, 0}


init_loggers = {}

logger_format = logging.Formatter('[%(levelname)s:%(name)s] %(message)s')

info_set = set()
warning_set = set()


def info_if(self, msg, cond, *args, **kwargs):
    if cond:
        with logger_context(self, logging.INFO):
            self.info(msg)


def warning_if(self, msg, cond, *args, **kwargs):
    if cond:
        with logger_context(self, logging.INFO):
            self.warning(msg)


def info_once(self, msg, *args, **kwargs):
    hash_id = kwargs.get('hash_id') or msg
    if hash_id in info_set:
        return
    info_set.add(hash_id)
    self.info(msg)


def warning_once(self, msg, *args, **kwargs):
    hash_id = kwargs.get('hash_id') or msg
    if hash_id in warning_set:
        return
    warning_set.add(hash_id)
    self.warning(msg)


def get_logger(log_file: Optional[str] = None, log_level: Optional[int] = None, file_mode: str = 'w'):
    """ Get logging logger

    Args:
        log_file: Log filename, if specified, file handler will be added to
            logger
        log_level: Logging level.
        file_mode: Specifies the mode to open the file, if filename is
            specified (if filemode is unspecified, it defaults to 'w').
    """
    # Read env flags lazily: a module-scope import of swift.dev.utils.env would run the heavy
    # package __init__ (torch / hub) and break this leaf module's stdlib-only load contract.
    from swift.dev.utils.env import log_level as _env_log_level
    from swift.dev.utils.env import log_only_master

    if log_level is None:
        log_level = getattr(logging, _env_log_level(), logging.INFO)
    # Distinct from legacy's ``swift`` logger on purpose -- see the module docstring.
    logger_name = 'swift.dev'
    logger = logging.getLogger(logger_name)
    logger.propagate = False
    if logger_name in init_loggers:
        add_file_handler_if_needed(logger, log_file, file_mode, log_level)
        return logger

    # Silence root StreamHandlers (e.g. the one PyTorch DDP attaches) to ERROR so rank>0
    # records do not clutter the console through propagation.
    for handler in logger.root.handlers:
        if type(handler) is logging.StreamHandler:
            handler.setLevel(logging.ERROR)

    stream_handler = _LateBoundStreamHandler()
    handlers = [stream_handler]

    is_worker0 = _is_local_master()

    if is_worker0 and log_file is not None:
        file_handler = logging.FileHandler(log_file, file_mode)
        handlers.append(file_handler)

    for handler in handlers:
        handler.setFormatter(logger_format)
        handler.setLevel(log_level)
        logger.addHandler(handler)

    # ``LOG_ONLY_MASTER`` (default true) quiets non-master ranks to ERROR; set it false to let every
    # rank emit at ``log_level`` when debugging a failure that only reproduces off rank 0.
    if is_worker0 or not log_only_master():
        logger.setLevel(log_level)
    else:
        logger.setLevel(logging.ERROR)

    init_loggers[logger_name] = True

    logger.info_once = MethodType(info_once, logger)
    logger.warning_once = MethodType(warning_once, logger)
    logger.info_if = MethodType(info_if, logger)
    logger.warning_if = MethodType(warning_if, logger)
    return logger


@contextmanager
def logger_context(logger, log_leval):
    origin_log_level = logger.level
    logger.setLevel(log_leval)
    try:
        yield
    finally:
        logger.setLevel(origin_log_level)


def add_file_handler_if_needed(logger, log_file, file_mode, log_level):
    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler):
            return

    if importlib.util.find_spec('torch') is not None:
        is_worker0 = _get_local_rank() in {-1, 0}
    else:
        is_worker0 = True

    if is_worker0 and log_file is not None:
        file_handler = logging.FileHandler(log_file, file_mode)
        file_handler.setFormatter(logger_format)
        file_handler.setLevel(log_level)
        logger.addHandler(file_handler)
