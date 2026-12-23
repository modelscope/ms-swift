# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from typing import Any, Dict

from swift.dev.processor.base import InputProcessor, processor_kwargs

#: The ``module:attr`` worker-startup hook appended to ``TWINKLE_WORKER_SETUP_HOOK`` by the
#: deploy/remote drivers (or set in a hand-written twinkle-server YAML's runtime_env).
WORKER_SETUP_HOOK = f'{__name__}:register'


class DevInputProcessor(InputProcessor):
    """A dev InputProcessor whose Template is rebuilt from a serialized ``TemplateSpec``.

    ``template_spec`` arrives as JSON in ``set_processor`` init_kwargs; the Template is rebuilt here
    so the per-row stages (position_ids/mrope, bookkeeping drops) run on the server, next to the
    batch stages twinkle already owns.
    """

    def __init__(self, *, template_spec: Dict[str, Any], **kwargs: Any) -> None:
        from swift.dev.builder.template import build_template_from_spec
        from swift.dev.template.spec import TemplateSpec

        template = build_template_from_spec(TemplateSpec.from_dict(template_spec))
        super().__init__(**{**processor_kwargs(template), **kwargs})


def register() -> None:
    """Export dev classes into the twinkle namespaces the server resolves names through.

    Importing swift.dev.loss.decision runs the register_loss export so the decision loss CLASS
    NAMES the remote training path sets resolve server-side.
    """
    import twinkle.processor

    import swift.dev.loss.decision  # noqa: F401 -- register_loss exports the classes into twinkle.loss

    twinkle.processor.DevInputProcessor = DevInputProcessor
    import twinkle.template

    from swift.dev.template import Template
    twinkle.template.SwiftTemplate = Template
