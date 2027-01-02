# Copyright (c) ModelScope Contributors. All rights reserved.
from dataclasses import dataclass

from swift.arguments import RLHFArguments
from swift.pipelines.train.rlhf import SwiftRLHF
from .arguments import FSDPTurboArguments
from .bridge import turbo_prepare


@dataclass
class FSDPTurboRLHFArguments(FSDPTurboArguments, RLHFArguments):
    tuner_type: str = 'full'
    enable_npu_model_patch: bool = False

    def _init_fsdp(self):
        self._init_swift_fsdp()


class FSDPTurboRLHF(SwiftRLHF):
    args_class = FSDPTurboRLHFArguments

    def _prepare_single_model(self, key, origin_key, model_type, model_revision):
        result = super()._prepare_single_model(key, origin_key, model_type, model_revision)
        if result is not None and origin_key == 'value' and self.args.tuner_type == 'lora':
            # TRL looks up base_model_prefix on the value model. PEFT's extra 'model' level would
            # select the classifier itself and include the score head in two FSDP roots.
            model, processor = result
            return model.get_base_model(), processor
        return result

    def run(self):
        import accelerate.accelerator as accelerator
        with turbo_prepare(accelerator, self.args, pipeline=self):
            return super().run()


def fsdpturbo_rlhf_main(args=None):
    return FSDPTurboRLHF(args).main()
