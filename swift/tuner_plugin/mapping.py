# Copyright (c) ModelScope Contributors. All rights reserved.
from swift.model.models._qwen4_ple import prepare_qwen4_exp_ple_model
from .dummy import DummyTuner
from .entropack import prepare_entropack_model
from .ia3 import IA3Tuner
from .lora_llm import LoRALLMTuner
from .minicpm_ocr import prepare_minicpm_ocr_model

tuners_map = {
    'ia3': IA3Tuner,
    'lora_llm': LoRALLMTuner,
    'dummy': DummyTuner,
}
model_prepare_hooks = {
    'entropack': prepare_entropack_model,
    'minicpm_ocr': prepare_minicpm_ocr_model,
    'qwen4_exp_ple': prepare_qwen4_exp_ple_model,
}


def apply_model_prepare_hooks(args, model):
    for hook in model_prepare_hooks.values():
        model = hook(args, model)
    return model
