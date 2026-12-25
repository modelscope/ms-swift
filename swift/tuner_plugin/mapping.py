# Copyright (c) ModelScope Contributors. All rights reserved.
from .dummy import DummyTuner
from .entropack import prepare_entropack_model
from .gs1 import prepare_gs1_model
from .ia3 import IA3Tuner
from .lora_llm import LoRALLMTuner
from .minicpm_ocr import prepare_minicpm_ocr_model
from .qwen4_ple import prepare_qwen4_ple_model

tuners_map = {
    'ia3': IA3Tuner,
    'lora_llm': LoRALLMTuner,
    'dummy': DummyTuner,
}
model_prepare_hooks = {
    'entropack': prepare_entropack_model,
    'gs1': prepare_gs1_model,
    'minicpm_ocr': prepare_minicpm_ocr_model,
    'qwen4_ple': prepare_qwen4_ple_model,
}


def apply_model_prepare_hooks(args, model):
    for hook in model_prepare_hooks.values():
        model = hook(args, model)
    return model
