# Copyright (c) ModelScope Contributors. All rights reserved.
"""The RSI loop's knobs. The ``rsi_`` prefixes keep every flag unique across the shared Configs.

The run is an agentic research loop: the active checkpoint reviews audited evidence, writes
review/plan/spec JSON, and adopts only what receipts support. The loop reshapes a frozen
training pool the checkpoint's plan prepares; it never authors rows itself. The dev dataset
is the recipe's anchor: it must exist before ``run_rsi`` starts and it is never written to.
``rsi_test_dataset`` optionally holds rows the adoption loop never scores per generation --
when present, the controller scores the adopted checkpoint on them after every adoption.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class RsiConfig:
    """Loop-shaped knobs. The ``rsi_`` prefixes keep every flag unique across the shared Configs."""

    #: Adoption-count ceiling: the run stops once the lineage reaches this generation.
    rsi_max_generations: int = 3
    #: Researcher-turn ceiling: a turn is one policy reply plus its tool executions.
    rsi_max_turns: int = 200
    #: The frozen pool {"messages": [...], "source": ...} jsonl files the loop reshapes each
    #: generation; the model's prepare step applies and audits the actions it proposed.
    rsi_train_pool: List[str] = field(default_factory=list)
    #: Held-out ``{"capability": ..., "question": ..., "answer": ...}`` jsonl files, frozen for
    #: the whole run; adoption defends the equal-weight mean over capability accuracies.
    rsi_dev_dataset: List[str] = field(default_factory=list)
    #: Held-out rows in the same shape, scored by the controller's test panel after each
    #: adoption (never an adoption input, so the number carries no dev selection pressure).
    #: Empty disables the panel.
    rsi_test_dataset: List[str] = field(default_factory=list)
    #: Run the test panel after every adoption (off to save GPU time; the last generation can
    #: then be scored manually from its adopted checkpoint).
    rsi_test_every_generation: bool = True
    #: An adoption the model proposes still goes through the frozen selection receipt, whose
    #: ``min_improvement`` input comes from here (0 keeps parity).
    rsi_min_improvement: float = 0.0
    #: A prepared pool smaller than this is a rejected attempt: the round would fit noise
    #: instead of signal, and the prepare step's floor check refuses it.
    rsi_min_train_rows: int = 4
    rsi_eval_max_new_tokens: int = 256
    #: The accelerator budget the loop's GPU steps claim; plan capacity.gpus follows it.
    rsi_gpu_slots: int = 1
    #: Extra directories (or files) the researcher may read beyond the run directory and the
    #: workspace: dataset paths are added automatically, this names anything else it needs.
    rsi_read_roots: List[str] = field(default_factory=list)
    # --- The research engine (a native vLLM subprocess; its cards are independent of the
    # --- step allocation, which rsi_gpu_slots governs).
    #: CUDA_VISIBLE_DEVICES for the engine; None inherits the environment's visible cards.
    rsi_cuda_visible_devices: Optional[str] = None
    rsi_tensor_parallel_size: int = 1
    rsi_max_model_len: int = 32768
    rsi_temperature: float = 0.6
    rsi_top_p: float = 0.95
    rsi_top_k: int = 20
    rsi_max_output_tokens: int = 16384
    #: The engine's vLLM KV-cache reservation. Cards dedicated to the engine can keep the
    #: default; a single-card run sharing the card with harness steps must lower it.
    rsi_gpu_memory_utilization: float = 0.85
    #: Chat-template kwargs for the researcher engine's decision calls, forwarded to
    #: ``apply_chat_template``. Qwen3-family models spend a thinking pass on every decision
    #: unless {"enable_thinking": False} keeps the output budget for the tool call.
    rsi_template_options: Optional[Dict[str, Any]] = None
    # --- The cockpit: the pluggable inner harness of the prepare stage.
    #: None keeps the builtin shape: the researcher writes its own prepare scripts. 'agent'
    #: runs the cockpit launcher: its agent authors rows itself, or through the data API
    #: below in 'api' mode -- without an API configured, only 'self' mode is available. A
    #: dotted path 'pkg.mod:func' loads a custom run_cockpit(task, run_root) implementation.
    rsi_cockpit: Optional[str] = None
    #: The OpenAI-compatible endpoint and model name the cockpit's agent (and its synthesize
    #: tool) authors data rows through, e.g. a Qwen4 endpoint. Both empty or both set;
    #: 'api'-mode tasks fail loudly at cockpit runtime without them.
    rsi_data_api_base: str = ''
    rsi_data_api_model: str = ''

    def __post_init__(self) -> None:
        if type(self.rsi_max_generations) is not int or self.rsi_max_generations < 1:
            raise ValueError('rsi_max_generations must be a positive integer.')
        if type(self.rsi_max_turns) is not int or self.rsi_max_turns < 1:
            raise ValueError('rsi_max_turns must be a positive integer.')
        if not self.rsi_train_pool:
            raise ValueError('rsi_train_pool is required: the loop reshapes a pool, it does not author rows.')
        if type(self.rsi_gpu_slots) is not int or self.rsi_gpu_slots < 1:
            raise ValueError('rsi_gpu_slots must be a positive integer.')
        if type(self.rsi_min_train_rows) is not int or self.rsi_min_train_rows < 1:
            raise ValueError('rsi_min_train_rows must be a positive integer.')
        if not self.rsi_dev_dataset:
            raise ValueError('rsi_dev_dataset is required: adoption needs a frozen held-out set.')
        if self.rsi_min_improvement < 0.0:
            raise ValueError('rsi_min_improvement must not be negative.')
        if type(self.rsi_tensor_parallel_size) is not int or self.rsi_tensor_parallel_size < 1:
            raise ValueError('rsi_tensor_parallel_size must be a positive integer.')
        if type(self.rsi_max_model_len) is not int or self.rsi_max_model_len < 2048:
            raise ValueError('rsi_max_model_len must be an integer of at least 2048.')
        if not 0.0 < self.rsi_temperature <= 2.0 or not 0.0 < self.rsi_top_p <= 1.0:
            raise ValueError('rsi_temperature must be within (0, 2] and rsi_top_p within (0, 1].')
        if type(self.rsi_top_k) is not int or self.rsi_top_k < 1:
            raise ValueError('rsi_top_k must be a positive integer (1 is greedy sampling).')
        if not 0.0 < self.rsi_gpu_memory_utilization < 1.0:
            raise ValueError('rsi_gpu_memory_utilization must be within (0, 1).')
        if type(self.rsi_max_output_tokens) is not int or not 256 <= self.rsi_max_output_tokens:
            raise ValueError('rsi_max_output_tokens must be an integer of at least 256.')
        if type(self.rsi_eval_max_new_tokens) is not int or not 256 <= self.rsi_eval_max_new_tokens:
            raise ValueError('rsi_eval_max_new_tokens must be an integer of at least 256.')
        if self.rsi_template_options is not None and not isinstance(self.rsi_template_options, dict):
            raise ValueError('rsi_template_options must be a dict of chat-template kwargs or None.')
        if self.rsi_cockpit is not None and self.rsi_cockpit != 'agent' and ':' not in self.rsi_cockpit:
            raise ValueError("rsi_cockpit must be None, 'agent', or a dotted 'pkg.mod:func' path.")
        if (self.rsi_data_api_base == '') != (self.rsi_data_api_model == ''):
            raise ValueError('rsi_data_api_base and rsi_data_api_model must be set together.')
