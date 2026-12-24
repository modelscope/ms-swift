# Copyright (c) ModelScope Contributors. All rights reserved.
import re
import torch
from copy import copy
from torch.nn.utils.rnn import pad_sequence
from typing import List

from .utils import get_response_prefix_ids, selective_log_softmax


class RLPR:
    """Reference probability reward from the current GRPO policy (arXiv:2506.18254, Eqs. 2 and 4)."""

    def __init__(self, trainer):
        if (trainer.is_multimodal or trainer.enable_server_multi_turn or trainer.multi_turn_scheduler is not None
                or trainer.template.template_backend != 'swift'):
            raise ValueError('rlpr requires single-turn text rollouts with the swift template backend.')
        self.trainer = trainer

    @torch.no_grad()
    def __call__(self,
                 completions,
                 messages,
                 solution=None,
                 chat_template_kwargs=None,
                 tools=None,
                 **kwargs) -> List[float]:
        if not completions:
            return []
        if solution is None or len(solution) != len(completions) or len(messages) != len(completions):
            raise ValueError('rlpr requires a solution for each completion.')
        template = copy(self.trainer.template)
        template.set_mode('transformers')
        tokenizer = template.tokenizer
        max_length = template.model_info.max_model_len
        conditioned, direct, valid = [], [], []
        for i, (completion, history, reference) in enumerate(zip(completions, messages, solution)):
            if not isinstance(reference, str) or not reference.strip():
                raise ValueError('rlpr requires a non-empty string solution.')
            if not isinstance(completion, str) or len(history) < 2 or history[-1]['role'] != 'assistant':
                raise ValueError('rlpr expects a text assistant completion.')
            # Trim any prefilled reasoning prefix *after* the rollout's prompt truncation.
            options = (chat_template_kwargs[i] if chat_template_kwargs else None) or {}
            prompt = template.encode({
                'messages': history[:-1],
                'chat_template_kwargs': options,
                'tools': tools[i] if tools else None,
            })['input_ids']
            prefill = get_response_prefix_ids(template, chat_template_kwargs=options)
            if prefill:
                if prompt[-len(prefill):] != prefill:
                    raise ValueError('rlpr could not align the response prefix with the prompt.')
                prompt = prompt[:-len(prefill)]
                if not completion.lstrip().startswith('<think>'):
                    completion = tokenizer.decode(prefill) + completion
            answer = tokenizer.encode(reference, add_special_tokens=False)
            if not prompt or not answer:
                raise ValueError('rlpr requires non-empty prompt and solution token sequences.')

            # Never let the sampled answer condition the reference, including on malformed rollouts.
            match = re.match(r'\s*<think>(.*?)</think>\s*(<answer>)?', completion, re.DOTALL)
            usable = bool(match and match[1].strip() and not re.search(r'</?(?:think|answer)>', match[1]))
            valid.append(usable)
            context = match[0] if usable else ''
            prefix = (match[2] or '') if usable else ''
            for rows, text in ((conditioned, context), (direct, prefix)):
                ids = prompt + tokenizer.encode(text, add_special_tokens=False)
                if max_length and len(ids) + len(answer) - 1 > max_length:
                    raise ValueError('rlpr reference scoring exceeds the policy context length.')
                rows.append((ids, answer))

        trainer = self.trainer
        model = trainer.model
        args = trainer.args
        batch_size = args.per_device_train_batch_size if model.training else args.per_device_eval_batch_size
        modes = [(module, module.training) for module in model.modules()]
        try:
            model.eval()
            # Separate long reasoning traces from short baselines to avoid padding one to the other.
            scores = []
            for rows in (conditioned, direct):
                chunks = [self._score(model, rows[i:i + batch_size]) for i in range(0, len(rows), batch_size)]
                scores.append(torch.cat(chunks))
        finally:
            # A policy can contain frozen submodules already in eval mode.
            for module, training in modes:
                if module.training != training:
                    module.train(training)
        rewards = (scores[0] - scores[1]).clamp(0, 1).tolist()
        return [reward if ok else 0.0 for reward, ok in zip(rewards, valid)]

    def _score(self, model, rows):
        # Each reference token is predicted by its predecessor. Never score the prompt, reasoning or padding.
        inputs = [torch.tensor(prompt + answer[:-1]) for prompt, answer in rows]
        device = self.trainer.accelerator.device
        input_ids = pad_sequence(inputs, batch_first=True).to(device)
        lengths = torch.tensor([len(x) for x in inputs], device=device)
        attention_mask = torch.arange(input_ids.size(1), device=device) < lengths[:, None]
        kwargs = {}
        if 'use_cache' in self.trainer.model_kwarg_keys:
            kwargs['use_cache'] = False
        if 'logits_to_keep' in self.trainer.model_kwarg_keys:
            kwargs['logits_to_keep'] = input_ids.size(1) - min(len(prompt) for prompt, _ in rows) + 1
        logits = model(input_ids=input_ids, attention_mask=attention_mask, **kwargs).logits
        offset = input_ids.size(1) - logits.size(1)
        scores = []
        for row, (prompt, answer) in zip(logits, rows):
            start = len(prompt) - 1 - offset
            targets = torch.tensor(answer, device=device)
            # Limit the FP32 vocabulary expansion for long reference answers.
            chunks = row[start:start + len(answer)].split(128)
            logps = [selective_log_softmax(x.float(), y) for x, y in zip(chunks, targets.split(128))]
            scores.append(torch.cat(logps).exp().mean())
        return torch.stack(scores)
