# Copyright (c) ModelScope Contributors. All rights reserved.
import re
import torch
from copy import copy
from torch.nn.utils.rnn import pad_sequence
from typing import List

from .utils import get_response_prefix_ids


def _extract_reasoning(completion: str, *, is_truncated: bool = False) -> str:
    """Accept a plain or tagged final answer, but never use its contents for scoring."""
    completion = completion.strip()
    if not completion.startswith('<think>'):
        return ''
    reasoning, _, final = completion[len('<think>'):].partition('</think>')
    reasoning, final = reasoning.strip(), final.strip()
    # A lone '<' can be a legitimate plain answer, but also the first token of a cut-off tag.
    if is_truncated and '<answer>'.startswith(final):
        return ''
    if final.startswith('<answer>') and final.endswith('</answer>'):
        final = final[len('<answer>'):-len('</answer>')].strip()
    if not final or any(re.search(r'</?(?:think|answer)\b', part) for part in (reasoning, final)):
        return ''
    return reasoning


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
                 messages=None,
                 solution=None,
                 chat_template_kwargs=None,
                 tools=None,
                 is_truncated=None,
                 **kwargs) -> List[float]:
        if not completions:
            return []
        if messages is None or len(messages) != len(completions):
            raise ValueError('rlpr requires messages for each completion.')
        if solution is None or len(solution) != len(completions):
            raise ValueError('rlpr requires a solution for each completion.')
        if is_truncated is None:
            is_truncated = [False] * len(completions)
        elif len(is_truncated) != len(completions):
            raise ValueError('rlpr requires one truncation flag per completion.')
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

            # The rollout's choice of answer wrapper must not change either scoring context.
            reasoning = _extract_reasoning(completion, is_truncated=is_truncated[i])
            valid.append(bool(reasoning))
            prefix = '<answer>' if reasoning else ''
            context = f'<think>\n{reasoning}\n</think>\n{prefix}' if reasoning else prefix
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
            # Gather probabilities directly: subtracting a rounded logsumexp can erase small reward gaps.
            chunks = row[start:start + len(answer)].split(128)
            probs = [
                x.softmax(dim=-1, dtype=torch.float32).gather(-1, y[:, None])
                for x, y in zip(chunks, targets.split(128))
            ]
            scores.append(torch.cat(probs).mean())
        return torch.stack(scores)
