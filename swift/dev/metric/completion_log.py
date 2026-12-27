# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import json
import os
from twinkle import remote_class, remote_function
from twinkle.data_format import last_assistant_text
from typing import Any, Dict, List, Optional, Sequence, Tuple


@remote_class(execute='first')
class CompletionLog:
    """``(prompt messages, completion text)`` per trajectory; with ``path``, also append them to a JSONL.

    Each JSONL line holds the step, prompt, completion and reasoning, full messages, completion
    length, the ``truncated`` flag and reward accounting: the named ``rewards.orm`` column (the
    driver's ``scores`` rows when given, else the trajectory's own) plus every rollout-owned reward
    key (``rewards.env``, ``rewards.check``, ...). The ``episode_end`` plugin output (defect census,
    and any artifacts the plugin chooses to return) is recorded verbatim for eval evidence.
    """

    @remote_function(dispatch='all', collect='first', lazy_collect=False)
    def __call__(self,
                 trajs: Sequence[Dict[str, Any]],
                 *,
                 step: int,
                 path: Optional[str] = None,
                 scores: Optional[Sequence[Dict[str, Any]]] = None,
                 **kwargs) -> List[Tuple[List[dict], str]]:
        if scores is not None and len(scores) != len(trajs):
            raise ValueError(f'scores carries {len(scores)} rows for {len(trajs)} trajectories.')
        rows = []
        lines = []
        for index, traj in enumerate(trajs):
            messages = list(traj.get('messages') or [])
            first = next((i for i, m in enumerate(messages) if m.get('role') == 'assistant'), len(messages))
            completion = last_assistant_text(traj)
            rows.append((messages[:first], completion))
            if path is not None:
                assistant = next((m for m in reversed(messages) if m.get('role') == 'assistant'), {})
                source = scores[index] if scores is not None else traj
                # The scorer owns the orm names; the rollout owns every other reward key on the
                # trajectory. Account both; ``baseline`` is the reference baseline, not a reward.
                traj_rewards = traj.get('rewards') or {}
                rewards = dict((source.get('rewards') or {}).get('orm') or {})
                rewards.update({key: value for key, value in traj_rewards.items() if key not in ('orm', 'baseline')})
                lines.append(
                    json.dumps(
                        {
                            'step': step,
                            'prompt': messages[:first],
                            'completion': completion,
                            'reasoning_content': assistant.get('reasoning_content'),
                            'messages': messages,
                            'completion_length': len(traj.get('response_token_ids') or []),
                            'truncated': bool(traj.get('truncated')),
                            'stop_reason': traj.get('stop_reason'),
                            'error': traj.get('error'),
                            'user_data': traj.get('user_data'),
                            'rewards': rewards,
                            'check_report': traj.get('check_report'),
                            'episode_end': traj.get('episode_end'),
                        },
                        ensure_ascii=False,
                        default=str))
        if path is not None:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, 'a', encoding='utf-8') as stream:
                stream.writelines(line + '\n' for line in lines)
        return rows
