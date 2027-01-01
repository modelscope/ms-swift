# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import re
import torch
from transformers import PreTrainedTokenizerBase, StoppingCriteria
from typing import Any, Dict, List, Optional, Set, Tuple, Type, Union

from .runtime import get_logger

logger = get_logger()

# DeepSeek-V4.1 template-generated control markers. They are private-use sentinel chars so the
# literal token boundary encoder can distinguish template controls from same-named message text.
V41_TOKEN_SENTINELS = {
    '\ue000': '<think>',
    '\ue001': '</think>',
    '\ue002': '\uff5cDSML\uff5c',
}
V41_SENTINEL_BY_TOKEN = {value: key for key, value in V41_TOKEN_SENTINELS.items()}

Tool = Dict[str, Union[str, Dict]]
History = List[Union[Tuple[str, str], List[str]]]
Message = Dict[str, Union[str, List[Dict[str, Any]], List[int], None]]
Messages = List[Message]
Prompt = List[Union[str, List[int], List[str]]]
Word = Union[str, List[int]]
Context = Word


class ResponseTokens(list):
    """Exact rollout IDs, marked before a template can turn ordinary text into IDs."""

    __slots__ = ()

    @classmethod
    def mark_responses(cls, messages: Messages) -> None:
        for message in messages:
            if message['role'] != 'assistant':
                continue
            content = message['content']
            if isinstance(content, list) and content and isinstance(content[0], int):
                message['content'] = cls(content)
                continue
            # Consecutive assistant messages can merge into a list of text and weighted ID blocks.
            for part in content if isinstance(content, list) else [content]:
                if isinstance(part, dict) and 'token_ids' in part:
                    part['token_ids'] = cls(part['token_ids'])

    @classmethod
    def trailing_ids(cls, response):
        if isinstance(response, list) and response and isinstance(response[-1], dict):
            response = response[-1]
        ids = response.get('token_ids') if isinstance(response, dict) else response
        return ids if isinstance(ids, cls) else None


class ContextType:
    RESPONSE = 'response'
    SUFFIX = 'suffix'
    OTHER = 'other'


class StopWordsCriteria(StoppingCriteria):
    """Adding extra stop words in template to prevent unstoppable generation
    Like suffixes and chat seps in the template.
    """

    def __init__(self, tokenizer: PreTrainedTokenizerBase, stop_words: List[Word], **tokenizer_kwargs) -> None:
        self.tokenizer = tokenizer
        self.stop_words = stop_words
        self.tokenizer_kwargs = tokenizer_kwargs
        self.start_idx = -1
        self.is_done = None

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor, **kwargs) -> torch.Tensor:
        if self.start_idx == -1:
            self.start_idx = len(input_ids[0]) - 1
            self.is_done = torch.full((input_ids.shape[0], ), False, device=input_ids.device, dtype=torch.bool)
        # [-20:]: Assuming the end tokens do not exceed 20 tokens,
        #   to avoid input_ids being too long and affecting efficiency.
        start_idx = max(self.start_idx, input_ids.shape[1] - 20)
        text_list = self.tokenizer.batch_decode(input_ids[:, start_idx:], **self.tokenizer_kwargs)
        for i, text in enumerate(text_list):
            if self.is_done[i]:
                continue
            is_finished = False
            for stop_word in self.stop_words:
                if (isinstance(stop_word, str) and stop_word in text
                        or isinstance(stop_word, list) and input_ids[i][-len(stop_word):].tolist() == stop_word):
                    is_finished = True
                    break
            self.is_done[i] = is_finished
        return self.is_done


def fetch_one(element: Union[Tuple, List, Set, Dict, Any], item_type: Optional[Type] = None) -> Any:
    if isinstance(element, (tuple, set, list)):
        for ele in element:
            out = fetch_one(ele)
            if out and (item_type is None or isinstance(out, item_type)):
                return out
    elif isinstance(element, dict):
        return fetch_one(list(element.values()))
    else:
        return element


def findall(token_list: List[int], sub_token_list: Union[int, List[int]]) -> List[int]:
    """Find the index of a token in the token_list."""
    if isinstance(sub_token_list, int):
        sub_token_list = [sub_token_list]
    res = []
    idx = -1
    try:
        while True:
            idx = token_list.index(sub_token_list[0], idx + 1)
            if len(sub_token_list) == 1 or sub_token_list == token_list[idx:idx + len(sub_token_list)]:
                res.append(idx)
    except ValueError:
        pass
    return res


def align_image_inputs(input_ids: List[int], labels: List[int], new_input_ids,
                       image_token: int) -> Tuple[List[int], List[int]]:
    if isinstance(new_input_ids, torch.Tensor):
        new_input_ids = new_input_ids.tolist()

    # Find the tokens after the image_token in input_ids, and then align them.
    i, j = 0, 0
    while i < len(input_ids):
        x = input_ids[i]
        if x == image_token:
            assert i + 1 < len(input_ids), f'input_ids[-10:]: {input_ids[-10:]}'
            assert i - 1 >= 0, f'input_ids[:10]: {input_ids[:10]}'
            # [1, 2, 3(i-1), image_token(i), 4(i+1) ,5, 6]
            # [1, 2, 3(j_begin), a(j'), a, a, a, 4(j) ,5, 6]
            j_begin = j - 1
            for k in range(5):  # Increase robustness.
                if j_begin + k < len(new_input_ids) and new_input_ids[j_begin + k] == input_ids[i - 1]:
                    j_begin += k
                    break
                if j_begin - k >= 0 and new_input_ids[j_begin - k] == input_ids[i - 1]:
                    j_begin -= k
                    break
            else:
                raise ValueError(f'new_input_ids: {new_input_ids}, input_ids: {input_ids}')
            j_begin += 1
            while j < len(new_input_ids) and new_input_ids[j] != input_ids[i + 1]:
                j += 1
            input_ids = input_ids[:i] + new_input_ids[j_begin:j] + input_ids[i + 1:]
            if labels:
                labels = labels[:i] + [-100] * (j - j_begin) + labels[i + 1:]
            i += j - j_begin
        else:
            j += 1
        i += 1
    return input_ids, labels


def _split_str_by_regex(text: str, regex_delimiters: List[str]) -> List[str]:
    combined_pattern = '|'.join(f'({pattern})' for pattern in regex_delimiters)
    parts = re.split(combined_pattern, text, flags=re.DOTALL)
    parts = [part for part in parts if part is not None]
    if parts[0] == '':
        parts.pop(0)
    else:
        parts.insert(0, '')
    assert len(parts) % 2 == 0, f'result: {parts}'
    assert ''.join(parts) == text, f'split_result: {parts}, text: {text}'
    return parts


def split_str_parts_by(text: str, delimiters: List[str], regex_mode: bool = False) -> List[Dict[str, str]]:
    """Split the text field into parts.

    Args:
        text: A text to be split.
        delimiters: The delimiters.

    Returns:
        The split text in list of dicts.
    """
    assert isinstance(text, str), f'text: {text}'
    delimiters_origin = delimiters
    if not regex_mode:
        delimiters = [re.escape(delimiter) for delimiter in delimiters]
    parts = _split_str_by_regex(text, delimiters) if delimiters else ['', text]
    res = []
    if regex_mode:
        parts = [part for part in parts if part]
        for part in parts:
            delimiter_origin = ''
            for delimiter, origin in zip(delimiters, delimiters_origin):
                if re.match(delimiter, part, re.DOTALL):
                    delimiter_origin = origin
                    break
            res.append({'key': delimiter_origin, 'content': part})
    else:
        for key, content in zip(parts[::2], parts[1::2]):
            res.append({'key': key, 'content': content})
    return res


def get_last_user_round(messages, *, include_tool: bool = True):
    """Get the index of the last user message, optionally including tool messages."""
    for i in range(len(messages) - 1, -1, -1):
        if messages[i]['role'] == 'user' or (include_tool and messages[i]['role'] == 'tool'):
            return i
    return -1


def split_rounds(messages: 'Messages') -> List[Tuple['Messages', Optional[Message]]]:
    """Split messages into rounds: a maximal run of user/tool messages followed by one assistant.

    The OpenAI format lets a run hold several messages -- consecutive users, or a tool response
    followed by a user message -- and the official chat templates render each of them as its own
    turn, so a "round" is this run plus its response, not a fixed pair of two messages. This is
    the single definition of that shape: the encode loop, the history view and the loss-scale
    pairing all call it, so they cannot disagree about where rounds start.

    A trailing run without an assistant message is inference's generation prompt (the response
    is ``None``).
    """
    rounds = []
    i = 0
    while i < len(messages):
        segment_start = i
        while i < len(messages) and messages[i]['role'] in {'user', 'tool'}:
            i += 1
        segment = messages[segment_start:i]
        assert segment, f'two responses in a row: {messages[segment_start - 1:segment_start + 1]}'
        response_message = messages[i] if i < len(messages) else None
        if response_message is not None:
            assert response_message['role'] == 'assistant', (
                f'role: "{response_message["role"]}" (a system message is only valid as the first message)')
            i += 1
        rounds.append((segment, response_message))
    return rounds


def merge_query_messages(query_messages: 'Messages') -> Message:
    """The one query message that stands for a round's whole query run.

    A single message passes through unchanged (tool runs keep their pre-rendered list content);
    a run of several messages joins their string contents -- the concatenation consecutive user
    messages used to get when they were merged outright.
    """
    if len(query_messages) == 1:
        return query_messages[0]
    content = ''.join(m['content'] for m in query_messages if isinstance(m['content'], str))
    return {'role': 'user', 'content': content}


def history_to_messages(history: History,
                        system: Optional[str] = None,
                        roles: Optional[List[List[str]]] = None) -> 'Messages':
    """
    history: [['query1', 'response1'], ['query2', 'response2']]
        or [['query1', 'response1'], ['query2', None]]
    """
    messages = []
    if not roles:
        roles = [['user', 'assistant']] * len(history)
    else:
        assert len(roles) == len(history), f'len(roles): {len(roles)}, len(history): {len(history)}'
    if system is not None:
        messages.append({'role': 'system', 'content': system})

    for role, h in zip(roles, history):
        assert isinstance(h, (list, tuple))
        if h[0] is not None:
            messages.append({'role': role[0], 'content': h[0]})
        if h[1] is not None:
            messages.append({'role': role[1], 'content': h[1]})
    return messages


def messages_to_history(messages: 'Messages') -> Dict[str, Any]:
    system = None
    messages = messages.copy()
    if messages and messages[0]['role'] == 'system':
        system = messages[0]['content']
        messages = messages[1::]
    history = []
    history_roles = []
    for query_messages, response_message in split_rounds(messages):
        query_message = merge_query_messages(query_messages)
        history.append([query_message['content'], None if response_message is None else response_message['content']])
        history_roles.append([query_message['role'], 'assistant'])
    query, response = history.pop() if history else (None, None)
    query_role = history_roles.pop()[0] if history_roles else None
    return {
        'history': history,
        'history_roles': history_roles,
        'query': query,
        'query_role': query_role,
        'response': response,
        'system': system,
    }


# Per-message fields that stay with an assistant turn when it is split into content + calls.
_TURN_FIELDS = ('loss', 'loss_scale')


def normalize_messages(messages: 'Messages') -> 'Messages':
    """Rewrite OpenAI assistant extensions into swift's internal messages; others pass through.

    OpenAI form (what twinkle's Trajectory, samplers and endpoints speak): calls in ``tool_calls``,
    reasoning in ``reasoning_content``. Each ``tool_calls`` entry becomes a ``tool_call`` message after
    the turn's own content; ``reasoning_content`` stays on the turn until the family folds it into
    ``content`` at encode time (``Template._fold_reasoning_content``). The conversion is idempotent;
    a message may also carry swift's per-message ``loss`` / ``loss_scale``.
    """
    messages = list(messages)
    normalized: List[Dict[str, Any]] = []
    call_names: Dict[str, str] = {}
    for index, message in enumerate(messages):
        if message.get('role') != 'assistant':
            # the tool name is only implied by `tool_call_id`; resolve what the agent templates render
            if message.get('role') in {'tool', 'tool_response'} and not message.get('name'):
                name = call_names.get(message.get('tool_call_id'))
                if name:
                    message = {**message, 'name': name}
            normalized.append(message)
            continue
        tool_calls = message.get('tool_calls')
        if not tool_calls:
            normalized.append(message)
            continue
        # Canonical tool responses are positional, so align a complete parallel result batch
        # before the call IDs are discarded. Keep incomplete or ID-less batches as-is.
        call_order = {call.get('id'): i for i, call in enumerate(tool_calls)}
        end = index + 1
        while end < len(messages) and messages[end].get('role') in {'tool', 'tool_response'}:
            end += 1
        responses = messages[index + 1:end]
        if (None not in call_order and len(call_order) == len(tool_calls) == len(responses)
                and set(call_order) == {response.get('tool_call_id')
                                        for response in responses}):
            messages[index + 1:end] = sorted(responses, key=lambda response: call_order[response['tool_call_id']])
        for call in tool_calls:
            function = call.get('function', call)
            if call.get('id') and function.get('name'):
                call_names[call['id']] = function['name']
        turn_fields = {key: message[key] for key in _TURN_FIELDS if key in message}
        turn = {key: value for key, value in message.items() if key != 'tool_calls'}
        if turn.get('content') or turn.get('reasoning_content'):
            normalized.append(turn)
        normalized.extend({'role': 'tool_call', 'content': _call_payload(call), **turn_fields} for call in tool_calls)
    return normalized


def _call_payload(tool_call: Dict[str, Any]) -> Dict[str, Any]:
    """``{'name', 'arguments'}`` of one call; OpenAI wraps it under ``function`` and JSON-encodes arguments.

    The arguments form is preserved as given: the model jinja renders a str via ``tojson`` (an
    escaped JSON string) and a dict inline, so parsing here would fork training and inference
    tokens on spec-form messages. Renderers that want the parsed dict use ``_parse_tool_call``.
    """
    function = tool_call.get('function', tool_call)
    return {'name': function['name'], 'arguments': function.get('arguments', {})}


def denormalize_messages(messages: 'Messages') -> 'Messages':
    """Inverse of :func:`normalize_messages` for the OpenAI wire contract.

    Encoded features retain swift's internal messages (``role='tool_call'`` with a
    ``{'name', 'arguments'}`` content, ``role='tool_response'``), but twinkle's endpoints and the
    HTTP ``WireMessage`` schema speak the OpenAI role set. Fold each ``tool_call`` back into the
    preceding assistant's ``tool_calls`` and rename ``tool_response`` to ``tool``. Idempotent on
    messages already in OpenAI form, so it is safe to apply at the remote boundary unconditionally.
    """
    result: Messages = []
    for message in messages:
        role = message.get('role')
        if role == 'tool_call':
            content = message.get('content')
            if isinstance(content, str):
                content = json.loads(content)
            content = content or {}
            call: Dict[str, Any] = {
                'type': 'function',
                'function': {
                    'name': content.get('name'),
                    'arguments': content.get('arguments', {})
                },
            }
            if content.get('id'):
                call['id'] = content['id']
            if not result or result[-1].get('role') != 'assistant':
                result.append({'role': 'assistant', 'content': None})
            assistant = result[-1]
            assistant.setdefault('tool_calls', []).append(call)
            for key in _TURN_FIELDS:
                if key in message:
                    assistant[key] = message[key]
        elif role == 'tool_response':
            result.append({**message, 'role': 'tool'})
        else:
            # An assistant dict is copied: a following tool_call message is folded into it, and the
            # caller's messages (the encoded features) must not be rewritten in place.
            result.append(dict(message) if role == 'assistant' else message)
    return result


def update_generation_config_eos_token(generation_config, template):
    if generation_config is None:
        return
    stop_words = template.template_meta.stop_words
    eos_token_id = generation_config.eos_token_id
    if eos_token_id is None:
        eos_token_id = []
    elif isinstance(eos_token_id, int):
        eos_token_id = [eos_token_id]
    modified = False
    for stop_word in stop_words:
        if stop_word is None:
            continue
        if isinstance(stop_word, str):
            stop_word = template._tokenize(stop_word)
        if isinstance(stop_word, (list, tuple)) and len(stop_word) == 1 and stop_word[0] not in eos_token_id:
            eos_token_id.append(stop_word[0])
            modified = True
    if modified:
        generation_config.eos_token_id = eos_token_id
