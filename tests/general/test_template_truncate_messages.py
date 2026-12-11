# Copyright (c) ModelScope Contributors. All rights reserved.
import itertools
import torch
import unittest
from types import SimpleNamespace

from swift.arguments.base_args.template_args import TemplateArguments
from swift.template.base import MaxLengthError, Template
from swift.template.template_inputs import StdTemplateInputs


class _MockMultimodalTemplate(Template):
    """Minimal self-contained Template harness for testing message_right truncation."""

    IMG_PAD = 151655
    VID_PAD = 151656
    AUD_PAD = 151657
    VISION_START = 151652
    VISION_END = 151653

    def __init__(self, max_length: int, *, is_training: bool = True, task_type: str = 'causal_lm'):
        # Bypass heavy ProcessorMixin.__init__ so unit tests run standalone on CPU.
        self.max_length = max_length
        self.truncation_strategy = 'message_right'
        self.mode = 'train' if is_training else 'pt'
        self.task_type = task_type
        self.placeholder_tokens = [self.IMG_PAD, self.VID_PAD, self.AUD_PAD]
        self.model_meta = SimpleNamespace(is_multimodal=True)
        self.load_images = False
        self.root_image_dir = None
        self.max_pixels = None
        self.processor = None
        self.encode_calls = 0

    @property
    def is_training(self) -> bool:
        return self.mode == 'train'

    def _preprocess_inputs(self, inputs: StdTemplateInputs) -> None:
        pass

    def _encode_for_mode(self, inputs: StdTemplateInputs):
        self.encode_calls += 1
        # Deterministic tokenizer: each whitespace-separated word -> 1 token,
        # each <image>/<video>/<audio> expands using the aligned media item's integer token count,
        # plus 2 framing tokens per message (start/end role markers).
        img_cursor = 0
        vid_cursor = 0
        aud_cursor = 0
        input_ids = []
        labels = []
        mm_types = []
        img_grid = []

        def _append_segment(text: str, trainable: bool):
            nonlocal img_cursor, vid_cursor, aud_cursor
            for tok in text.split():
                if tok == '<image>':
                    n = int(inputs.images[img_cursor])
                    img_cursor += 1
                    img_grid.append(n)
                    seg = [self.VISION_START] + [self.IMG_PAD] * n + [self.VISION_END]
                    mm = [0] + [1] * n + [0]
                elif tok == '<video>':
                    n = int(inputs.videos[vid_cursor])
                    vid_cursor += 1
                    seg = [self.VISION_START] + [self.VID_PAD] * n + [self.VISION_END]
                    mm = [0] + [2] * n + [0]
                elif tok == '<audio>':
                    n = int(inputs.audios[aud_cursor])
                    aud_cursor += 1
                    seg = [self.AUD_PAD] * n
                    mm = [3] * n
                else:
                    seg = [100 + (abs(hash(tok)) % 1000)]
                    mm = [0]
                input_ids.extend(seg)
                labels.extend(seg if trainable else [-100] * len(seg))
                mm_types.extend(mm)

        if inputs.system:
            input_ids.extend([1, 2])
            labels.extend([-100, -100])
            mm_types.extend([0, 0])
            _append_segment(inputs.system, trainable=False)

        for msg in inputs.messages:
            role = msg['role']
            trainable = self.is_training and role in {'assistant', 'tool_call'} and (msg.get('loss') is not False)
            input_ids.extend([3, 4])
            labels.extend([3, 4] if trainable else [-100, -100])
            mm_types.extend([0, 0])
            rc = msg.get('reasoning_content') or msg.get('reasoning')
            if isinstance(rc, str) and rc:
                input_ids.extend([5, 6])
                labels.extend([5, 6] if trainable else [-100, -100])
                mm_types.extend([0, 0])
                _append_segment(rc, trainable=trainable)
            _append_segment(msg.get('content') or '', trainable=trainable)

        # Strict invariant: every provided media item MUST be consumed (no orphan media!).
        assert img_cursor == len(inputs.images), f'orphan images: consumed {img_cursor} vs {len(inputs.images)}'
        assert vid_cursor == len(inputs.videos), f'orphan videos: consumed {vid_cursor} vs {len(inputs.videos)}'
        assert aud_cursor == len(inputs.audios), f'orphan audios: consumed {aud_cursor} vs {len(inputs.audios)}'

        return {
            'input_ids': input_ids,
            'labels': labels if self.is_training else None,
            'mm_token_type_ids': torch.tensor(mm_types, dtype=torch.long),
            'image_grid_thw': list(img_grid),
            'kept_messages': [dict(m) for m in inputs.messages],
            'kept_images': list(inputs.images),
            'kept_videos': list(inputs.videos),
            'kept_audios': list(inputs.audios),
            'kept_objects': dict(inputs.objects),
        }


class TestTemplateTruncateByMessages(unittest.TestCase):

    def test_non_overflowing_sample_does_single_encode(self):
        tmpl = _MockMultimodalTemplate(max_length=100)
        inputs = StdTemplateInputs(
            messages=[
                {
                    'role': 'user',
                    'content': 'hello world'
                },
                {
                    'role': 'assistant',
                    'content': 'hi there'
                },
            ], )
        out = tmpl._encode_truncated(inputs)
        self.assertEqual(tmpl.encode_calls, 1)
        self.assertEqual(len(out['kept_messages']), 2)
        self.assertLessEqual(out['length'], 100)

    def test_multiturn_text_keeps_maximal_whole_message_prefix(self):
        # Each message has 2 framing + 5 word tokens = 7 tokens -> 2 msgs/turn = 14 tokens/turn.
        msgs = []
        for i in range(6):
            msgs.append({'role': 'user', 'content': f'u{i} w1 w2 w3 w4'})
            msgs.append({'role': 'assistant', 'content': f'a{i} r1 r2 r3 r4'})
        # Full = 84 tokens. max_length = 45 -> fits exactly 3 full turns (6 msgs = 42 tokens).
        tmpl = _MockMultimodalTemplate(max_length=45)
        out = tmpl._encode_truncated(StdTemplateInputs(messages=msgs))
        self.assertEqual(out['length'], 42)
        self.assertEqual(len(out['kept_messages']), 6)
        self.assertEqual(out['kept_messages'][-1]['content'], 'a2 r1 r2 r3 r4')

    def test_multimodal_syncs_images_videos_audios_and_system_media(self):
        # System has 1 image (4 tokens). Turns carry variable-sized images/videos/audios.
        msgs = [
            {
                'role': 'user',
                'content': 'turn0 <image> check'
            },
            {
                'role': 'assistant',
                'content': 'ans0 ok'
            },
            {
                'role': 'user',
                'content': 'turn1 <image> <video> inspect'
            },
            {
                'role': 'assistant',
                'content': 'ans1 done'
            },
            {
                'role': 'user',
                'content': 'turn2 <image> <audio> huge'
            },
            {
                'role': 'assistant',
                'content': 'ans2 final'
            },
        ]
        # Token breakdown:
        # system: 2 + (1+4+1) = 8
        # turn0 (2 msgs): [2 + 1 + (1+6+1) + 1 = 12] + [2 + 2 = 4] = 16  (cum = 24)
        # turn1 (2 msgs): [2 + 1 + (1+10+1) + (1+8+1) + 1 = 26] + [2 + 2 = 4] = 30  (cum = 54)
        # turn2 (2 msgs): [2 + 1 + (1+20+1) + 12 + 1 = 38] + [2 + 2 = 4] = 42  (cum = 96)
        inputs = StdTemplateInputs(
            system='<image>',
            messages=msgs,
            images=[4, 6, 10, 20],
            videos=[8],
            audios=[12],
        )
        tmpl = _MockMultimodalTemplate(max_length=60)
        out = tmpl._encode_truncated(inputs)

        self.assertEqual(out['length'], 54)
        self.assertEqual(len(out['kept_messages']), 4)
        self.assertEqual(out['kept_images'], [4, 6, 10])
        self.assertEqual(out['kept_videos'], [8])
        self.assertEqual(out['kept_audios'], [])
        self.assertEqual(out['image_grid_thw'], [4, 6, 10])
        # Verify mm_token_type_ids image runs match image_grid_thw 1:1
        img_runs = [sum(1 for _ in g) for v, g in itertools.groupby(out['mm_token_type_ids'].tolist()) if v == 1]
        self.assertEqual(img_runs, [4, 6, 10])

    def test_large_variable_resolution_trajectory_uses_bounded_reencodes(self):
        # 30 turns (60 messages) with varying image token counts (4..34 tokens).
        msgs = []
        imgs = []
        for i in range(30):
            img_toks = 4 + (i % 6) * 6
            imgs.append(img_toks)
            msgs.append({'role': 'user', 'content': f'step{i} <image> observe screen'})
            msgs.append({'role': 'assistant', 'content': f'action{i} click button'})
        tmpl = _MockMultimodalTemplate(max_length=260)
        # Attach a lightweight word-level tokenizer so estimator hits near-exact k in <=3 total calls.
        tmpl.processor = SimpleNamespace(tokenizer=lambda text, **kwargs: {'input_ids': list(range(len(text.split())))})
        out = tmpl._encode_truncated(StdTemplateInputs(messages=msgs, images=imgs))
        trunc_calls = tmpl.encode_calls

        self.assertLessEqual(out['length'], 260)
        self.assertEqual(out['kept_messages'][-1]['role'], 'assistant')
        self.assertEqual(len(out['kept_images']), len(out['kept_messages']) // 2)
        # Verify maximality: adding the next turn must exceed max_length.
        next_k = len(out['kept_messages']) + 2
        probe = StdTemplateInputs(messages=msgs[:next_k], images=imgs[:next_k // 2])
        self.assertGreater(len(tmpl._encode_for_mode(probe)['input_ids']), 260)
        # Initial full encode + 1-2 verification encodes (vs O(M)=60 naive re-encodes).
        self.assertLessEqual(trunc_calls, 4)

    def test_agent_tool_calls_preserve_parallel_batch_and_drop_dangling_tool(self):
        # Turn 1: user -> assistant(think) + tool_call_1 + tool_call_2 -> tool_1 + tool_2 -> assistant(reply)
        msgs = [
            {
                'role': 'user',
                'content': 'u0 a b c'
            },  # 2+4 = 6
            {
                'role': 'assistant',
                'content': 'think1 a b'
            },  # 2+3 = 5  (cum 11)
            {
                'role': 'tool_call',
                'content': 'tc1 a b'
            },  # 2+3 = 5  (cum 16)
            {
                'role': 'tool_call',
                'content': 'tc2 a b'
            },  # 2+3 = 5  (cum 21) -> valid k=4
            {
                'role': 'tool',
                'content': 'tr1 a b c d'
            },  # 2+5 = 7  (cum 28)
            {
                'role': 'tool',
                'content': 'tr2 a b c d'
            },  # 2+5 = 7  (cum 35)
            {
                'role': 'assistant',
                'content': 'final answer x y z'
            },  # 2+5 = 7  (cum 42)
        ]
        # max_length=32 cannot fit final assistant (42); must drop trailing tool_1/tool_2 too -> stop at k=4 (21).
        tmpl = _MockMultimodalTemplate(max_length=32)
        out = tmpl._encode_truncated(StdTemplateInputs(messages=msgs))
        self.assertEqual(len(out['kept_messages']), 4)
        self.assertEqual([m['role'] for m in out['kept_messages']], ['user', 'assistant', 'tool_call', 'tool_call'])
        self.assertEqual(out['length'], 21)

        # max_length=18 cannot fit the full parallel tool_call batch (21); must NOT split tc1/tc2 or assistant/tc1!
        tmpl_tight = _MockMultimodalTemplate(max_length=18)
        with self.assertRaises(MaxLengthError):
            tmpl_tight._encode_truncated(StdTemplateInputs(messages=msgs))

    def test_non_sft_modes_and_args_reject_message_right(self):
        msgs = [{'role': 'user', 'content': 'u0'}, {'role': 'assistant', 'content': 'a0'}]
        for bad_mode in ('transformers', 'vllm', 'rlhf', 'kto'):
            tmpl = _MockMultimodalTemplate(max_length=16, is_training=True)
            tmpl.mode = bad_mode
            with self.assertRaises(ValueError):
                tmpl._encode_truncated(StdTemplateInputs(messages=msgs))

        tmpl_seq = _MockMultimodalTemplate(max_length=16, is_training=True, task_type='seq_cls')
        with self.assertRaises(ValueError):
            tmpl_seq._encode_truncated(StdTemplateInputs(messages=msgs))

        from swift.arguments.infer_args import InferArguments
        from swift.arguments.rlhf_args import RLHFArguments
        from swift.megatron.arguments.rlhf_args import MegatronRLHFArguments

        for cls, extra in (
            (RLHFArguments, {
                'rlhf_type': 'dpo'
            }),
            (RLHFArguments, {
                'rlhf_type': 'grpo'
            }),
            (MegatronRLHFArguments, {
                'rlhf_type': 'dpo'
            }),
            (InferArguments, {}),
        ):
            obj = object.__new__(cls)
            obj.truncation_strategy = 'message_right'
            for k, v in extra.items():
                setattr(obj, k, v)
            if cls is MegatronRLHFArguments:
                with self.assertRaises(ValueError):
                    obj._init_truncation_strategy()
            else:
                with self.assertRaises(ValueError):
                    obj.__post_init__()

    def test_estimator_counts_reasoning_content_and_avoids_excess_reencodes(self):
        # 20 turns where reasoning_content dominates each assistant turn (like Qwen4 thinking data).
        msgs = []
        for i in range(20):
            msgs.append({'role': 'user', 'content': f'q{i} a b'})
            msgs.append({
                'role': 'assistant',
                'reasoning_content': ' '.join(f'think{j}' for j in range(40)),
                'content': f'ans{i}',
            })
        tmpl = _MockMultimodalTemplate(max_length=350)
        # Attach a simple whitespace tokenizer so _estimate_message_token_costs tokenizes exact words.
        tmpl.processor = SimpleNamespace(tokenizer=True)
        tmpl._tokenize = lambda s: s.split()
        out = tmpl._encode_truncated(StdTemplateInputs(messages=msgs))
        self.assertLessEqual(out['length'], 350)
        self.assertEqual(out['kept_messages'][-1]['role'], 'assistant')
        # 1 initial encode + at most 2 verification probes (no log2(M) binary search drift).
        self.assertLessEqual(tmpl.encode_calls, 3)

    def test_all_masked_labels_after_truncation_raises_max_length_error(self):
        msgs = [
            {
                'role': 'user',
                'content': 'u0 a b'
            },
            {
                'role': 'assistant',
                'content': 'a0 a b',
                'loss': False
            },
            {
                'role': 'user',
                'content': 'u1 a b c d e f g'
            },
            {
                'role': 'assistant',
                'content': 'a1 a b c d e f g'
            },
        ]
        tmpl = _MockMultimodalTemplate(max_length=15)
        with self.assertRaises(MaxLengthError):
            tmpl._encode_truncated(StdTemplateInputs(messages=msgs))

    def test_single_turn_overflow_raises_max_length_error(self):
        msgs = [
            {
                'role': 'user',
                'content': 'w ' * 30
            },
            {
                'role': 'assistant',
                'content': 'r ' * 30
            },
        ]
        tmpl = _MockMultimodalTemplate(max_length=20)
        with self.assertRaises(MaxLengthError):
            tmpl._encode_truncated(StdTemplateInputs(messages=msgs))

    def test_objects_sliced_in_sync_with_messages(self):
        msgs = [
            {
                'role': 'user',
                'content': 'find <ref-object> at <bbox>'
            },
            {
                'role': 'assistant',
                'content': 'found obj1'
            },
            {
                'role': 'user',
                'content': 'now <ref-object> at <bbox>'
            },
            {
                'role': 'assistant',
                'content': 'found obj2'
            },
        ]
        inputs = StdTemplateInputs(
            messages=msgs,
            objects={
                'ref': ['cat', 'dog'],
                'bbox': [[0, 0, 10, 10], [20, 20, 30, 30]],
                'image_id': [0, 0]
            },
        )
        tmpl = _MockMultimodalTemplate(max_length=14)
        out = tmpl._encode_truncated(inputs)
        self.assertEqual(len(out['kept_messages']), 2)
        self.assertEqual(out['kept_objects'], {'ref': ['cat'], 'bbox': [[0, 0, 10, 10]], 'image_id': [0]})

    def test_template_arguments_accepts_message_right(self):
        args = TemplateArguments(truncation_strategy='message_right', max_length=4096)
        args.remove_unused_columns = True
        kwargs = args.get_template_kwargs()
        self.assertEqual(kwargs['truncation_strategy'], 'message_right')
        self.assertEqual(kwargs['max_length'], 4096)


if __name__ == '__main__':
    unittest.main()
