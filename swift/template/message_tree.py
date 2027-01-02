# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
from itertools import takewhile
from typing import Any, Dict, List


def merge_message_branches(branches: List[Dict[str, Any]]) -> Dict[str, Any]:
    first = branches[0]
    ids = [row['input_ids'] for row in branches]
    labels = [row['labels'] for row in branches]
    first_labels = [next((i for i, label in enumerate(row) if label != -100), 0) for row in labels]
    shared = sum(1 for _ in takewhile(lambda values: len(set(values)) == 1, zip(*ids)))
    # Each suffix needs its original predictor for the first supervised token.
    shared = min(shared, min(first_labels) - 1)
    if shared < 1 or any(row['mm_token_type_ids'][shared:].any() for row in branches):
        raise ValueError('Message tree branches must share the entire image prefix and an unsupervised split.')
    if any(not torch.equal(row['mm_token_type_ids'][:shared], first['mm_token_type_ids'][:shared])
           or not torch.equal(row['image_grid_thw'], first['image_grid_thw'])
           or not torch.equal(row['pixel_values'], first['pixel_values']) for row in branches[1:]):
        raise ValueError('Message tree branches must have identical preprocessed images.')
    result = dict(first)
    for key in ('input_ids', 'labels', 'loss_scale'):
        if any(key in row for row in branches):
            if not all(key in row for row in branches):
                raise ValueError(f'Message tree branches must use compatible {key}.')
            result[key] = first[key][:shared] + [value for row in branches for value in row[key][shared:]]
    result['mm_token_type_ids'] = torch.cat(
        [first['mm_token_type_ids'][:shared], *(row['mm_token_type_ids'][shared:] for row in branches)])
    result['message_tree_lengths'] = [shared, *(len(row) - shared for row in ids)]
    return result


def message_tree_attention_mask(branch_ids: torch.Tensor) -> torch.Tensor:
    length = branch_ids.shape[-1]
    query, key = branch_ids[:, :, None], branch_ids[:, None, :]
    positions = torch.arange(length, device=branch_ids.device)
    causal = positions[:, None] >= positions[None, :]
    visible = (query >= 0) & ((key == 0) | ((query == key) & (query > 0)))
    # Right-padding rows attend to themselves so every row has a valid key.
    padding = (query < 0) & (positions[:, None] == positions[None, :])
    return ((causal & visible) | padding).unsqueeze(1)
