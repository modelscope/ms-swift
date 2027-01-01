# Copyright (c) ModelScope Contributors. All rights reserved.
import torch


def merge_visual_embeddings(inputs_embeds, mixed_embeds, inputs, processor, config):
    """Map the vision tower's image-then-video rows into prompt order."""
    input_ids = inputs['input_ids'].expand(inputs_embeds.shape[:-1]).reshape(-1).to(inputs_embeds.device)
    hidden_size = inputs_embeds.shape[-1]
    features = mixed_embeds.reshape(-1, hidden_size).to(inputs_embeds)
    num_tokens = input_ids.numel()
    num_slots = num_tokens + features.shape[0]
    has_image = inputs.get('pixel_values') is not None
    has_video = inputs.get('pixel_values_videos') is not None

    # Text and visual rows occupy disjoint slots. Only scan a 1D mask per modality.
    positions = torch.arange(num_tokens, device=input_ids.device)
    slots = positions.clone()
    feature_rows = torch.arange(num_tokens, num_slots, device=input_ids.device)
    image_rows = video_rows = feature_rows
    if has_image and has_video:
        merge_length = processor.image_processor.merge_size**2
        image_tokens = (inputs['image_grid_thw'].prod(dim=-1) // merge_length).sum().to(input_ids.device)
        # Keep the split on device. An excess image placeholder must hit the same bounds check as an excess video.
        image_rows = feature_rows.masked_fill(feature_rows >= num_tokens + image_tokens, num_slots)
        video_rows = feature_rows + image_tokens
    if has_image:
        slots.masked_scatter_(input_ids == config.image_token_id, image_rows)
    if has_video:
        slots.masked_scatter_(input_ids == config.video_token_id, video_rows)

    # Invert the map. Unused features after truncation target a discarded row with zero gradient.
    destinations = positions.new_full((num_slots, ), num_tokens)
    destinations.scatter_(0, slots, positions)
    output = torch.cat((inputs_embeds.reshape(-1, hidden_size), inputs_embeds.new_empty((1, hidden_size))))
    output.index_copy_(0, destinations[num_tokens:], features)
    return output[:-1].view_as(inputs_embeds)
