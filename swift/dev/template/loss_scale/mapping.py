# Copyright (c) ModelScope Contributors. All rights reserved.
from .agent import AgentFlanLossScale, AlphaUmiLossScale, HermesLossScale, QwenLossScale, REACTLossScale
from .base import ALL_BASE_STRATEGY, ConcatLossScale, LossScale
from .other import IgnoreEmptyThinkLossScale

# Add your loss scale here, use --loss_scale xxx to train
loss_scale_map = {
    "base": LossScale,
    "ignore_empty_think": IgnoreEmptyThinkLossScale,
    # agent
    "react": REACTLossScale,
    "hermes": HermesLossScale,
    "qwen": QwenLossScale,
    "agentflan": AgentFlanLossScale,
    "alpha_umi": AlphaUmiLossScale,
}


def get_loss_scale(loss_scale: str) -> LossScale:
    """Create a loss scale from a '+'-separated spec: an optional base strategy
    ('default', 'last_round', 'all', ...) followed by one or more loss scale types.

    Chained loss scales apply sequentially and their weights multiply; multiple types
    return a ``ConcatLossScale`` wrapping them.
    """
    parts = loss_scale.split("+")
    if parts[0] in ALL_BASE_STRATEGY:
        base_strategy = parts[0]
        ls_names = parts[1:] or ["base"]
    else:
        base_strategy = "default"
        ls_names = parts
    unknown = [name for name in ls_names if name not in loss_scale_map]
    if unknown:
        # Unknown segments (a typo, or a trailing '+' naming an empty segment) name themselves
        # instead of surfacing as a bare KeyError from the map lookup.
        raise ValueError(f"Unknown loss_scale segment(s) {unknown} in {loss_scale!r}; "
                         f"available: {sorted(loss_scale_map)} (base strategies: {sorted(ALL_BASE_STRATEGY)})")
    if len(ls_names) == 1:
        return loss_scale_map[ls_names[0]](base_strategy)
    # base_strategy is owned by the outer ConcatLossScale; sub scales never reference it,
    # so any valid placeholder ('default') works here.
    sub_loss_scales = [loss_scale_map[name]("default") for name in ls_names]
    return ConcatLossScale(sub_loss_scales, base_strategy)
