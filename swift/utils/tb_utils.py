# Copyright (c) ModelScope Contributors. All rights reserved.

import os
from typing import Dict, List, Optional, Tuple

Item = Dict[str, float]
TB_COLOR, TB_COLOR_SMOOTH = '#FFE2D9', '#FF7043'


def read_tensorboard_file(fpath: str) -> Dict[str, List[Item]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    if not os.path.isfile(fpath):
        raise FileNotFoundError(f'fpath: {fpath}')
    ea = EventAccumulator(fpath)
    ea.Reload()
    res: Dict[str, List[Item]] = {}
    tags = ea.Tags()['scalars']
    for tag in tags:
        values = ea.Scalars(tag)
        r: List[Item] = []
        for v in values:
            r.append({'step': v.step, 'value': v.value})
        res[tag] = r
    return res


def tensorboard_smoothing(values: List[float], smooth: float = 0.9) -> List[float]:
    norm_factor = 0
    x = 0
    res: List[float] = []
    for i in range(len(values)):
        x = x * smooth + values[i]  # Exponential decay
        norm_factor *= smooth
        norm_factor += 1
        res.append(x / norm_factor)
    return res


def plot_images(images_dir: str,
                tb_dir: str,
                smooth_key: Optional[List[str]] = None,
                smooth_val: float = 0.9,
                figsize: Tuple[int, int] = (8, 5),
                dpi: int = 100) -> None:
    """Using tensorboard's data content to plot images"""
    import matplotlib.pyplot as plt
    if not os.path.exists(tb_dir):
        return
    smooth_key = smooth_key or []
    os.makedirs(images_dir, exist_ok=True)

    matches = []
    for root, dirs, files in os.walk(tb_dir):
        for f in files:
            if f.startswith('events.out.tfevents.'):
                matches.append(os.path.join(root, f))
    if not matches:
        return
    # Merge all event files found under tb_dir (e.g. multiple runs or resumed training).
    matches.sort()
    merged: Dict[str, Dict[int, Item]] = {}
    for tb_path in matches:
        for tag, items in read_tensorboard_file(tb_path).items():
            by_step = merged.setdefault(tag, {})
            for item in items:
                by_step[item['step']] = item
    data = {tag: [step_map[step] for step in sorted(step_map)] for tag, step_map in merged.items()}

    for k in data.keys():
        _data = data[k]
        steps = [d['step'] for d in _data]
        values = [d['value'] for d in _data]
        if len(values) == 0:
            continue
        _, ax = plt.subplots(1, 1, squeeze=True, figsize=figsize, dpi=dpi)
        ax.set_title(k)
        if len(values) == 1:
            ax.scatter(steps, values, color=TB_COLOR_SMOOTH)
        elif k in smooth_key:
            ax.plot(steps, values, color=TB_COLOR, label='original')
            values_s = tensorboard_smoothing(values, smooth_val)
            ax.plot(steps, values_s, color=TB_COLOR_SMOOTH, label='smoothed')
            ax.legend()
        else:
            ax.plot(steps, values, color=TB_COLOR_SMOOTH)
        fpath = os.path.join(images_dir, k.replace('/', '_').replace('.', '_'))
        plt.savefig(fpath, dpi=dpi, bbox_inches='tight')
        plt.close()
