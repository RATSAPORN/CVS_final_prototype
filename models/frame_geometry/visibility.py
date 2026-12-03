"""Visibility filter recovered from the earlier 2D validation experiment."""

import numpy as np


def visible_motion_track(track, times, width, height):
    """Keep a contiguous, nearly full-width track when boxes enter the frame."""
    t, boxes = track["t"], track["box"]
    diagnostic = {"original_frames": len(t), "original_range_s": [float(t[0]), float(t[-1])]}
    if len(t) < 8:
        return track, {**diagnostic, "reason": "too_few_frames"}

    widths = boxes[:, 2] - boxes[:, 0]
    edge = (
        (boxes[:, 0] < 0.03 * width)
        | (boxes[:, 2] > 0.97 * width)
        | (boxes[:, 1] < 0.03 * height)
        | (boxes[:, 3] > 0.97 * height)
    )
    sample = max(3, len(t) // 5)
    early, late = np.median(widths[:sample]), np.median(widths[-sample:])
    growth = (late - early) / max(early, late, 1e-9)
    if width <= 0 or height <= 0 or growth < 0.15 or edge[:sample].mean() < 0.20:
        return track, {**diagnostic, "reason": "no_clear_entry_clipping"}

    period = np.median(np.diff(t))
    valid = np.flatnonzero(widths >= 0.9 * np.quantile(widths, 0.95))
    breaks = np.flatnonzero((np.diff(valid) > 1) | (np.diff(t[valid]) > 1.5 * period)) + 1
    groups = np.split(valid, breaks)
    kept = max(groups, key=lambda group: t[group[-1]] - t[group[0]] if len(group) else -1)
    if len(kept) < 8:
        return track, {**diagnostic, "reason": "too_few_visible_frames"}
    start, end = t[kept[0]], t[kept[-1]]
    if end - start < max(0.25, 0.45 * (t[-1] - t[0])):
        return track, {**diagnostic, "reason": "visible_interval_too_short"}
    for value in times.values():
        requested = {"start": t[0], "end": t[-1]}.get(value, value)
        if isinstance(requested, (int, float)) and not start <= requested <= end:
            return track, {**diagnostic, "reason": "would_drop_requested_time"}
    if len(kept) == len(t):
        return track, {**diagnostic, "reason": "all_frames_visible"}
    filtered = {name: values[kept] for name, values in track.items()}
    return filtered, {
        **diagnostic, "reason": "applied", "retained_frames": len(kept),
        "retained_range_s": [float(start), float(end)],
    }
