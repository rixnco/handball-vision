from __future__ import annotations

import math


def parse_time_to_seconds(value: str) -> float:
    """Convertit ``90``, ``01:30`` ou ``00:01:30.5`` en secondes."""
    value = value.strip()
    if not value:
        raise ValueError("La valeur de temps est vide.")

    parts = value.split(":")
    try:
        if len(parts) == 1:
            seconds = float(parts[0])
        elif len(parts) == 2:
            minutes, raw_seconds = parts
            seconds = int(minutes) * 60 + float(raw_seconds)
        elif len(parts) == 3:
            hours, minutes, raw_seconds = parts
            seconds = int(hours) * 3600 + int(minutes) * 60 + float(raw_seconds)
        else:
            raise ValueError
    except ValueError as exc:
        raise ValueError(f"Format temps invalide : {value!r}") from exc

    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Time must be greater than or equal to zero.")
    return seconds


def seconds_to_timecode(seconds: float, fps: float) -> str:
    """Convertit des secondes en timecode non drop-frame HH:MM:SS:FF."""
    if fps <= 0 or not math.isfinite(fps):
        raise ValueError("Frames per second must be positive.")
    if not math.isfinite(seconds):
        raise ValueError("Time must be finite.")

    nominal_fps = max(1, round(fps))
    total_frames = max(0, round(seconds * nominal_fps))
    hours, remainder = divmod(total_frames, 3600 * nominal_fps)
    minutes, remainder = divmod(remainder, 60 * nominal_fps)
    secs, frames = divmod(remainder, nominal_fps)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}:{frames:02d}"
