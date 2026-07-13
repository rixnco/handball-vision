from __future__ import annotations

import csv
from pathlib import Path
from typing import Literal

from .change_detector import ChangeEvent
from .timecode import seconds_to_timecode

DEFAULT_MARKER_COLOR = "GREEN"
RESOLVE_COLOR_MAP = {
    "RED": "ResolveColorRed",
    "BLUE": "ResolveColorBlue",
    "GREEN": "ResolveColorGreen",
    "YELLOW": "ResolveColorYellow",
    "PINK": "ResolveColorPink",
    "PURPLE": "ResolveColorPurple",
    "FUCHSIA": "ResolveColorFuchsia",
    "ROSE": "ResolveColorRose",
    "LAVENDER": "ResolveColorLavender",
    "SKY": "ResolveColorSky",
    "MINT": "ResolveColorMint",
    "LEMON": "ResolveColorLemon",
    "SAND": "ResolveColorSand",
    "COCOA": "ResolveColorCocoa",
    "CREAM": "ResolveColorCream",
}

EventKind = Literal["entry", "exit"]


def _event_name(event: ChangeEvent) -> str:
    match event.kind:
        case "entry":
            return f"Entry {event.team_name}"
        case "exit":
            return f"Exit {event.team_name}"
        case _:
            raise ValueError(f"Unsupported event kind: {event.kind!r}")


def _event_comment(event: ChangeEvent) -> str:
    return (
        f"track={event.track_id}; "
        f"{event.from_zone}->{event.to_zone}; "
        f"source={event.ground_source}; "
        f"confidence={event.ground_confidence:.2f}"
    )


def _normalize_resolve_color(color: str) -> str:
    """
    Convert project marker colors to DaVinci Resolve EDL color identifiers.

    Examples:
        RED -> ResolveColorRed
        BLUE -> ResolveColorBlue
    """
    normalized = color.strip().replace(" ", "_").upper()
    return RESOLVE_COLOR_MAP.get(normalized, "ResolveColorGreen")


def _increment_timecode_one_frame(timecode: str, fps: float) -> str:
    """
    Increment a non-drop-frame timecode by exactly one frame.
    """
    fps_int = max(1, round(fps))

    try:
        hours, minutes, seconds, frames = (int(part) for part in timecode.split(":"))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid timecode: {timecode!r}") from exc

    total_frames = hours * 3600 * fps_int + minutes * 60 * fps_int + seconds * fps_int + frames + 1

    new_hours, remainder = divmod(total_frames, 3600 * fps_int)
    new_minutes, remainder = divmod(remainder, 60 * fps_int)
    new_seconds, new_frames = divmod(remainder, fps_int)

    return f"{new_hours:02d}:{new_minutes:02d}:{new_seconds:02d}:{new_frames:02d}"


def export_davinci_csv(
    events: list[ChangeEvent],
    path: str | Path,
    fps: float,
    pre_roll: float = 1.0,
    colors: dict[str, str] | None = None,
) -> Path:
    """
    Export events to the project's marker CSV format.
    """
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    palette = colors or {}

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "Timecode In",
                "Color",
                "Name",
                "Comment",
            ],
        )
        writer.writeheader()

        for event in sorted(events, key=lambda item: item.timestamp):
            marker_time = max(0.0, event.timestamp - pre_roll)

            writer.writerow(
                {
                    "Timecode In": seconds_to_timecode(marker_time, fps),
                    "Color": palette.get(event.team_name, DEFAULT_MARKER_COLOR),
                    "Name": _event_name(event),
                    "Comment": _event_comment(event),
                }
            )

    return output_path


def export_davinci_edl(
    events: list[ChangeEvent],
    path: str | Path,
    fps: float,
    pre_roll: float = 1.0,
    colors: dict[str, str] | None = None,
    title: str = "Handball transitions",
) -> Path:
    """
    Export events as a DaVinci Resolve timeline-marker EDL.

    This is a marker EDL, not a conventional editing/conform EDL.
    Each marker has a duration of one frame.
    """
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    palette = colors or {}
    ordered_events = sorted(events, key=lambda item: item.timestamp)

    lines = [
        f"TITLE: {title}",
        "FCM: NON-DROP FRAME",
        "",
    ]

    for index, event in enumerate(ordered_events, start=1):
        marker_seconds = max(0.0, event.timestamp - pre_roll)
        marker_in = seconds_to_timecode(marker_seconds, fps)
        marker_out = _increment_timecode_one_frame(marker_in, fps)

        name = _event_name(event)
        comment = _event_comment(event)
        color = _normalize_resolve_color(palette.get(event.team_name, DEFAULT_MARKER_COLOR))

        # Resolve marker EDL event.
        #
        # The source and record timecodes are intentionally identical.
        # The event lasts one frame and is interpreted as a timeline marker.
        lines.append(
            f"{index:03d}  001      V     C        "
            f"{marker_in} {marker_out} "
            f"{marker_in} {marker_out}"
        )

        # Resolve-specific marker metadata:
        #   C = color
        #   M = marker name
        #   D = marker duration in frames
        lines.append(f" |C:{color} |M:{name} |D:1")

        # Additional human-readable metadata.
        # Resolve versions may display or ignore this comment line,
        # so the essential marker name remains in |M: above.
        lines.append(f"* {comment}")
        lines.append("")

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as stream:
        stream.write("\n".join(lines))

    return output_path


def export_davinci_markers(
    events: list[ChangeEvent],
    csv_path: str | Path,
    edl_path: str | Path,
    fps: float,
    pre_roll: float = 1.0,
    colors: dict[str, str] | None = None,
    title: str = "Handball transitions",
) -> tuple[Path, Path]:
    """
    Export both the CSV analysis file and the Resolve marker EDL.
    """
    created_csv = export_davinci_csv(
        events=events,
        path=csv_path,
        fps=fps,
        pre_roll=pre_roll,
        colors=colors,
    )

    created_edl = export_davinci_edl(
        events=events,
        path=edl_path,
        fps=fps,
        pre_roll=pre_roll,
        colors=colors,
        title=title,
    )

    return created_csv, created_edl
