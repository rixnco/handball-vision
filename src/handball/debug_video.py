from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .change_detector import ChangeEvent, TransitionDetector
from .pose_detector import PersonPose
from .timecode import seconds_to_timecode
from .zones import ZoneSet


class DebugVideoWriter:
    def __init__(self, path: str | Path, fps: float, frame_size: tuple[int, int]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(str(self.path), fourcc, fps, frame_size)
        if not self._writer.isOpened():
            raise RuntimeError(f"Unable to create debug video: {self.path}")

    def write(self, frame: np.ndarray) -> None:
        self._writer.write(frame)

    def close(self) -> None:
        self._writer.release()

    def __enter__(self) -> DebugVideoWriter:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()


def _draw_filled_polygon(
    image: np.ndarray,
    polygon: np.ndarray,
    color: tuple[int, int, int],
    alpha: float,
) -> None:
    overlay = image.copy()
    cv2.fillPoly(overlay, [polygon], color)
    cv2.addWeighted(overlay, alpha, image, 1.0 - alpha, 0, image)
    cv2.polylines(image, [polygon], True, color, 3, cv2.LINE_AA)


def annotate_frame(
    frame: np.ndarray,
    zones: ZoneSet,
    people: list[PersonPose],
    observed: dict[tuple[str, int], str | None],
    detector: TransitionDetector,
    frame_index: int,
    timestamp: float,
    fps: float,
    frame_events: list[ChangeEvent] | None = None,
) -> np.ndarray:
    output = frame.copy()
    frame_events = frame_events or []

    for side in zones.sides:
        _draw_filled_polygon(output, side.waiting.polygon, (80, 80, 180), 0.16)
        _draw_filled_polygon(output, side.crossing.polygon, (0, 180, 255), 0.20)

        wx, wy = side.waiting.polygon[0]
        px, py = side.crossing.polygon[0]
        cv2.putText(
            output,
            f"{side.name} WAITING",
            (int(wx), max(30, int(wy) - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (180, 180, 255),
            2,
        )
        cv2.putText(
            output,
            f"{side.name} CROSSING",
            (int(px), max(30, int(py) - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 220, 255),
            2,
        )

    for person in people:
        x1, y1, x2, y2 = person.box
        track_text = "?" if person.track_id is None else str(person.track_id)
        current_zone = (
            observed.get((person.zone_name, person.track_id))
            if person.track_id is not None
            else None
        )
        confirmed = (
            detector.confirmed_zone(person.zone_name, person.track_id)
            if person.track_id is not None
            else None
        )
        candidate, progress = (
            detector.candidate_progress(person.zone_name, person.track_id)
            if person.track_id is not None
            else (None, 0)
        )

        if current_zone == "waiting":
            box_color = (180, 100, 255)
        elif current_zone == "crossing":
            box_color = (0, 220, 255)
        else:
            box_color = (120, 120, 120)

        cv2.rectangle(output, (x1, y1), (x2, y2), box_color, 2)
        if person.ground is not None:
            cv2.circle(output, person.ground.point, 7, box_color, -1)
            source = f"{person.ground.source} {person.ground.confidence:.2f}"
        else:
            source = "no-leg-pose"

        label = (
            f"{person.zone_name} ID {track_text} obs={current_zone or '-'} "
            f"state={confirmed or '-'} cand={candidate or '-'}:{progress} {source}"
        )
        cv2.putText(
            output,
            label,
            (x1, max(25, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            box_color,
            2,
        )

    for index, event in enumerate(frame_events):
        event_label = "ENTREE" if event.kind == "entry" else "EXIT"
        cv2.putText(
            output,
            f"{event_label} {event.team_name} ID {event.track_id}",
            (30, 90 + index * 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            3,
        )

    cv2.putText(
        output,
        f"frame={frame_index} tc={seconds_to_timecode(timestamp, fps)} t={timestamp:.2f}s",
        (30, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
    )
    return output
