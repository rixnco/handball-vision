from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2

from .assignments import TeamAssignment
from .change_detector import ChangeEvent, TransitionDetector
from .debug_video import DebugVideoWriter, annotate_frame
from .export_csv import export_davinci_markers
from .pose_detector import PersonPose, PoseTracker
from .track_history import TrackHistory, TrackObservation
from .zones import ZoneSet

QuantizationType = Literal[
    "8",
    "16",
    "32",
    "int8",
    "fp16",
    "fp32",
    "w8a8",
    "w16a16",
    "w8a16",
    "w8a32",
]


@dataclass(frozen=True, slots=True)
class DetectionRunConfig:
    video_path: Path
    output_dir: Path
    offset_seconds: float
    model: str
    tracker: str
    device: str
    imgsz: int
    confidence: float
    iou: float
    min_keypoint_confidence: float
    every: int
    confirm_frames: int
    transition_timeout: float
    track_cooldown: float
    stale_track_seconds: float
    pre_roll: float
    quantize: QuantizationType
    debug_video: bool
    debug_every_frame: bool
    max_seconds: float | None = None


@dataclass(frozen=True, slots=True)
class DetectionRunResult:
    events: tuple[ChangeEvent, ...]
    csv_path: Path
    edl_path: Path
    debug_path: Path
    fps: float
    width: int
    height: int
    frame_count: int
    start_frame: int
    processed_frames: int
    processed_video_seconds: float
    elapsed_seconds: float


def run_detection(
    config: DetectionRunConfig,
    zones: ZoneSet,
    assignments: dict[str, TeamAssignment],
    *,
    on_event: Callable[[ChangeEvent, float], None] | None = None,
) -> DetectionRunResult:
    config.output_dir.mkdir(parents=True, exist_ok=True)

    stem = config.video_path.stem
    csv_path = config.output_dir / f"{stem}_transitions.csv"
    edl_path = config.output_dir / f"{stem}_markers.edl"
    debug_path = config.output_dir / f"{stem}_debug.mp4"

    capture = cv2.VideoCapture(str(config.video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video: {config.video_path}")

    start_time = time.perf_counter()
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or width <= 0 or height <= 0:
        raise RuntimeError("Invalid video metadata.")

    start_frame = int(round(config.offset_seconds * fps))
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    tracker = PoseTracker(
        model=config.model,
        tracker=config.tracker,
        device=config.device,
        imgsz=config.imgsz,
        confidence=config.confidence,
        iou=config.iou,
        keypoint_confidence=config.min_keypoint_confidence,
        quantize=config.quantize,
    )
    detector = TransitionDetector(
        confirm_frames=config.confirm_frames,
        transition_timeout=config.transition_timeout,
        track_cooldown=config.track_cooldown,
        stale_track_seconds=config.stale_track_seconds,
    )
    history = TrackHistory()
    events: list[ChangeEvent] = []

    writer_context = (
        DebugVideoWriter(debug_path, fps / config.every, (width, height))
        if config.debug_video
        else nullcontext(None)
    )

    frame_index = start_frame
    try:
        with writer_context as debug_writer:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break

                timestamp = frame_index / fps
                if config.max_seconds is not None:
                    if timestamp - config.offset_seconds >= config.max_seconds:
                        break

                analyzed = (frame_index - start_frame) % config.every == 0
                if not analyzed:
                    if config.debug_every_frame and debug_writer is not None:
                        debug_writer.write(frame)
                    frame_index += 1
                    continue

                all_people: list[PersonPose] = []
                observed: dict[tuple[str, int], str | None] = {}
                frame_events: list[ChangeEvent] = []

                for side in zones.sides:
                    assignment = assignments[side.name]
                    x1, y1, x2, y2 = side.crop_bounds(width, height)
                    crop = frame[y1:y2, x1:x2]

                    people = tracker.track_crop(crop, assignment.team_name, (x1, y1))
                    all_people.extend(people)

                    for person in people:
                        if person.track_id is None:
                            continue

                        observed_zone = (
                            side.classify(person.ground.point)
                            if person.ground is not None
                            else None
                        )
                        key = (assignment.team_name, person.track_id)
                        observed[key] = observed_zone

                        ground_source = person.ground.source if person.ground else "none"
                        ground_confidence = person.ground.confidence if person.ground else 0.0
                        history.add(
                            TrackObservation(
                                frame_index=frame_index,
                                timestamp=timestamp,
                                team_name=assignment.team_name,
                                track_id=person.track_id,
                                observed_zone=observed_zone,
                                ground_source=ground_source,
                                ground_confidence=ground_confidence,
                            )
                        )

                        event = detector.update(
                            team_name=assignment.team_name,
                            track_id=person.track_id,
                            observed_zone=observed_zone,
                            timestamp=timestamp,
                            frame_index=frame_index,
                            ground_source=ground_source,
                            ground_confidence=ground_confidence,
                        )
                        if event is not None:
                            events.append(event)
                            frame_events.append(event)
                            if on_event is not None:
                                on_event(event, fps)

                detector.prune(timestamp)
                history.prune_before(timestamp - 30.0)

                if debug_writer is not None:
                    debug_writer.write(
                        annotate_frame(
                            frame=frame,
                            zones=zones,
                            people=all_people,
                            observed=observed,
                            detector=detector,
                            frame_index=frame_index,
                            timestamp=timestamp,
                            fps=fps,
                            frame_events=frame_events,
                        )
                    )

                frame_index += 1
    finally:
        capture.release()

    created_csv, created_edl = export_davinci_markers(
        events=events,
        csv_path=csv_path,
        edl_path=edl_path,
        fps=fps,
        pre_roll=config.pre_roll,
        colors={assignment.team_name: assignment.team_color for assignment in assignments.values()},
        title=f"{stem} handball transitions",
    )

    elapsed_seconds = time.perf_counter() - start_time
    processed_frames = max(0, frame_index - start_frame)
    processed_video_seconds = processed_frames / fps

    return DetectionRunResult(
        events=tuple(events),
        csv_path=created_csv,
        edl_path=created_edl,
        debug_path=debug_path,
        fps=fps,
        width=width,
        height=height,
        frame_count=frame_count,
        start_frame=start_frame,
        processed_frames=processed_frames,
        processed_video_seconds=processed_video_seconds,
        elapsed_seconds=elapsed_seconds,
    )
