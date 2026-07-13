#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from datetime import timedelta
from pathlib import Path

from handball.assignments import TEAM_COLOR_CHOICES, build_team_assignments
from handball.change_detector import ChangeEvent
from handball.detection_runner import DetectionRunConfig, run_detection
from handball.timecode import parse_time_to_seconds, seconds_to_timecode
from handball.zones import ZoneSet


def _parse_team_color(value: str) -> str:
    normalized = value.strip().upper()
    if not normalized:
        raise argparse.ArgumentTypeError("color must not be empty")
    return normalized


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Detect player entries and exits from waiting <-> crossing transitions."
    )
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--zones", type=Path, default=Path("data/config/zones.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/outputs"))
    parser.add_argument("--team-1-name", default="Team 1")
    parser.add_argument(
        "--team-1-color",
        type=_parse_team_color,
        choices=TEAM_COLOR_CHOICES,
        default="RED",
        help=f"Team 1 color ({', '.join(TEAM_COLOR_CHOICES)}).",
    )
    parser.add_argument("--team-1-zone", choices=("zone_a", "zone_b"), default="zone_a")
    parser.add_argument("--team-2-name", default="Team 2")
    parser.add_argument(
        "--team-2-color",
        type=_parse_team_color,
        choices=TEAM_COLOR_CHOICES,
        default="BLUE",
        help=f"Team 2 color ({', '.join(TEAM_COLOR_CHOICES)}).",
    )
    parser.add_argument("--team-2-zone", choices=("zone_a", "zone_b"), default="zone_b")
    parser.add_argument("--offset", default="0")
    parser.add_argument("--model", default="yolo11m-pose.pt")
    parser.add_argument(
        "--tracker",
        choices=("bytetrack.yaml", "botsort.yaml"),
        default="bytetrack.yaml",
    )
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--iou", type=float, default=0.60)
    parser.add_argument("--min-keypoint-conf", type=float, default=0.35)
    parser.add_argument(
        "--every", type=int, default=2, help="Analyze one frame out of every N frames."
    )
    parser.add_argument(
        "--confirm-frames",
        type=int,
        default=5,
        help="Number of consecutive analyzed frames required to confirm a sub-zone.",
    )
    parser.add_argument(
        "--transition-timeout",
        type=float,
        default=4.0,
        help="Maximum delay between confirmed sub-zones for producing an event.",
    )
    parser.add_argument(
        "--track-cooldown",
        type=float,
        default=2.0,
        help="Minimum delay between two events for the same track.",
    )
    parser.add_argument("--stale-track-seconds", type=float, default=10.0)
    parser.add_argument("--pre-roll", type=float, default=1.0)
    parser.add_argument(
        "--quantize",
        choices=[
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
        ],
        default="fp16",
        metavar="MODE",
        help=(
            "Quantization / precision mode "
            "(8, 16, 32, int8, fp16, fp32, "
            "w8a8, w16a16, w8a16, w8a32)."
        ),
    )
    parser.add_argument("--debug-video", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--debug-every-frame",
        action="store_true",
        help="Also write skipped frames to the debug video.",
    )
    parser.add_argument("--max-seconds", type=float, default=None)
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if not args.video.is_file():
        raise FileNotFoundError(f"Video not found: {args.video}")
    if args.every < 1:
        raise ValueError("--every must be greater than or equal to 1.")
    if args.confirm_frames < 1:
        raise ValueError("--confirm-frames must be greater than or equal to 1.")
    if args.transition_timeout <= 0:
        raise ValueError("--transition-timeout must be positive.")
    if args.track_cooldown < 0:
        raise ValueError("--track-cooldown must be greater than or equal to zero.")

    for option_name, value in (
        ("--team-1-name", args.team_1_name),
        ("--team-2-name", args.team_2_name),
        ("--team-1-color", args.team_1_color),
        ("--team-2-color", args.team_2_color),
    ):
        if not str(value).strip():
            raise ValueError(f"{option_name} must not be empty.")


def build_run_config(args: argparse.Namespace) -> DetectionRunConfig:
    return DetectionRunConfig(
        video_path=args.video,
        output_dir=args.output_dir,
        offset_seconds=parse_time_to_seconds(args.offset),
        model=args.model,
        tracker=args.tracker,
        device=args.device,
        imgsz=args.imgsz,
        confidence=args.conf,
        iou=args.iou,
        min_keypoint_confidence=args.min_keypoint_conf,
        every=args.every,
        confirm_frames=args.confirm_frames,
        transition_timeout=args.transition_timeout,
        track_cooldown=args.track_cooldown,
        stale_track_seconds=args.stale_track_seconds,
        pre_roll=args.pre_roll,
        quantize=args.quantize,
        debug_video=args.debug_video,
        debug_every_frame=args.debug_every_frame,
        max_seconds=args.max_seconds,
    )


def print_event(event: ChangeEvent, fps: float) -> None:
    label = "ENTRY" if event.kind == "entry" else "EXIT"
    print(
        f"{seconds_to_timecode(event.timestamp, fps)} | "
        f"{label} | {event.team_name} | ID {event.track_id} | "
        f"{event.from_zone}->{event.to_zone}"
    )


def main() -> int:
    args = build_parser().parse_args()
    validate_args(args)
    zones = ZoneSet.load(args.zones)
    assignments = build_team_assignments(
        team_1_name=args.team_1_name,
        team_1_color=args.team_1_color,
        team_1_side=args.team_1_zone,
        team_2_name=args.team_2_name,
        team_2_color=args.team_2_color,
        team_2_side=args.team_2_zone,
    )
    config = build_run_config(args)

    print(f"Video             : {config.video_path}")
    print(f"Zones             : {', '.join(side.name for side in zones.sides)}")
    for zone_name in sorted(assignments):
        assignment = assignments[zone_name]
        print(f"Mapping {zone_name:>8} : {assignment.team_name} ({assignment.team_color})")
    result = run_detection(
        config=config,
        zones=zones,
        assignments=assignments,
        on_event=print_event,
    )

    print(f"Format            : {result.width}x{result.height} @ {result.fps:.3f} fps")
    print(f"Frames            : {result.frame_count}")
    print(f"Offset            : {config.offset_seconds:.3f} s (frame {result.start_frame})")
    print(f"Confirmation      : {config.confirm_frames} analyzed frames")
    print(f"Timeout transition: {config.transition_timeout:.2f} s")
    print(f"Model             : {config.model}")
    print(f"Tracker           : {config.tracker}")

    effective_fps = (
        result.processed_frames / result.elapsed_seconds if result.elapsed_seconds > 0 else 0.0
    )
    realtime_factor = (
        result.processed_video_seconds / result.elapsed_seconds
        if result.elapsed_seconds > 0
        else 0.0
    )

    print()
    print(f"CSV               : {result.csv_path}")
    print(f"EDL               : {result.edl_path}")

    if config.debug_video:
        print(f"Debug video       : {result.debug_path}")

    print(f"Events            : {len(result.events)}")
    print(f"Processing time   : {timedelta(seconds=result.elapsed_seconds)}")
    print(f"Processed frames  : {result.processed_frames}")
    print(f"Video processed   : {result.processed_video_seconds:.2f} s")
    print(f"Processing speed  : {effective_fps:.1f} fps")
    print(f"Realtime factor   : {realtime_factor:.2f}x")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
