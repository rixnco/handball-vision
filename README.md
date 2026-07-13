# Handball Player Substitution Detection

This project detects handball player entries and exits from fixed GoPro video using YOLO Pose and persistent tracking.

For each side, the configuration defines two polygons:

- `waiting`: the bench-side waiting area;
- `crossing`: the court-side crossing area.

A confirmed `waiting -> crossing` transition produces an `entry` event. A confirmed `crossing -> waiting` transition produces an `exit` event.

## Project layout

```text
vision_handball_transitions/
├── data/
│   ├── config/zones.json
│   ├── clips/
│   └── outputs/
├── models/
├── src/handball/
│   ├── __init__.py
│   ├── timecode.py
│   ├── zones.py
│   ├── pose_detector.py
│   ├── track_history.py
│   ├── change_detector.py
│   ├── debug_video.py
│   └── export_csv.py
├── scripts/
│   ├── edit_zones.py
│   ├── draw_zones.py
│   ├── extract_clip.sh
│   ├── check_environment.py
│   └── detect_changes.py
├── tests/
└── pyproject.toml
```

## Installation

From the project root:

```bash
python -m pip install -e '.[dev]'
python scripts/check_environment.py
pytest
```

## Four-zone web editor

The web editor runs inside the Dev Container and is displayed in the Windows browser through a VS Code forwarded port. It does not require OpenCV GUI support.

```bash
python scripts/edit_zones.py \
  --video data/clips/test_30s.mp4 \
  --at 5 \
  --zones data/config/zones.json \
  --reference data/config/zones_reference.jpg \
  --port 8765
```

Open the forwarded port at `http://localhost:8765`.

The editor supports:

- `zone_a.waiting`;
- `zone_a.crossing`;
- `zone_b.waiting`;
- `zone_b.crossing`;
- loading and editing an existing JSON file;
- adding, moving, inserting, and deleting vertices;
- mouse-wheel zoom;
- panning with Space/Shift + drag or the middle mouse button;
- independent crop padding for each side;
- crop rectangle preview;
- annotated reference image generation.

Keyboard shortcuts:

- `Ctrl+Z`: undo;
- `S`: save;
- Space + drag: pan.

## Zone configuration

```json
{
  "image": {
    "width": 3840,
    "height": 1024
  },
  "sides": [
    {
      "name": "zone_a",
      "crop_padding": 160,
      "zones": {
        "waiting": [[100, 760], [650, 760], [650, 1010], [100, 1010]],
        "crossing": [[680, 650], [1050, 650], [1050, 1010], [680, 1010]]
      }
    },
    {
      "name": "zone_b",
      "crop_padding": 160,
      "zones": {
        "waiting": [[3190, 760], [3740, 760], [3740, 1010], [3190, 1010]],
        "crossing": [[2790, 650], [3160, 650], [3160, 1010], [2790, 1010]]
      }
    }
  ]
}
```

Coordinates are expressed in the original video resolution.

One persistent tracker is used per side. Its crop covers both the `waiting` and `crossing` polygons plus `crop_padding`, which allows the same track ID to survive the transition between the two zones. The team currently assigned to each side is provided at runtime.

## Run detection

```bash
python scripts/detect_changes.py \
  --video data/clips/test_30s.mp4 \
  --zones data/config/zones.json \
  --output-dir data/outputs \
  --team-1-name "ACAD" \
  --team-1-color RED \
  --team-1-zone zone_a \
  --team-2-name "Saleve" \
  --team-2-color BLUE \
  --team-2-zone zone_b \
  --model yolo11m-pose.pt \
  --tracker bytetrack.yaml \
  --device 0 \
  --imgsz 1280 \
  --quantize fp16 \
  --every 2 \
  --confirm-frames 1 \
  --conf 0.25 \
  --min-keypoint-conf 0.25 \
  --transition-timeout 5.0 \
  --track-cooldown 0.5
```

At 50 fps with `--every 2`, `--confirm-frames 1` corresponds to approximately 0.04 seconds of confirmation.

`--team-1-zone` and `--team-2-zone` define which team currently occupies `zone_a` and `zone_b`. After halftime, invert the mapping without redrawing the polygons.

Allowed team colors for `--team-1-color` and `--team-2-color`:

```text
RED, BLUE, GREEN, YELLOW
```

## Ground point selection

The detector selects the ground position in this order:

1. both reliable ankles;
2. one reliable ankle;
3. both reliable knees;
4. one reliable knee;
5. no usable ground point.

The torso center and bounding-box bottom are never used to decide zone membership.

## Transition state machine

Each tracked player has an independent state:

```text
waiting -> crossing = entry
crossing -> waiting = exit
```

A zone must be observed for `--confirm-frames` analyzed frames before it becomes confirmed. A temporary observation outside both polygons does not immediately erase the previous confirmed zone.

`--transition-timeout` limits the time allowed between confirmed zones. `--track-cooldown` prevents rapid repeated events caused by boundary oscillation.

## Outputs

For an input named `test_30s.mp4`, the default output files are:

```text
data/outputs/test_30s_transitions.csv
data/outputs/test_30s_debug.mp4
```

The CSV uses the DaVinci Resolve marker columns:

```csv
Timecode In,Color,Name,Comment
00:02:14:12,RED,Entry PSG,track=17; waiting->crossing; source=ankles; confidence=0.78
00:02:18:04,RED,Exit PSG,track=24; crossing->waiting; source=ankle; confidence=0.64
```

The debug video shows the four polygons, side crops, tracked bounding boxes, ground points, current observations, confirmed states, transition candidates, and detected events.
